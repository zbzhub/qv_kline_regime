from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..calculation.models import RegimeResult, RegimeState
from ..calculation.validation import DataValidationError
from ..historical_v3 import V3HistoricalRegimeEngine, load_v3_config
from ..historical_v3.models import V3Segment
from ..historical_v4 import V4HistoricalRegimeEngine, load_v4_config
from ..historical_v4.engine import (
    _analysis_frame,
    _bars_digest,
    _build_width_references,
    _classify_segment,
    _daily_feature_snapshot,
    _perfect_quality,
    _prepare_v4_bars,
    _segment_metrics,
    _utc_day,
    _wilder_atr,
)
from ..historical_v4.models import V4SegmentMetrics
from .config import V5Config, load_v5_config, v5_config_digest
from .models import V5Boundary, V5HistoryRun, V5Segment


@dataclass(frozen=True)
class _WorkingSegment:
    start: int
    end: int
    state: RegimeState
    confidence: float
    metrics: V4SegmentMetrics
    start_boundary: V5Boundary
    end_boundary: V5Boundary
    macro_state: RegimeState
    source_segment_count: int = 1

    @property
    def duration(self) -> int:
        return self.end - self.start


class V5HistoricalRegimeEngine:
    """Fuse V3 structural anchors with coarsened V4 D/Q/W segments."""

    def __init__(self, config: V5Config | None = None):
        self.config = config or load_v5_config()
        self.config.validate()
        self.v3_engine = V3HistoricalRegimeEngine(load_v3_config())
        self.v4_engine = V4HistoricalRegimeEngine(load_v4_config())
        digest_source = "|".join(
            (
                v5_config_digest(self.config),
                self.v3_engine.config_digest,
                self.v4_engine.config_digest,
            )
        )
        self.config_digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()

    def classify_history(
        self,
        bars: pd.DataFrame,
        *,
        label_start: str | None = None,
        end: str | None = None,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> V5HistoryRun:
        prepared = _prepare_v4_bars(bars, self.v4_engine.config, end=end)
        label_start_time = _utc_day(label_start or self.config.data.label_start_date)
        if label_start_time > prepared["timestamp"].iloc[-1]:
            raise DataValidationError("V5 label_start is after the last closed daily bar")

        full_start = prepared["timestamp"].iloc[0].date().isoformat()
        v3_run = self.v3_engine.classify_history(
            prepared,
            label_start=full_start,
            symbol=symbol or self.config.data.symbol,
            market=market or self.config.data.market,
            source=source or self.config.data.source,
        )
        v4_run = self.v4_engine.classify_history(
            prepared,
            label_start=full_start,
            symbol=symbol or self.config.data.symbol,
            market=market or self.config.data.market,
            source=source or self.config.data.source,
        )
        width_references = _build_width_references(prepared, self.v4_engine.config)
        features = _analysis_frame(prepared, self.v4_engine.config, width_references)
        metric_cache: dict[tuple[int, int], V4SegmentMetrics] = {}
        boundaries = self._initial_boundaries(v3_run.segments, v4_run.segments, len(prepared))
        working = [
            self._build_working_segment(
                prepared,
                features,
                width_references,
                start_boundary,
                end_boundary,
                v3_run.segments,
                metric_cache,
            )
            for start_boundary, end_boundary in zip(boundaries[:-1], boundaries[1:], strict=True)
        ]
        working = self._coarsen_segments(
            working,
            prepared,
            features,
            width_references,
            v3_run.segments,
            metric_cache,
        )
        segments = self._finalize_segments(prepared, working)
        visible_segments = tuple(
            segment for segment in segments if pd.Timestamp(segment.end_time) >= label_start_time
        )
        daily_results = self._expand_daily_results(
            prepared,
            visible_segments,
            label_start=label_start_time,
            symbol=symbol or self.config.data.symbol,
            market=market or self.config.data.market,
            source=source or self.config.data.source,
        )
        if not daily_results:
            raise DataValidationError("V5 produced no daily labels in the requested period")
        return V5HistoryRun(
            bars=prepared,
            segments=visible_segments,
            daily_results=tuple(daily_results),
            calculation_version=self.config.model.version,
            config_digest=self.config_digest,
            input_data_digest=_bars_digest(prepared),
            label_start_date=label_start_time.date().isoformat(),
            cutoff_date=prepared["timestamp"].iloc[-1].date().isoformat(),
        )

    def _initial_boundaries(
        self,
        v3_segments: tuple[V3Segment, ...],
        v4_segments: tuple,
        data_end: int,
    ) -> list[V5Boundary]:
        by_index: dict[int, V5Boundary] = {
            0: V5Boundary(0, "DATA_START", 1.0, True),
            data_end: V5Boundary(data_end, "DATA_CUTOFF", 0.0, True),
        }
        for segment in v4_segments:
            if segment.start_index == 0:
                continue
            by_index[segment.start_index] = V5Boundary(
                segment.start_index,
                f"V4_{segment.start_boundary_type}",
                segment.start_boundary_score,
                False,
            )
        for segment in v3_segments:
            if segment.start_index == 0 or not self._is_hard_v3_anchor(segment):
                continue
            by_index[segment.start_index] = V5Boundary(
                segment.start_index,
                f"V3_ANCHOR_{segment.start_boundary_type}",
                segment.start_boundary_score,
                True,
            )
        return sorted(by_index.values(), key=lambda item: item.index)

    def _is_hard_v3_anchor(self, segment: V3Segment) -> bool:
        kind = segment.start_boundary_type
        if kind.startswith("STRONG_PRICE_") or kind.startswith("TREND_END_"):
            return True
        scored_anchor = kind.startswith("PRICE_") or kind.startswith("VISUAL_")
        return scored_anchor and (
            segment.start_boundary_score >= self.config.fusion.anchor_score_min
        )

    def _build_working_segment(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict,
        start_boundary: V5Boundary,
        end_boundary: V5Boundary,
        macro_segments: tuple[V3Segment, ...],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
        *,
        source_segment_count: int = 1,
    ) -> _WorkingSegment:
        start = start_boundary.index
        end = end_boundary.index
        metrics = self._metrics(bars, features, width_references, start, end - 1, metric_cache)
        state, confidence, _ = _classify_segment(metrics, self.v4_engine.config)
        return _WorkingSegment(
            start=start,
            end=end,
            state=state,
            confidence=confidence,
            metrics=metrics,
            start_boundary=start_boundary,
            end_boundary=end_boundary,
            macro_state=_majority_macro_state(start, end, macro_segments),
            source_segment_count=source_segment_count,
        )

    def _metrics(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict,
        start: int,
        end: int,
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> V4SegmentMetrics:
        key = (start, end)
        if key not in metric_cache:
            metric_cache[key] = _segment_metrics(
                bars,
                features,
                start,
                end,
                width_references,
                self.v4_engine.config,
            )
        return metric_cache[key]

    def _coarsen_segments(
        self,
        segments: list[_WorkingSegment],
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict,
        macro_segments: tuple[V3Segment, ...],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> list[_WorkingSegment]:
        maximum_iterations = max(100, len(segments) * 8)
        for _ in range(maximum_iterations):
            exact = self._find_exact_state_merge(segments)
            if exact is not None:
                self._merge_pair(
                    segments,
                    exact,
                    bars,
                    features,
                    width_references,
                    macro_segments,
                    metric_cache,
                )
                continue
            short = self._find_short_segment_merge(
                segments,
                bars,
                features,
                width_references,
                macro_segments,
                metric_cache,
            )
            if short is not None:
                self._merge_pair(
                    segments,
                    short,
                    bars,
                    features,
                    width_references,
                    macro_segments,
                    metric_cache,
                )
                continue
            island = self._find_island_merge(segments)
            if island is not None:
                self._merge_range(
                    segments,
                    island,
                    island + 3,
                    bars,
                    features,
                    width_references,
                    macro_segments,
                    metric_cache,
                )
                continue
            style = self._find_weak_style_merge(segments)
            if style is not None:
                self._merge_pair(
                    segments,
                    style,
                    bars,
                    features,
                    width_references,
                    macro_segments,
                    metric_cache,
                )
                continue
            return segments
        raise RuntimeError("V5 coarsening did not converge")

    @staticmethod
    def _find_exact_state_merge(segments: list[_WorkingSegment]) -> int | None:
        for index, (left, right) in enumerate(zip(segments[:-1], segments[1:], strict=True)):
            if not right.start_boundary.is_hard_anchor and left.state == right.state:
                return index
        return None

    def _find_short_segment_merge(
        self,
        segments: list[_WorkingSegment],
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict,
        macro_segments: tuple[V3Segment, ...],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> int | None:
        options: list[tuple[float, int]] = []
        for index, segment in enumerate(segments):
            if segment.duration >= self.config.fusion.minimum_segment_days:
                continue
            if self._is_fast_exception(segment):
                continue
            neighbors: list[int] = []
            if index > 0 and not segment.start_boundary.is_hard_anchor:
                neighbors.append(index - 1)
            if index + 1 < len(segments) and not segments[index + 1].start_boundary.is_hard_anchor:
                neighbors.append(index)
            if not neighbors:
                continue
            same_family = [
                pair_index
                for pair_index in neighbors
                if _state_family(segments[pair_index].state)
                == _state_family(segments[pair_index + 1].state)
            ]
            candidates = same_family or neighbors
            for pair_index in candidates:
                left = segments[pair_index]
                right = segments[pair_index + 1]
                merged = self._merged_preview(
                    left,
                    right,
                    bars,
                    features,
                    width_references,
                    macro_segments,
                    metric_cache,
                )
                score = merged.confidence
                if merged.state == merged.macro_state:
                    score += self.config.fusion.macro_state_bonus
                if _state_family(left.state) == _state_family(right.state):
                    score += self.config.fusion.same_family_bonus
                score -= self.config.fusion.feature_distance_penalty * _feature_distance(
                    left.metrics, right.metrics
                )
                options.append((score, pair_index))
        if not options:
            return None
        return max(options, key=lambda item: (item[0], -item[1]))[1]

    def _is_fast_exception(self, segment: _WorkingSegment) -> bool:
        settings = self.config.fusion
        return (
            segment.duration >= settings.fast_segment_min_days
            and segment.state
            in {
                RegimeState.UNILATERAL_UP,
                RegimeState.CHOPPY_UP,
                RegimeState.UNILATERAL_DOWN,
                RegimeState.CHOPPY_DOWN,
            }
            and abs(segment.metrics.cumulative_return) >= settings.fast_return_min
            and segment.metrics.atr_move >= settings.fast_atr_move_min
            and segment.metrics.direction_score >= settings.fast_direction_score_min
            and segment.confidence >= settings.fast_confidence_min
        )

    def _find_island_merge(self, segments: list[_WorkingSegment]) -> int | None:
        settings = self.config.fusion
        for index in range(len(segments) - 2):
            left, middle, right = segments[index : index + 3]
            if middle.start_boundary.is_hard_anchor or right.start_boundary.is_hard_anchor:
                continue
            if left.state != right.state or middle.duration > settings.island_max_days:
                continue
            if (
                middle.confidence <= settings.island_confidence_max
                or middle.metrics.atr_move <= settings.island_atr_move_max
            ):
                return index
        return None

    def _find_weak_style_merge(self, segments: list[_WorkingSegment]) -> int | None:
        settings = self.config.fusion
        candidates: list[tuple[float, int]] = []
        for index, (left, right) in enumerate(zip(segments[:-1], segments[1:], strict=True)):
            if right.start_boundary.is_hard_anchor:
                continue
            family = _state_family(left.state)
            if family != _state_family(right.state):
                continue
            if family == "RANGE":
                keep = (
                    left.duration >= settings.style_min_segment_days
                    and right.duration >= settings.style_min_segment_days
                    and abs(left.metrics.width_score - right.metrics.width_score)
                    >= settings.range_style_w_delta_min
                )
            else:
                keep = (
                    left.duration >= settings.style_min_segment_days
                    and right.duration >= settings.style_min_segment_days
                    and abs(left.metrics.path_quality - right.metrics.path_quality)
                    >= settings.trend_style_q_delta_min
                )
            if not keep:
                candidates.append((_feature_distance(left.metrics, right.metrics), index))
        if not candidates:
            return None
        return min(candidates, key=lambda item: (item[0], item[1]))[1]

    def _merged_preview(
        self,
        left: _WorkingSegment,
        right: _WorkingSegment,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict,
        macro_segments: tuple[V3Segment, ...],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> _WorkingSegment:
        return self._build_working_segment(
            bars,
            features,
            width_references,
            left.start_boundary,
            right.end_boundary,
            macro_segments,
            metric_cache,
            source_segment_count=left.source_segment_count + right.source_segment_count,
        )

    def _merge_pair(
        self,
        segments: list[_WorkingSegment],
        index: int,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict,
        macro_segments: tuple[V3Segment, ...],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> None:
        segments[index : index + 2] = [
            self._merged_preview(
                segments[index],
                segments[index + 1],
                bars,
                features,
                width_references,
                macro_segments,
                metric_cache,
            )
        ]

    def _merge_range(
        self,
        segments: list[_WorkingSegment],
        start: int,
        stop: int,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict,
        macro_segments: tuple[V3Segment, ...],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> None:
        selected = segments[start:stop]
        segments[start:stop] = [
            self._build_working_segment(
                bars,
                features,
                width_references,
                selected[0].start_boundary,
                selected[-1].end_boundary,
                macro_segments,
                metric_cache,
                source_segment_count=sum(item.source_segment_count for item in selected),
            )
        ]

    def _finalize_segments(
        self,
        bars: pd.DataFrame,
        working: list[_WorkingSegment],
    ) -> tuple[V5Segment, ...]:
        output: list[V5Segment] = []
        for segment_id, segment in enumerate(working, start=1):
            confidence = segment.confidence
            is_open = segment.end_boundary.kind == "DATA_CUTOFF"
            state, _, classification_reasons = _classify_segment(
                segment.metrics, self.v4_engine.config
            )
            reasons = [
                *classification_reasons,
                "V3_STRUCTURAL_ANCHOR_V4_DQW_FUSION",
                f"V3_MACRO_{segment.macro_state.value}",
            ]
            if segment.source_segment_count > 1:
                reasons.append("V4_MICRO_SEGMENTS_COARSENED")
            if segment.start_boundary.is_hard_anchor:
                reasons.append("V3_HARD_ANCHOR_RETAINED")
            if is_open:
                confidence = min(confidence, self.config.fusion.open_segment_confidence_cap)
                reasons.append("OPEN_SEGMENT_LOW_CONFIDENCE")
            output.append(
                V5Segment(
                    segment_id=segment_id,
                    start_index=segment.start,
                    end_index=segment.end - 1,
                    start_time=bars["timestamp"].iloc[segment.start].to_pydatetime(),
                    end_time=bars["timestamp"].iloc[segment.end - 1].to_pydatetime(),
                    state=state,
                    confidence=float(np.clip(confidence, 0.0, 1.0)),
                    metrics=segment.metrics,
                    start_boundary_type=segment.start_boundary.kind,
                    end_boundary_type=segment.end_boundary.kind,
                    start_boundary_score=segment.start_boundary.score,
                    end_boundary_score=segment.end_boundary.score,
                    start_is_hard_anchor=segment.start_boundary.is_hard_anchor,
                    macro_state=segment.macro_state,
                    source_segment_count=segment.source_segment_count,
                    reason_codes=tuple(dict.fromkeys(reasons)),
                    is_open=is_open,
                )
            )
        return tuple(output)

    def _expand_daily_results(
        self,
        bars: pd.DataFrame,
        segments: tuple[V5Segment, ...],
        *,
        label_start: pd.Timestamp,
        symbol: str,
        market: str,
        source: str,
    ) -> list[RegimeResult]:
        atr = _wilder_atr(bars, self.v4_engine.config.segmentation.atr_window)
        first_visible_index = int(bars["timestamp"].searchsorted(label_start))
        results: list[RegimeResult] = []
        previous_state: RegimeState | None = None
        for segment in segments:
            if segment.end_time < label_start.to_pydatetime():
                previous_state = segment.state
                continue
            start = max(segment.start_index, first_visible_index)
            for row_index in range(start, segment.end_index + 1):
                timestamp = bars["timestamp"].iloc[row_index]
                changed = row_index == segment.start_index and previous_state is not None
                snapshot = _daily_feature_snapshot(
                    timestamp,
                    atr.iloc[row_index],
                    bars["close"].iloc[row_index],
                    segment,
                )
                snapshot = replace(
                    snapshot,
                    v5_ready=True,
                    fusion_source_segments=segment.source_segment_count,
                    fusion_hard_anchor=segment.start_is_hard_anchor,
                )
                reasons = [
                    "V5_OFFLINE_HIERARCHICAL_FUSION",
                    f"SEGMENT_{segment.state.value}",
                    f"BOUNDARY_{segment.start_boundary_type}",
                    *segment.reason_codes,
                ]
                results.append(
                    RegimeResult(
                        symbol=symbol,
                        market=market,
                        interval=self.config.data.interval,
                        as_of_time=timestamp.to_pydatetime(),
                        data_source=source,
                        window=segment.duration,
                        raw_state=segment.state,
                        stable_state=segment.state,
                        previous_stable_state=previous_state,
                        pending_state=None,
                        pending_days=0,
                        state_changed=changed,
                        change_reason=(
                            f"OFFLINE_FUSION_{segment.start_boundary_type}" if changed else None
                        ),
                        confidence=segment.confidence,
                        raw_confidence=segment.confidence,
                        transition_risk=0.0,
                        transition_rule="OFFLINE_HIERARCHICAL_FUSION_V5",
                        features=snapshot,
                        reason_codes=tuple(dict.fromkeys(reasons)),
                        quality=_perfect_quality(),
                        calculation_version=self.config.model.version,
                        config_digest=self.config_digest,
                        data_validation_version="v5_historical_validation_v1",
                    )
                )
            previous_state = segment.state
        return results


def _majority_macro_state(
    start: int,
    end: int,
    macro_segments: tuple[V3Segment, ...],
) -> RegimeState:
    overlaps: list[tuple[int, RegimeState]] = []
    for segment in macro_segments:
        overlap = max(0, min(end, segment.end_index + 1) - max(start, segment.start_index))
        if overlap:
            overlaps.append((overlap, segment.state))
    if not overlaps:
        raise RuntimeError("V5 segment is outside the V3 macro history")
    return max(overlaps, key=lambda item: item[0])[1]


def _state_family(state: RegimeState) -> str:
    if state in {RegimeState.UNILATERAL_UP, RegimeState.CHOPPY_UP}:
        return "UP"
    if state in {RegimeState.UNILATERAL_DOWN, RegimeState.CHOPPY_DOWN}:
        return "DOWN"
    return "RANGE"


def _feature_distance(left: V4SegmentMetrics, right: V4SegmentMetrics) -> float:
    return max(
        abs(left.direction_score - right.direction_score),
        abs(left.path_quality - right.path_quality),
        abs(left.width_score - right.width_score),
    )
