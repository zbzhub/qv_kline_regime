from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC
from typing import Any

import numpy as np
import pandas as pd
import ruptures as rpt

from ..calculation.models import DataQuality, FeatureSnapshot, RegimeResult, RegimeState
from ..calculation.validation import (
    DataValidationError,
    canonicalize_columns,
    missing_daily_timestamps,
)
from .config import V3Config, load_v3_config, v3_config_digest
from .models import Boundary, SegmentMetrics, V3HistoryRun, V3Segment

EPSILON = 1e-12


@dataclass(frozen=True)
class _Pivot:
    index: int
    kind: str
    strength_atr: float
    incoming_strength_atr: float = 0.0
    confirmation_strength_atr: float = 0.0
    reversal_persistence_days: int = 0


@dataclass(frozen=True)
class _HierarchicalInterval:
    start: int
    end: int
    start_boundary: Boundary
    end_boundary: Boundary
    family: str
    state: RegimeState
    confidence: float
    metrics: SegmentMetrics

    @property
    def duration(self) -> int:
        return self.end - self.start + 1


class V3HistoricalRegimeEngine:
    """Segment a complete daily history with explicit use of right-side observations."""

    def __init__(self, config: V3Config | None = None):
        self.config = config or load_v3_config()
        self.config.validate()
        self.config_digest = v3_config_digest(self.config)

    def classify_history(
        self,
        bars: pd.DataFrame,
        *,
        label_start: str | None = None,
        end: str | None = None,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> V3HistoryRun:
        prepared = _prepare_v3_bars(bars, self.config, end=end)
        label_start_text = label_start or self.config.data.label_start_date
        label_start_time = _utc_day(label_start_text)
        if label_start_time > prepared["timestamp"].iloc[-1]:
            raise DataValidationError("V3 label_start is after the last closed daily bar")

        feature_frame = _analysis_frame(prepared, self.config)
        boundaries = self._detect_boundaries(feature_frame)
        segments = self._build_hierarchical_segments(prepared, feature_frame, boundaries)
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
            raise DataValidationError("V3 produced no daily labels in the requested period")
        return V3HistoryRun(
            bars=prepared,
            segments=visible_segments,
            daily_results=tuple(daily_results),
            calculation_version=self.config.model.version,
            config_digest=self.config_digest,
            input_data_digest=_bars_digest(prepared),
            label_start_date=label_start_time.date().isoformat(),
            cutoff_date=prepared["timestamp"].iloc[-1].date().isoformat(),
        )

    def _detect_boundaries(self, features: pd.DataFrame) -> list[Boundary]:
        settings = self.config.segmentation
        signal_columns = ["trend_signal", "volatility_signal", "efficiency_signal"]
        signal = features[signal_columns].to_numpy(dtype=float)
        log_close = features["log_close"].to_numpy(dtype=float)
        natr = features["natr"].to_numpy(dtype=float)
        pelt_ends = (
            rpt.Pelt(
                model="rbf",
                min_size=settings.min_segment_days,
                jump=1,
            )
            .fit(signal)
            .predict(pen=settings.pelt_penalty)
        )
        pivots = _adaptive_zigzag(
            log_close,
            natr,
            atr_multiplier=settings.pivot_atr_multiplier,
            minimum_return=settings.pivot_min_return,
        )
        trend_end_pivots = _adaptive_zigzag(
            log_close,
            natr,
            atr_multiplier=settings.trend_end_reversal_atr_min,
            minimum_return=settings.pivot_min_return,
        )
        pivot_boundaries = {
            pivot.index + 1: pivot for pivot in pivots if pivot.index + 1 < len(features)
        }

        candidates: dict[int, Boundary] = {}
        for endpoint in pelt_ends:
            if endpoint >= len(features):
                continue
            snapped = _nearest_pivot_boundary(endpoint, pivot_boundaries, settings.pivot_snap_days)
            boundary_index = snapped if snapped is not None else endpoint
            pivot = pivot_boundaries.get(boundary_index)
            statistical_score = _statistical_boundary_score(
                signal,
                boundary_index,
                settings.min_segment_days,
            )
            if pivot is None:
                candidate = Boundary(boundary_index, "STATISTICAL_CHANGE", statistical_score)
            else:
                pivot_score = _pivot_score(pivot.strength_atr)
                candidate = Boundary(
                    boundary_index,
                    f"PRICE_{pivot.kind}",
                    max(statistical_score, pivot_score),
                    pivot.index,
                )
            _keep_stronger(candidates, candidate)

        for boundary_index, pivot in pivot_boundaries.items():
            if pivot.strength_atr < settings.strong_pivot_atr:
                continue
            _keep_stronger(
                candidates,
                Boundary(
                    boundary_index,
                    f"STRONG_PRICE_{pivot.kind}",
                    _pivot_score(pivot.strength_atr),
                    pivot.index,
                ),
            )

        for index, pivot in enumerate(trend_end_pivots):
            boundary_index = pivot.index + 1
            if (
                boundary_index >= len(features)
                or boundary_index in pivot_boundaries
                or not _is_trend_end_pivot(pivot, self.config)
            ):
                continue
            _keep_stronger(
                candidates,
                Boundary(
                    boundary_index,
                    f"TREND_END_PRICE_{pivot.kind}",
                    _pivot_score(pivot.incoming_strength_atr),
                    pivot.index,
                ),
            )
            if index + 1 >= len(trend_end_pivots):
                continue
            follow_through = trend_end_pivots[index + 1]
            follow_boundary_index = follow_through.index + 1
            follow_duration = follow_through.index - pivot.index
            if (
                follow_boundary_index >= len(features)
                or follow_boundary_index in pivot_boundaries
                or follow_duration < settings.min_segment_days
                or follow_through.strength_atr < settings.strong_pivot_atr
            ):
                continue
            _keep_stronger(
                candidates,
                Boundary(
                    follow_boundary_index,
                    f"TREND_END_FOLLOW_THROUGH_{follow_through.kind}",
                    _pivot_score(follow_through.strength_atr),
                    follow_through.index,
                ),
            )

        selected = [Boundary(0, "DATA_START", 1.0)]
        occupied = [0, len(features)]
        for candidate in sorted(candidates.values(), key=lambda item: item.score, reverse=True):
            nearest_distance = min(abs(candidate.index - existing) for existing in occupied)
            if nearest_distance < settings.min_segment_days:
                continue
            selected.append(candidate)
            occupied.append(candidate.index)
        selected.append(Boundary(len(features), "DATA_CUTOFF", 0.0))
        return sorted(selected, key=lambda item: item.index)

    def _build_hierarchical_segments(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        candidate_boundaries: list[Boundary],
    ) -> tuple[V3Segment, ...]:
        atomic = [
            self._make_interval(bars, features, start_boundary, end_boundary)
            for start_boundary, end_boundary in zip(
                candidate_boundaries[:-1], candidate_boundaries[1:], strict=True
            )
        ]
        macro_intervals = self._stabilize_macro_intervals(bars, features, atomic)
        macro_intervals = self._refine_macro_boundaries(bars, features, macro_intervals)

        final_intervals: list[_HierarchicalInterval] = []
        for macro in macro_intervals:
            minimum = self.config.segmentation.subtype_min_segment_days
            internal = [
                boundary
                for boundary in candidate_boundaries
                if macro.start + minimum <= boundary.index <= macro.end - minimum + 1
            ]
            boundaries = [macro.start_boundary, *internal, macro.end_boundary]
            subtype_intervals = [
                self._make_interval(
                    bars,
                    features,
                    start_boundary,
                    end_boundary,
                    forced_family=macro.family,
                )
                for start_boundary, end_boundary in zip(
                    boundaries[:-1], boundaries[1:], strict=True
                )
            ]
            final_intervals.extend(
                self._stabilize_subtype_intervals(
                    bars,
                    features,
                    subtype_intervals,
                    family=macro.family,
                )
            )

        final_intervals = self._merge_adjacent_same_state(bars, features, final_intervals)
        output: list[V3Segment] = []
        for index, interval in enumerate(final_intervals, start=1):
            is_open = interval.end_boundary.kind == "DATA_CUTOFF"
            confidence = interval.confidence
            if is_open:
                confidence = min(
                    confidence,
                    self.config.classification.open_segment_confidence_cap,
                )
            output.append(
                V3Segment(
                    segment_id=index,
                    start_index=interval.start,
                    end_index=interval.end,
                    start_time=bars["timestamp"].iloc[interval.start].to_pydatetime(),
                    end_time=bars["timestamp"].iloc[interval.end].to_pydatetime(),
                    state=interval.state,
                    confidence=float(np.clip(confidence, 0.0, 1.0)),
                    metrics=interval.metrics,
                    start_boundary_type=interval.start_boundary.kind,
                    end_boundary_type=interval.end_boundary.kind,
                    start_boundary_score=interval.start_boundary.score,
                    end_boundary_score=interval.end_boundary.score,
                    is_open=is_open,
                )
            )
        return tuple(output)

    def _make_interval(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        start_boundary: Boundary,
        end_boundary: Boundary,
        *,
        forced_family: str | None = None,
    ) -> _HierarchicalInterval:
        start = start_boundary.index
        end = end_boundary.index - 1
        metrics = _segment_metrics(bars, features, start, end)
        family, _ = _classify_macro(metrics, end - start + 1, self.config)
        if forced_family is not None:
            family = forced_family
        state, confidence = _classify_with_family(
            metrics,
            end - start + 1,
            family,
            self.config,
        )
        return _HierarchicalInterval(
            start=start,
            end=end,
            start_boundary=start_boundary,
            end_boundary=end_boundary,
            family=family,
            state=state,
            confidence=confidence,
            metrics=metrics,
        )

    def _merge_intervals(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        intervals: list[_HierarchicalInterval],
        first: int,
        last: int,
        *,
        forced_family: str | None = None,
    ) -> list[_HierarchicalInterval]:
        merged = self._make_interval(
            bars,
            features,
            intervals[first].start_boundary,
            intervals[last].end_boundary,
            forced_family=forced_family,
        )
        return [*intervals[:first], merged, *intervals[last + 1 :]]

    def _stabilize_macro_intervals(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        intervals: list[_HierarchicalInterval],
    ) -> list[_HierarchicalInterval]:
        settings = self.config.segmentation
        output = list(intervals)
        while True:
            changed = False
            for index in range(len(output) - 1):
                if output[index].family == output[index + 1].family:
                    output = self._merge_intervals(
                        bars,
                        features,
                        output,
                        index,
                        index + 1,
                    )
                    changed = True
                    break
            if changed:
                continue
            for index in range(1, len(output) - 1):
                middle = output[index]
                if (
                    output[index - 1].family == output[index + 1].family
                    and middle.duration <= settings.macro_bridge_days
                    and not _preserve_short_interval(middle, self.config)
                ):
                    candidate = self._make_interval(
                        bars,
                        features,
                        output[index - 1].start_boundary,
                        output[index + 1].end_boundary,
                    )
                    if candidate.family == output[index - 1].family:
                        output = [*output[: index - 1], candidate, *output[index + 2 :]]
                        changed = True
                        break
            if changed:
                continue
            short_index = next(
                (
                    index
                    for index, interval in enumerate(output)
                    if interval.duration < settings.macro_min_segment_days
                    and not _preserve_short_interval(interval, self.config)
                ),
                None,
            )
            if short_index is None or len(output) == 1:
                return output
            choices: list[tuple[float, int, int]] = []
            if short_index > 0:
                candidate = self._make_interval(
                    bars,
                    features,
                    output[short_index - 1].start_boundary,
                    output[short_index].end_boundary,
                )
                score = candidate.confidence + float(
                    candidate.family == output[short_index - 1].family
                )
                choices.append((score, short_index - 1, short_index))
            if short_index + 1 < len(output):
                candidate = self._make_interval(
                    bars,
                    features,
                    output[short_index].start_boundary,
                    output[short_index + 1].end_boundary,
                )
                score = candidate.confidence + float(
                    candidate.family == output[short_index + 1].family
                )
                choices.append((score, short_index, short_index + 1))
            _, first, last = max(choices, key=lambda item: item[0])
            output = self._merge_intervals(bars, features, output, first, last)

    def _refine_macro_boundaries(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        intervals: list[_HierarchicalInterval],
    ) -> list[_HierarchicalInterval]:
        radius = self.config.segmentation.boundary_refine_days
        if radius == 0 or len(intervals) < 2:
            return intervals
        indexes = [intervals[0].start]
        boundary_objects: list[Boundary] = [intervals[0].start_boundary]
        close = bars["close"].to_numpy(dtype=float)
        for left, right in zip(intervals[:-1], intervals[1:], strict=True):
            original = right.start
            lower = max(left.start + self.config.segmentation.min_segment_days, original - radius)
            upper = min(
                right.end - self.config.segmentation.min_segment_days + 1,
                original + radius,
            )
            refined = original
            kind = right.start_boundary.kind
            if lower <= upper:
                search = close[lower : upper + 1]
                if left.family == "UP" or right.family == "DOWN":
                    pivot = lower + int(np.argmax(search))
                    refined = min(pivot + 1, upper)
                    kind = "VISUAL_PEAK_REFINED"
                elif left.family == "DOWN" or right.family == "UP":
                    pivot = lower + int(np.argmin(search))
                    refined = min(pivot + 1, upper)
                    kind = "VISUAL_TROUGH_REFINED"
            indexes.append(refined)
            boundary_objects.append(
                Boundary(
                    refined,
                    kind,
                    right.start_boundary.score,
                    refined - 1,
                )
            )
        indexes.append(intervals[-1].end + 1)
        boundary_objects.append(intervals[-1].end_boundary)
        output = []
        for index, family in enumerate(interval.family for interval in intervals):
            output.append(
                self._make_interval(
                    bars,
                    features,
                    boundary_objects[index],
                    boundary_objects[index + 1],
                    forced_family=family,
                )
            )
        return output

    def _stabilize_subtype_intervals(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        intervals: list[_HierarchicalInterval],
        *,
        family: str,
    ) -> list[_HierarchicalInterval]:
        settings = self.config.segmentation
        output = list(intervals)
        while True:
            output = self._merge_adjacent_same_state(bars, features, output)
            changed = False
            for index in range(1, len(output) - 1):
                if (
                    output[index - 1].state == output[index + 1].state
                    and output[index].duration <= settings.subtype_bridge_days
                    and not _preserve_short_interval(output[index], self.config)
                ):
                    output = self._merge_intervals(
                        bars,
                        features,
                        output,
                        index - 1,
                        index + 1,
                        forced_family=family,
                    )
                    changed = True
                    break
            if changed:
                continue
            short_index = next(
                (
                    index
                    for index, interval in enumerate(output)
                    if interval.duration < settings.subtype_min_segment_days
                    and not (
                        interval.state in {RegimeState.UNILATERAL_UP, RegimeState.UNILATERAL_DOWN}
                        and _preserve_short_interval(interval, self.config)
                    )
                ),
                None,
            )
            if short_index is None or len(output) == 1:
                return output
            choices: list[tuple[float, int, int]] = []
            if short_index > 0:
                candidate = self._make_interval(
                    bars,
                    features,
                    output[short_index - 1].start_boundary,
                    output[short_index].end_boundary,
                    forced_family=family,
                )
                score = candidate.confidence + float(
                    candidate.state == output[short_index - 1].state
                )
                choices.append((score, short_index - 1, short_index))
            if short_index + 1 < len(output):
                candidate = self._make_interval(
                    bars,
                    features,
                    output[short_index].start_boundary,
                    output[short_index + 1].end_boundary,
                    forced_family=family,
                )
                score = candidate.confidence + float(
                    candidate.state == output[short_index + 1].state
                )
                choices.append((score, short_index, short_index + 1))
            _, first, last = max(choices, key=lambda item: item[0])
            output = self._merge_intervals(
                bars,
                features,
                output,
                first,
                last,
                forced_family=family,
            )

    def _merge_adjacent_same_state(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        intervals: list[_HierarchicalInterval],
    ) -> list[_HierarchicalInterval]:
        output = list(intervals)
        index = 0
        while index + 1 < len(output):
            if output[index].state != output[index + 1].state:
                index += 1
                continue
            output = self._merge_intervals(
                bars,
                features,
                output,
                index,
                index + 1,
                forced_family=output[index].family,
            )
            if index > 0:
                index -= 1
        return output

    def _merge_weak_boundaries(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        boundaries: list[Boundary],
    ) -> list[Boundary]:
        while len(boundaries) > 2:
            segments = self._build_segments(bars, features, boundaries)
            remove_index: int | None = None
            for index in range(len(segments) - 1):
                left = segments[index]
                right = segments[index + 1]
                boundary = boundaries[index + 1]
                same_state = left.state == right.state
                same_family = _state_family(left.state) == _state_family(right.state)
                weak_style_change = (
                    same_family and boundary.score < self.config.segmentation.boundary_merge_score
                )
                if same_state or weak_style_change:
                    remove_index = index + 1
                    break
            if remove_index is None:
                return boundaries
            boundaries = boundaries[:remove_index] + boundaries[remove_index + 1 :]
        return boundaries

    def _build_segments(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        boundaries: list[Boundary],
    ) -> tuple[V3Segment, ...]:
        output: list[V3Segment] = []
        for index, (start_boundary, end_boundary) in enumerate(
            zip(boundaries[:-1], boundaries[1:], strict=True),
            start=1,
        ):
            start = start_boundary.index
            end = end_boundary.index - 1
            metrics = _segment_metrics(bars, features, start, end)
            duration = end - start + 1
            state, confidence = _classify_segment(metrics, duration, self.config)
            is_open = end_boundary.kind == "DATA_CUTOFF"
            if is_open:
                confidence = min(confidence, self.config.classification.open_segment_confidence_cap)
            output.append(
                V3Segment(
                    segment_id=index,
                    start_index=start,
                    end_index=end,
                    start_time=bars["timestamp"].iloc[start].to_pydatetime(),
                    end_time=bars["timestamp"].iloc[end].to_pydatetime(),
                    state=state,
                    confidence=float(np.clip(confidence, 0.0, 1.0)),
                    metrics=metrics,
                    start_boundary_type=start_boundary.kind,
                    end_boundary_type=end_boundary.kind,
                    start_boundary_score=start_boundary.score,
                    end_boundary_score=end_boundary.score,
                    is_open=is_open,
                )
            )
        return tuple(output)

    def _expand_daily_results(
        self,
        bars: pd.DataFrame,
        segments: tuple[V3Segment, ...],
        *,
        label_start: pd.Timestamp,
        symbol: str,
        market: str,
        source: str,
    ) -> list[RegimeResult]:
        atr = _wilder_atr(bars, self.config.segmentation.atr_window)
        results: list[RegimeResult] = []
        previous_state: RegimeState | None = None
        for segment in segments:
            if segment.end_time < label_start.to_pydatetime():
                previous_state = segment.state
                continue
            start = max(segment.start_index, int(bars["timestamp"].searchsorted(label_start)))
            for row_index in range(start, segment.end_index + 1):
                timestamp = bars["timestamp"].iloc[row_index]
                changed = row_index == segment.start_index and previous_state is not None
                features = _daily_feature_snapshot(
                    timestamp,
                    atr.iloc[row_index],
                    bars["close"].iloc[row_index],
                    segment,
                )
                reasons = [
                    "V3_OFFLINE_HINDSIGHT",
                    "HIERARCHICAL_DIRECTION_FIRST",
                    f"MACRO_{_state_family(segment.state)}",
                    f"SEGMENT_{segment.state.value}",
                    f"BOUNDARY_{segment.start_boundary_type}",
                ]
                if _is_strong_displacement(
                    segment.metrics,
                    segment.duration,
                    self.config,
                ):
                    reasons.append("STRONG_DISPLACEMENT_UNILATERAL")
                if segment.is_open:
                    reasons.append("OPEN_RIGHT_EDGE_SEGMENT")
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
                            f"OFFLINE_SEGMENT_{segment.start_boundary_type}" if changed else None
                        ),
                        confidence=segment.confidence,
                        raw_confidence=segment.confidence,
                        transition_risk=0.0,
                        transition_rule="OFFLINE_HINDSIGHT_SEGMENT",
                        features=features,
                        reason_codes=tuple(reasons),
                        quality=_perfect_quality(),
                        calculation_version=self.config.model.version,
                        config_digest=self.config_digest,
                        data_validation_version="v3_historical_validation_v1",
                    )
                )
            previous_state = segment.state
        return results


def _prepare_v3_bars(
    frame: pd.DataFrame,
    config: V3Config,
    *,
    end: str | None,
) -> pd.DataFrame:
    bars = canonicalize_columns(frame)
    required = ("timestamp", "open", "high", "low", "close")
    missing = [column for column in required if column not in bars]
    if missing:
        raise DataValidationError(f"missing required columns: {missing}")
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
    if bars["timestamp"].isna().any():
        raise DataValidationError("timestamp contains invalid values")
    if "is_closed" in bars:
        closed = bars["is_closed"].astype(str).str.lower().isin({"true", "1", "yes"})
        bars = bars.loc[closed].copy()
    if end is not None:
        bars = bars.loc[bars["timestamp"] <= _utc_day(end)].copy()
    if "volume" not in bars:
        bars["volume"] = np.nan
    for column in ("open", "high", "low", "close", "volume"):
        bars[column] = pd.to_numeric(bars[column], errors="coerce")
    bars = bars.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if bars.empty:
        raise DataValidationError("no closed daily bars available")
    if bars["timestamp"].duplicated().any():
        raise DataValidationError("duplicate daily timestamps are not supported")
    if not bars["timestamp"].dt.normalize().equals(bars["timestamp"]):
        raise DataValidationError("daily timestamps must be aligned to UTC 00:00")
    if bars[list(required[1:])].isna().any().any():
        raise DataValidationError("OHLC contains null or non-numeric values")
    if (bars[list(required[1:])] <= 0).any().any():
        raise DataValidationError("OHLC values must be positive")
    if (bars["high"] < bars[["open", "close"]].max(axis=1)).any():
        raise DataValidationError("high is below open or close")
    if (bars["low"] > bars[["open", "close"]].min(axis=1)).any():
        raise DataValidationError("low is above open or close")
    missing_dates = missing_daily_timestamps(bars)
    if missing_dates:
        preview = [item.date().isoformat() for item in missing_dates[:5]]
        raise DataValidationError(f"V3 full-history input has missing dates: {preview}")
    minimum = max(60, 3 * config.segmentation.min_segment_days)
    if len(bars) < minimum:
        raise DataValidationError(f"V3 requires at least {minimum} closed daily bars")
    return bars


def _analysis_frame(bars: pd.DataFrame, config: V3Config) -> pd.DataFrame:
    settings = config.segmentation
    close = bars["close"].astype(float)
    log_close = np.log(close)
    returns = log_close.diff().fillna(0.0)
    atr = _wilder_atr(bars, settings.atr_window)
    natr = (atr / close).replace([np.inf, -np.inf], np.nan).bfill().ffill()
    realized = returns.rolling(
        settings.volatility_window,
        min_periods=max(3, settings.volatility_window // 2),
    ).std(ddof=1)
    realized = realized.bfill().ffill().clip(lower=EPSILON)
    trend = (log_close - log_close.shift(settings.signal_window)) / (
        realized * math.sqrt(settings.signal_window) + EPSILON
    )
    efficiency = close.rolling(settings.signal_window + 1, min_periods=3).apply(
        _efficiency_ratio,
        raw=True,
    )
    output = pd.DataFrame(
        {
            "log_close": log_close,
            "return": returns,
            "atr": atr,
            "natr": natr,
            "rolling_volatility": realized * math.sqrt(365.0),
            "trend_signal": trend,
            "volatility_signal": np.log(realized + EPSILON),
            "efficiency_signal": efficiency,
        }
    )
    for column in ("trend_signal", "volatility_signal", "efficiency_signal"):
        output[column] = _robust_standardize(output[column].bfill().ffill().fillna(0.0))
    return output


def _adaptive_zigzag(
    log_close: np.ndarray,
    natr: np.ndarray,
    *,
    atr_multiplier: float,
    minimum_return: float,
) -> list[_Pivot]:
    minimum_log_move = math.log1p(minimum_return)
    direction = 0
    high_index = low_index = 0
    pivots: list[_Pivot] = []
    for index in range(1, len(log_close)):
        if direction == 0:
            if log_close[index] > log_close[high_index]:
                high_index = index
            if log_close[index] < log_close[low_index]:
                low_index = index
            rise = log_close[index] - log_close[low_index]
            fall = log_close[high_index] - log_close[index]
            if rise >= _pivot_threshold(natr[low_index], atr_multiplier, minimum_log_move):
                confirmation = rise / max(natr[low_index], EPSILON)
                pivots.append(
                    _Pivot(
                        low_index,
                        "TROUGH",
                        confirmation,
                        confirmation_strength_atr=confirmation,
                        reversal_persistence_days=index - low_index,
                    )
                )
                direction = 1
                high_index = index
            elif fall >= _pivot_threshold(natr[high_index], atr_multiplier, minimum_log_move):
                confirmation = fall / max(natr[high_index], EPSILON)
                pivots.append(
                    _Pivot(
                        high_index,
                        "PEAK",
                        confirmation,
                        confirmation_strength_atr=confirmation,
                        reversal_persistence_days=index - high_index,
                    )
                )
                direction = -1
                low_index = index
            continue
        if direction > 0:
            if log_close[index] >= log_close[high_index]:
                high_index = index
                continue
            reversal = log_close[high_index] - log_close[index]
            if reversal >= _pivot_threshold(natr[high_index], atr_multiplier, minimum_log_move):
                confirmation = reversal / max(natr[high_index], EPSILON)
                pivots.append(
                    _Pivot(
                        high_index,
                        "PEAK",
                        confirmation,
                        confirmation_strength_atr=confirmation,
                        reversal_persistence_days=index - high_index,
                    )
                )
                direction = -1
                low_index = index
        else:
            if log_close[index] <= log_close[low_index]:
                low_index = index
                continue
            reversal = log_close[index] - log_close[low_index]
            if reversal >= _pivot_threshold(natr[low_index], atr_multiplier, minimum_log_move):
                confirmation = reversal / max(natr[low_index], EPSILON)
                pivots.append(
                    _Pivot(
                        low_index,
                        "TROUGH",
                        confirmation,
                        confirmation_strength_atr=confirmation,
                        reversal_persistence_days=index - low_index,
                    )
                )
                direction = 1
                high_index = index
    pivots = [pivot for pivot in pivots if pivot.index > 0]
    completed: list[_Pivot] = []
    for index, pivot in enumerate(pivots):
        full_swing_strength = pivot.strength_atr
        incoming_strength = 0.0
        persistence_days = pivot.reversal_persistence_days
        if index > 0:
            previous_pivot = pivots[index - 1]
            incoming_strength = abs(log_close[pivot.index] - log_close[previous_pivot.index]) / max(
                natr[pivot.index], EPSILON
            )
        if index + 1 < len(pivots):
            next_pivot = pivots[index + 1]
            persistence_days = max(persistence_days, next_pivot.index - pivot.index)
            full_swing_strength = max(
                full_swing_strength,
                abs(log_close[next_pivot.index] - log_close[pivot.index])
                / max(natr[pivot.index], EPSILON),
            )
        completed.append(
            _Pivot(
                pivot.index,
                pivot.kind,
                full_swing_strength,
                incoming_strength,
                pivot.confirmation_strength_atr,
                persistence_days,
            )
        )
    return completed


def _is_trend_end_pivot(pivot: _Pivot, config: V3Config) -> bool:
    settings = config.segmentation
    return (
        pivot.incoming_strength_atr >= settings.trend_end_incoming_atr_min
        and pivot.confirmation_strength_atr >= settings.trend_end_reversal_atr_min
        and pivot.reversal_persistence_days >= settings.trend_end_persistence_days
    )


def _pivot_threshold(natr: float, multiplier: float, minimum_log_move: float) -> float:
    return max(multiplier * max(float(natr), EPSILON), minimum_log_move)


def _nearest_pivot_boundary(
    endpoint: int,
    pivots: dict[int, _Pivot],
    radius: int,
) -> int | None:
    nearby = [index for index in pivots if abs(index - endpoint) <= radius]
    if not nearby:
        return None
    return min(nearby, key=lambda index: (abs(index - endpoint), -pivots[index].strength_atr))


def _statistical_boundary_score(signal: np.ndarray, index: int, width: int) -> float:
    span = max(width, 3)
    left = signal[max(0, index - span) : index]
    right = signal[index : min(len(signal), index + span)]
    if len(left) < 2 or len(right) < 2:
        return 0.0
    distance = float(np.linalg.norm(np.mean(right, axis=0) - np.mean(left, axis=0)))
    return float(np.clip(1.0 - math.exp(-distance / 2.0), 0.0, 1.0))


def _pivot_score(strength_atr: float) -> float:
    return float(np.clip(1.0 - math.exp(-strength_atr / 3.0), 0.0, 1.0))


def _keep_stronger(candidates: dict[int, Boundary], candidate: Boundary) -> None:
    existing = candidates.get(candidate.index)
    if existing is None or candidate.score > existing.score:
        candidates[candidate.index] = candidate


def _segment_metrics(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    start: int,
    end: int,
) -> SegmentMetrics:
    close = bars["close"].iloc[start : end + 1].to_numpy(dtype=float)
    high = bars["high"].iloc[start : end + 1].to_numpy(dtype=float)
    low = bars["low"].iloc[start : end + 1].to_numpy(dtype=float)
    log_price = np.log(close)
    returns = np.diff(log_price)
    net_log_return = float(log_price[-1] - log_price[0])
    cumulative_return = float(math.expm1(net_log_return))
    median_natr = float(np.nanmedian(features["natr"].iloc[start : end + 1]))
    atr_move = abs(net_log_return) / max(median_natr, EPSILON)
    x = np.arange(len(log_price), dtype=float)
    if len(log_price) == 1:
        slope = 0.0
        fitted = log_price.copy()
    else:
        slope, intercept = np.polyfit(x, log_price, 1)
        fitted = slope * x + intercept
    residual = float(np.sum((log_price - fitted) ** 2))
    total = float(np.sum((log_price - np.mean(log_price)) ** 2))
    r2 = 1.0 if total <= EPSILON else max(0.0, 1.0 - residual / total)
    path = float(np.sum(np.abs(returns)))
    efficiency = abs(net_log_return) / max(path, EPSILON)
    signs = np.sign(returns)
    nonzero = signs[signs != 0]
    positive_ratio = float(np.mean(nonzero > 0)) if len(nonzero) else 0.5
    negative_ratio = float(np.mean(nonzero < 0)) if len(nonzero) else 0.5
    consistency = max(positive_ratio, negative_ratio)
    reversals = float(np.sum(nonzero[1:] != nonzero[:-1])) if len(nonzero) > 1 else 0.0
    reversal_rate = reversals / max(len(nonzero) - 1, 1)
    running_high = np.maximum.accumulate(log_price)
    running_low = np.minimum.accumulate(log_price)
    max_pullback = float(np.max(running_high - log_price)) / max(abs(net_log_return), median_natr)
    max_rebound = float(np.max(log_price - running_low)) / max(abs(net_log_return), median_natr)
    range_pct = float(np.max(high) / np.min(low) - 1.0)
    realized_volatility = (
        float(np.std(returns, ddof=1) * math.sqrt(365.0)) if len(returns) > 1 else 0.0
    )
    reference_vol = features["rolling_volatility"].dropna().to_numpy(dtype=float)
    volatility_rank = _percentile_rank(reference_vol, realized_volatility)
    normalized_range = range_pct / math.sqrt(max(len(close) - 1, 1))
    rolling_range = (
        bars["high"].rolling(21, min_periods=7).max() / bars["low"].rolling(21, min_periods=7).min()
        - 1.0
    ) / math.sqrt(20.0)
    range_rank = _percentile_rank(rolling_range.dropna().to_numpy(dtype=float), normalized_range)
    range_atr_units = range_pct / max(median_natr * math.sqrt(max(len(close), 1)), EPSILON)
    range_scale = float(np.clip((range_atr_units - 1.5) / 2.5, 0.0, 1.0))
    width_score = 0.55 * volatility_rank + 0.30 * range_rank + 0.15 * range_scale
    if len(returns) > 1 and float(np.std(returns, ddof=1)) > EPSILON:
        direction_t = float(np.mean(returns) / np.std(returns, ddof=1) * math.sqrt(len(returns)))
    else:
        direction_t = math.copysign(4.0, net_log_return) if net_log_return else 0.0
    direction_score = (
        0.40 * float(np.clip(atr_move / 3.0, 0.0, 1.0))
        + 0.35 * float(np.clip(abs(direction_t) / 2.0, 0.0, 1.0))
        + 0.25 * float(np.clip((consistency - 0.5) / 0.30, 0.0, 1.0))
    )
    adverse = max_pullback if cumulative_return >= 0.0 else max_rebound
    trend_quality = (
        0.35 * float(np.clip(efficiency, 0.0, 1.0))
        + 0.30 * float(np.clip(r2, 0.0, 1.0))
        + 0.20 * (1.0 - float(np.clip(adverse, 0.0, 1.0)))
        + 0.15 * (1.0 - float(np.clip(reversal_rate, 0.0, 1.0)))
    )
    return SegmentMetrics(
        cumulative_return=cumulative_return,
        atr_move=atr_move,
        slope=float(slope),
        r2=r2,
        efficiency_ratio=efficiency,
        direction_consistency=consistency,
        reversal_rate=reversal_rate,
        max_pullback=max_pullback,
        max_rebound=max_rebound,
        range_pct=range_pct,
        realized_volatility=realized_volatility,
        volatility_rank=volatility_rank,
        range_rank=range_rank,
        width_score=width_score,
        direction_t=direction_t,
        direction_score=direction_score,
        trend_quality=trend_quality,
    )


def _classify_segment(
    metrics: SegmentMetrics,
    duration: int,
    config: V3Config,
) -> tuple[RegimeState, float]:
    family, _ = _classify_macro(metrics, duration, config)
    return _classify_with_family(metrics, duration, family, config)


def _classify_macro(
    metrics: SegmentMetrics,
    duration: int,
    config: V3Config,
) -> tuple[str, float]:
    settings = config.classification
    directional = (
        metrics.direction_score >= settings.direction_score_min
        and metrics.atr_move >= settings.direction_atr_min
        and (
            abs(metrics.direction_t) >= settings.direction_t_min or metrics.efficiency_ratio >= 0.28
        )
    )
    directional = directional or _is_strong_displacement(metrics, duration, config)
    if directional:
        family = "UP" if metrics.cumulative_return >= 0.0 else "DOWN"
        confidence = (
            0.48
            + 0.34 * metrics.direction_score
            + 0.18
            * min(
                metrics.atr_move / 4.0,
                1.0,
            )
        )
        return family, float(np.clip(confidence, 0.0, 0.98))
    flatness = 1.0 - float(np.clip(metrics.direction_score, 0.0, 1.0))
    confidence = 0.50 + 0.34 * flatness + 0.16 * (1.0 - min(metrics.atr_move / 2.0, 1.0))
    return "RANGE", float(np.clip(confidence, 0.0, 0.96))


def _classify_with_family(
    metrics: SegmentMetrics,
    duration: int,
    family: str,
    config: V3Config,
) -> tuple[RegimeState, float]:
    settings = config.classification
    if family in {"UP", "DOWN"}:
        upward = family == "UP"
        adverse = metrics.max_pullback if upward else metrics.max_rebound
        unilateral_by_quality = (
            metrics.efficiency_ratio >= settings.unilateral_er_min
            and metrics.r2 >= settings.unilateral_r2_min
            and adverse <= settings.unilateral_pullback_max
            and metrics.reversal_rate <= settings.unilateral_reversal_rate_max
        )
        direction_matches = (metrics.cumulative_return >= 0.0) == upward
        unilateral_by_displacement = direction_matches and _is_strong_displacement(
            metrics,
            duration,
            config,
        )
        unilateral_by_quality = direction_matches and unilateral_by_quality
        unilateral = unilateral_by_quality or unilateral_by_displacement
        if upward:
            state = RegimeState.UNILATERAL_UP if unilateral else RegimeState.CHOPPY_UP
        else:
            state = RegimeState.UNILATERAL_DOWN if unilateral else RegimeState.CHOPPY_DOWN
        class_margin = abs(metrics.trend_quality - 0.58)
        confidence = 0.48 + 0.30 * metrics.direction_score + 0.22 * min(class_margin / 0.25, 1.0)
        return state, float(np.clip(confidence, 0.0, 0.98))
    if family != "RANGE":
        raise ValueError(f"unsupported macro family: {family}")
    absolute_range_threshold = max(
        settings.wide_absolute_range_min,
        settings.wide_range_duration_scale * math.sqrt(max(duration, 1)),
    )
    wide_by_absolute_range = metrics.range_pct >= absolute_range_threshold
    state = (
        RegimeState.WIDE_RANGE
        if metrics.width_score >= settings.wide_width_score or wide_by_absolute_range
        else RegimeState.NARROW_RANGE
    )
    flatness = 1.0 - float(np.clip(metrics.direction_score, 0.0, 1.0))
    relative_margin = abs(metrics.width_score - settings.wide_width_score) / 0.35
    absolute_margin = abs(metrics.range_pct - absolute_range_threshold) / max(
        absolute_range_threshold,
        EPSILON,
    )
    width_margin = min(max(relative_margin, absolute_margin), 1.0)
    confidence = 0.46 + 0.30 * flatness + 0.24 * width_margin
    return state, float(np.clip(confidence, 0.0, 0.96))


def _preserve_short_interval(interval: _HierarchicalInterval, config: V3Config) -> bool:
    settings = config.segmentation
    return (
        interval.metrics.atr_move >= settings.short_segment_preserve_atr
        or abs(interval.metrics.cumulative_return) >= settings.short_segment_preserve_return
    )


def _is_strong_displacement(
    metrics: SegmentMetrics,
    duration: int,
    config: V3Config,
) -> bool:
    """Promote a fast, large net move even when its daily path contains pullbacks."""
    settings = config.classification
    net_log_return = abs(math.log1p(metrics.cumulative_return))
    daily_log_return = net_log_return / max(duration - 1, 1)
    return (
        abs(metrics.cumulative_return) >= settings.strong_move_return_min
        and metrics.atr_move >= settings.strong_move_atr_min
        and daily_log_return >= settings.strong_move_daily_log_return_min
        and metrics.direction_score >= settings.strong_move_direction_score_min
    )


def _daily_feature_snapshot(
    timestamp: pd.Timestamp,
    atr: float,
    close: float,
    segment: V3Segment,
) -> FeatureSnapshot:
    metrics = segment.metrics
    direction = 1 if metrics.cumulative_return > 0 else -1 if metrics.cumulative_return < 0 else 0
    trend_score = 100.0 * metrics.direction_score * direction
    adverse_up = metrics.max_pullback
    adverse_down = metrics.max_rebound
    return FeatureSnapshot(
        as_of_time=timestamp.to_pydatetime(),
        trend_score=trend_score,
        ret_z_10=metrics.direction_t,
        ret_z_20=metrics.direction_t,
        ret_z_30=metrics.direction_t,
        slope_30=metrics.slope,
        slope_return_30=float(math.expm1(metrics.slope * max(segment.duration - 1, 1))),
        r2_30=metrics.r2,
        er_30=metrics.efficiency_ratio,
        atr_14=float(atr),
        natr_14=float(atr / max(float(close), EPSILON)),
        move_atr_30=metrics.atr_move,
        adx_14=0.0,
        plus_di_14=0.0,
        minus_di_14=0.0,
        majority_direction=direction,
        vote_agreement=metrics.direction_consistency,
        reversal_count_30=metrics.reversal_rate * max(segment.duration - 2, 1),
        reversal_rate_30=metrics.reversal_rate,
        monotonic_score=100.0 * metrics.trend_quality,
        range_pct_30=metrics.range_pct,
        rv_30=metrics.realized_volatility,
        range_rank=metrics.range_rank,
        rv_rank=metrics.volatility_rank,
        width_score=100.0 * metrics.width_score,
        trend_score_delta=0.0,
        monotonic_score_delta=0.0,
        width_score_delta=0.0,
        adx_delta=0.0,
        trend_evidence_score=100.0 * metrics.direction_score,
        adaptive_er=metrics.efficiency_ratio,
        effective_move_atr=metrics.atr_move,
        swing_direction_score=trend_score,
        up_pullback_ratio=adverse_up,
        down_rebound_ratio=adverse_down,
        up_path_score=100.0 * metrics.trend_quality if direction > 0 else 0.0,
        down_path_score=100.0 * metrics.trend_quality if direction < 0 else 0.0,
        v3_ready=True,
        segment_id=segment.segment_id,
        segment_duration=segment.duration,
        segment_return=metrics.cumulative_return,
        segment_atr_move=metrics.atr_move,
        segment_slope=metrics.slope,
        segment_r2=metrics.r2,
        segment_er=metrics.efficiency_ratio,
        segment_direction_consistency=metrics.direction_consistency,
        segment_reversal_rate=metrics.reversal_rate,
        segment_max_pullback=metrics.max_pullback,
        segment_max_rebound=metrics.max_rebound,
        segment_range_pct=metrics.range_pct,
        segment_realized_volatility=metrics.realized_volatility,
        segment_width_score=metrics.width_score,
        segment_direction_score=metrics.direction_score,
        segment_trend_quality=metrics.trend_quality,
        segment_start_boundary_score=segment.start_boundary_score,
        segment_end_boundary_score=segment.end_boundary_score,
        segment_is_open=segment.is_open,
        hindsight_label=True,
    )


def _perfect_quality() -> DataQuality:
    return DataQuality(
        score=1.0,
        completeness=1.0,
        continuity=1.0,
        freshness=1.0,
        source_status_score=1.0,
        unrepaired_ratio=1.0,
        confidence_cap=1.0,
        usable_for_transition=True,
        flags=("OFFLINE_HINDSIGHT_LABEL",),
    )


def _wilder_atr(bars: pd.DataFrame, period: int) -> pd.Series:
    previous_close = bars["close"].shift(1)
    true_range = pd.concat(
        [
            bars["high"] - bars["low"],
            (bars["high"] - previous_close).abs(),
            (bars["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()


def _robust_standardize(series: pd.Series) -> pd.Series:
    median = float(series.median())
    scale = float(series.quantile(0.75) - series.quantile(0.25))
    if scale <= EPSILON:
        scale = float(series.std(ddof=0))
    return (series - median) / max(scale, EPSILON)


def _efficiency_ratio(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    path = float(np.sum(np.abs(np.diff(values))))
    return float(abs(values[-1] - values[0]) / max(path, EPSILON))


def _percentile_rank(reference: np.ndarray, value: float) -> float:
    if len(reference) == 0:
        return 0.5
    return float(np.mean(reference <= value))


def _state_family(state: RegimeState) -> str:
    if state in {RegimeState.UNILATERAL_UP, RegimeState.CHOPPY_UP}:
        return "UP"
    if state in {RegimeState.UNILATERAL_DOWN, RegimeState.CHOPPY_DOWN}:
        return "DOWN"
    return "RANGE"


def _bars_digest(bars: pd.DataFrame) -> str:
    rows = []
    for row in bars.itertuples(index=False):
        rows.append(
            {
                "timestamp": pd.Timestamp(row.timestamp).isoformat(),
                "open": round(float(row.open), 8),
                "high": round(float(row.high), 8),
                "low": round(float(row.low), 8),
                "close": round(float(row.close), 8),
            }
        )
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _utc_day(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(UTC)
    else:
        timestamp = timestamp.tz_convert(UTC)
    return timestamp.normalize()
