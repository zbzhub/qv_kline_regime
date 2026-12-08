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
from .config import V4Config, load_v4_config, v4_config_digest
from .models import Boundary, V4HistoryRun, V4Segment, V4SegmentMetrics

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
class _WidthReference:
    volatility: np.ndarray
    duration_adjusted_range: np.ndarray


class V4HistoricalRegimeEngine:
    """Offline historical segmentation with independent D, Q and W semantics."""

    def __init__(self, config: V4Config | None = None):
        self.config = config or load_v4_config()
        self.config.validate()
        self.config_digest = v4_config_digest(self.config)

    def classify_history(
        self,
        bars: pd.DataFrame,
        *,
        label_start: str | None = None,
        end: str | None = None,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> V4HistoryRun:
        prepared = _prepare_v4_bars(bars, self.config, end=end)
        label_start_time = _utc_day(label_start or self.config.data.label_start_date)
        if label_start_time > prepared["timestamp"].iloc[-1]:
            raise DataValidationError("V4 label_start is after the last closed daily bar")

        width_references = _build_width_references(prepared, self.config)
        feature_frame = _analysis_frame(prepared, self.config, width_references)
        metric_cache: dict[tuple[int, int], V4SegmentMetrics] = {}
        boundaries = self._detect_boundaries(feature_frame)
        boundaries = self._merge_weak_boundaries(
            prepared,
            feature_frame,
            width_references,
            boundaries,
            metric_cache,
        )
        boundaries = self._refine_heterogeneous_segments(
            prepared,
            feature_frame,
            width_references,
            boundaries,
            metric_cache,
        )
        segments = self._build_segments(
            prepared,
            feature_frame,
            width_references,
            boundaries,
            metric_cache,
        )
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
            raise DataValidationError("V4 produced no daily labels in the requested period")
        return V4HistoryRun(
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
        signal_columns = [
            "trend_signal",
            "volatility_signal",
            "efficiency_signal",
            "path_quality_signal",
        ]
        score_columns = [
            "boundary_signed_d",
            "boundary_q",
            "boundary_log_volatility",
            "boundary_w",
        ]
        signal = features[signal_columns].to_numpy(dtype=float)
        score_signal = features[score_columns].to_numpy(dtype=float)
        log_close = features["log_close"].to_numpy(dtype=float)
        natr = features["natr"].to_numpy(dtype=float)
        pelt_ends = (
            rpt.Pelt(model="rbf", min_size=settings.min_segment_days, jump=1)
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
                score_signal,
                boundary_index,
                settings.min_segment_days,
            )
            if pivot is None:
                candidate = Boundary(boundary_index, "STATISTICAL_CHANGE", statistical_score)
            else:
                candidate = Boundary(
                    boundary_index,
                    f"PRICE_{pivot.kind}",
                    max(statistical_score, _pivot_score(pivot.strength_atr)),
                    pivot.index,
                )
            _keep_stronger(candidates, candidate)

        for boundary_index, pivot in pivot_boundaries.items():
            if pivot.strength_atr >= settings.strong_pivot_atr:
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
            if (
                follow_boundary_index >= len(features)
                or follow_boundary_index in pivot_boundaries
                or follow_through.index - pivot.index < settings.min_segment_days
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

        side = settings.semantic_side_days
        semantic_columns = ["semantic_d", "semantic_q", "semantic_w"]
        semantic = features[semantic_columns].to_numpy(dtype=float)
        for boundary_index in range(side, len(features) - side + 1):
            before = np.median(semantic[boundary_index - side : boundary_index], axis=0)
            after = np.median(semantic[boundary_index : boundary_index + side], axis=0)
            deltas = np.abs(after - before)
            if not (
                deltas[0] >= settings.semantic_dq_delta_min
                or deltas[1] >= settings.semantic_dq_delta_min
                or deltas[2] >= settings.semantic_w_delta_min
            ):
                continue
            kind = _semantic_boundary_kind(deltas)
            score = _statistical_boundary_score(
                score_signal,
                boundary_index,
                settings.min_segment_days,
            )
            if score < settings.semantic_boundary_score_min:
                continue
            _keep_stronger(candidates, Boundary(boundary_index, kind, score))

        selected = [Boundary(0, "DATA_START", 1.0)]
        occupied = [0, len(features)]
        for candidate in sorted(candidates.values(), key=lambda item: item.score, reverse=True):
            nearest = min(abs(candidate.index - existing) for existing in occupied)
            if nearest < settings.min_segment_days:
                continue
            selected.append(candidate)
            occupied.append(candidate.index)
        selected.append(Boundary(len(features), "DATA_CUTOFF", 0.0))
        return sorted(selected, key=lambda item: item.index)

    def _merge_weak_boundaries(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict[int, _WidthReference],
        boundaries: list[Boundary],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> list[Boundary]:
        settings = self.config.segmentation
        while len(boundaries) > 2:
            segments = self._build_segments(
                bars, features, width_references, boundaries, metric_cache
            )
            remove_index: int | None = None
            for index, (left, right) in enumerate(zip(segments[:-1], segments[1:], strict=True)):
                boundary = boundaries[index + 1]
                if left.state != right.state or boundary.score >= settings.boundary_merge_score:
                    continue
                deltas = _dqw_delta(left.metrics, right.metrics)
                if max(deltas) >= settings.merge_feature_delta_max:
                    continue
                merged_metrics = self._metrics(
                    bars,
                    features,
                    width_references,
                    left.start_index,
                    right.end_index,
                    metric_cache,
                )
                merged_state, _, _ = _classify_segment(merged_metrics, self.config)
                if merged_state != left.state:
                    continue
                split = self._best_heterogeneity_split(
                    bars,
                    features,
                    width_references,
                    left.start_index,
                    right.end_index,
                    metric_cache,
                )
                if split is None:
                    remove_index = index + 1
                    break
            if remove_index is None:
                return boundaries
            boundaries = boundaries[:remove_index] + boundaries[remove_index + 1 :]
        return boundaries

    def _refine_heterogeneous_segments(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict[int, _WidthReference],
        boundaries: list[Boundary],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> list[Boundary]:
        while True:
            segments = self._build_segments(
                bars, features, width_references, boundaries, metric_cache
            )
            additions: list[Boundary] = []
            for segment in segments:
                split = self._best_heterogeneity_split(
                    bars,
                    features,
                    width_references,
                    segment.start_index,
                    segment.end_index,
                    metric_cache,
                )
                if split is not None:
                    additions.append(split)
            if not additions:
                return boundaries
            existing = {boundary.index for boundary in boundaries}
            boundaries = sorted(
                boundaries + [item for item in additions if item.index not in existing],
                key=lambda item: item.index,
            )

    def _best_heterogeneity_split(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict[int, _WidthReference],
        start: int,
        end: int,
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> Boundary | None:
        settings = self.config.segmentation
        if end - start + 1 < settings.heterogeneity_min_days:
            return None
        best: tuple[float, int, np.ndarray] | None = None
        for split in range(start + settings.min_segment_days, end - settings.min_segment_days + 2):
            left = self._metrics(
                bars, features, width_references, start, split - 1, metric_cache
            )
            right = self._metrics(bars, features, width_references, split, end, metric_cache)
            left_state, left_confidence, _ = _classify_segment(left, self.config)
            right_state, right_confidence, _ = _classify_segment(right, self.config)
            if left_state == right_state:
                continue
            deltas = np.asarray(_dqw_delta(left, right), dtype=float)
            separation = float(np.max(deltas))
            if separation < settings.heterogeneity_delta_min:
                continue
            if min(left_confidence, right_confidence) < settings.heterogeneity_confidence_min:
                continue
            if best is None or separation > best[0]:
                best = (separation, split, deltas)
        if best is None:
            return None
        separation, split, deltas = best
        return Boundary(
            split,
            _semantic_boundary_kind(deltas, prefix="SEMANTIC_SPLIT"),
            float(np.clip(1.0 - math.exp(-separation / 2.0), 0.0, 1.0)),
        )

    def _metrics(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict[int, _WidthReference],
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
                self.config,
            )
        return metric_cache[key]

    def _build_segments(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        width_references: dict[int, _WidthReference],
        boundaries: list[Boundary],
        metric_cache: dict[tuple[int, int], V4SegmentMetrics],
    ) -> tuple[V4Segment, ...]:
        output: list[V4Segment] = []
        for segment_id, (start_boundary, end_boundary) in enumerate(
            zip(boundaries[:-1], boundaries[1:], strict=True), start=1
        ):
            start = start_boundary.index
            end = end_boundary.index - 1
            metrics = self._metrics(
                bars, features, width_references, start, end, metric_cache
            )
            state, confidence, reason_codes = _classify_segment(metrics, self.config)
            is_open = end_boundary.kind == "DATA_CUTOFF"
            if is_open:
                confidence = min(confidence, self.config.classification.open_segment_confidence_cap)
                reason_codes = (*reason_codes, "OPEN_SEGMENT_LOW_CONFIDENCE")
            if start_boundary.kind.startswith("SEMANTIC_SPLIT_"):
                reason_codes = (*reason_codes, start_boundary.kind)
            output.append(
                V4Segment(
                    segment_id=segment_id,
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
                    reason_codes=tuple(dict.fromkeys(reason_codes)),
                    is_open=is_open,
                )
            )
        return tuple(output)

    def _expand_daily_results(
        self,
        bars: pd.DataFrame,
        segments: tuple[V4Segment, ...],
        *,
        label_start: pd.Timestamp,
        symbol: str,
        market: str,
        source: str,
    ) -> list[RegimeResult]:
        atr = _wilder_atr(bars, self.config.segmentation.atr_window)
        results: list[RegimeResult] = []
        previous_state: RegimeState | None = None
        first_visible_index = int(bars["timestamp"].searchsorted(label_start))
        for segment in segments:
            if segment.end_time < label_start.to_pydatetime():
                previous_state = segment.state
                continue
            start = max(segment.start_index, first_visible_index)
            for row_index in range(start, segment.end_index + 1):
                timestamp = bars["timestamp"].iloc[row_index]
                changed = row_index == segment.start_index and previous_state is not None
                reasons = [
                    "V4_OFFLINE_HINDSIGHT",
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
                            f"OFFLINE_SEGMENT_{segment.start_boundary_type}" if changed else None
                        ),
                        confidence=segment.confidence,
                        raw_confidence=segment.confidence,
                        transition_risk=0.0,
                        transition_rule="OFFLINE_HINDSIGHT_SEGMENT_V4",
                        features=_daily_feature_snapshot(
                            timestamp,
                            atr.iloc[row_index],
                            bars["close"].iloc[row_index],
                            segment,
                        ),
                        reason_codes=tuple(dict.fromkeys(reasons)),
                        quality=_perfect_quality(),
                        calculation_version=self.config.model.version,
                        config_digest=self.config_digest,
                        data_validation_version="v4_historical_validation_v1",
                    )
                )
            previous_state = segment.state
        return results


def _prepare_v4_bars(
    frame: pd.DataFrame,
    config: V4Config,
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
        raise DataValidationError(f"V4 full-history input has missing dates: {preview}")
    minimum = max(120, 3 * config.segmentation.min_segment_days)
    if len(bars) < minimum:
        raise DataValidationError(f"V4 requires at least {minimum} closed daily bars")
    return bars


def _build_width_references(
    bars: pd.DataFrame,
    config: V4Config,
) -> dict[int, _WidthReference]:
    close = bars["close"].astype(float)
    returns = np.log(close).diff()
    atr = _wilder_atr(bars, config.segmentation.atr_window)
    natr = (atr / close).replace([np.inf, -np.inf], np.nan).bfill().ffill()
    references: dict[int, _WidthReference] = {}
    for window in config.segmentation.width_reference_windows:
        realized = returns.rolling(window, min_periods=window).std(ddof=1) * math.sqrt(365.0)
        rolling_high = bars["high"].rolling(window, min_periods=window).max()
        rolling_low = bars["low"].rolling(window, min_periods=window).min()
        rolling_natr = natr.rolling(window, min_periods=window).median()
        range_atr = np.log(rolling_high / rolling_low) / rolling_natr.clip(lower=EPSILON)
        adjusted = range_atr / math.sqrt(window)
        references[window] = _WidthReference(
            volatility=realized.dropna().to_numpy(dtype=float),
            duration_adjusted_range=adjusted.dropna().to_numpy(dtype=float),
        )
    return references


def _analysis_frame(
    bars: pd.DataFrame,
    config: V4Config,
    width_references: dict[int, _WidthReference],
) -> pd.DataFrame:
    settings = config.segmentation
    close = bars["close"].astype(float)
    log_close = np.log(close)
    returns = log_close.diff().fillna(0.0)
    atr = _wilder_atr(bars, settings.atr_window)
    natr = (atr / close).replace([np.inf, -np.inf], np.nan).bfill().ffill()
    base = pd.DataFrame(
        {
            "log_close": log_close,
            "return": returns,
            "atr": atr,
            "natr": natr,
        }
    )
    rolling_volatility = returns.rolling(
        settings.volatility_window,
        min_periods=max(3, settings.volatility_window // 2),
    ).std(ddof=1) * math.sqrt(365.0)
    rolling_volatility = rolling_volatility.bfill().ffill().clip(lower=EPSILON)

    signal_metrics = _rolling_metrics(
        bars, base, settings.signal_window, width_references, config
    )
    semantic_metrics = _rolling_metrics(
        bars, base, settings.semantic_window, width_references, config
    )
    output = base.assign(
        rolling_volatility=rolling_volatility,
        trend_raw=signal_metrics["signed_d"],
        efficiency_raw=signal_metrics["er"],
        path_quality_raw=signal_metrics["q"],
        semantic_signed_d=semantic_metrics["signed_d"],
        semantic_d=semantic_metrics["d"],
        semantic_q=semantic_metrics["q"],
        semantic_w=semantic_metrics["w"],
    )
    output["trend_signal"] = _robust_standardize(output["trend_raw"])
    output["volatility_signal"] = _robust_standardize(
        np.log(output["rolling_volatility"] + EPSILON)
    )
    output["efficiency_signal"] = _robust_standardize(output["efficiency_raw"])
    output["path_quality_signal"] = _robust_standardize(output["path_quality_raw"])
    output["boundary_signed_d"] = _robust_standardize(output["semantic_signed_d"])
    output["boundary_q"] = _robust_standardize(output["semantic_q"])
    output["boundary_log_volatility"] = _robust_standardize(
        np.log(output["rolling_volatility"] + EPSILON)
    )
    output["boundary_w"] = _robust_standardize(output["semantic_w"])
    return output.bfill().ffill().fillna(0.0)


def _rolling_metrics(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    window: int,
    width_references: dict[int, _WidthReference],
    config: V4Config,
) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for end in range(len(bars)):
        start = max(0, end - window + 1)
        if end - start + 1 < 3:
            rows.append({"signed_d": 0.0, "d": 0.0, "er": 0.0, "q": 0.0, "w": 0.5})
            continue
        metrics = _segment_metrics(
            bars, features, start, end, width_references, config
        )
        direction = 1.0 if metrics.net_move > 0.0 else -1.0 if metrics.net_move < 0.0 else 0.0
        rows.append(
            {
                "signed_d": direction * metrics.direction_score,
                "d": metrics.direction_score,
                "er": metrics.efficiency_ratio,
                "q": metrics.path_quality,
                "w": metrics.width_score,
            }
        )
    return pd.DataFrame(rows)


def _segment_metrics(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    start: int,
    end: int,
    width_references: dict[int, _WidthReference],
    config: V4Config,
) -> V4SegmentMetrics:
    close = bars["close"].iloc[start : end + 1].to_numpy(dtype=float)
    high = bars["high"].iloc[start : end + 1].to_numpy(dtype=float)
    low = bars["low"].iloc[start : end + 1].to_numpy(dtype=float)
    log_price = np.log(close)
    returns = np.diff(log_price)
    net_move = float(log_price[-1] - log_price[0])
    abs_net_move = abs(net_move)
    cumulative_return = float(math.expm1(net_move))
    median_natr = float(np.nanmedian(features["natr"].iloc[start : end + 1]))
    atr_move = abs_net_move / max(median_natr, EPSILON)

    x = np.arange(len(log_price), dtype=float)
    slope, intercept = np.polyfit(x, log_price, 1)
    fitted = slope * x + intercept
    residual = float(np.sum((log_price - fitted) ** 2))
    total = float(np.sum((log_price - np.mean(log_price)) ** 2))
    r2 = 1.0 if total <= EPSILON else float(np.clip(1.0 - residual / total, 0.0, 1.0))
    path = float(np.sum(np.abs(returns)))
    efficiency = float(np.clip(abs_net_move / max(path, EPSILON), 0.0, 1.0))

    signs = np.sign(returns)
    nonzero = signs[signs != 0]
    direction = 1 if net_move > 0.0 else -1 if net_move < 0.0 else 0
    aligned_share = (
        float(np.mean(nonzero == direction)) if len(nonzero) and direction != 0 else 0.5
    )
    reversals = float(np.sum(nonzero[1:] != nonzero[:-1])) if len(nonzero) > 1 else 0.0
    reversal_rate = reversals / max(len(nonzero) - 1, 1)

    running_high = np.maximum.accumulate(log_price)
    running_low = np.minimum.accumulate(log_price)
    max_pullback = float(np.max(running_high - log_price)) / max(abs_net_move, median_natr)
    max_rebound = float(np.max(log_price - running_low)) / max(abs_net_move, median_natr)
    adverse_ratio = max_pullback if direction >= 0 else max_rebound
    adverse_component = 1.0 - float(np.clip(adverse_ratio, 0.0, 1.0))

    realized_volatility = (
        float(np.std(returns, ddof=1) * math.sqrt(365.0)) if len(returns) > 1 else 0.0
    )
    range_pct = float(np.max(high) / np.min(low) - 1.0)
    range_atr = float(math.log(np.max(high) / np.min(low)) / max(median_natr, EPSILON))
    duration_adjusted_range = range_atr / math.sqrt(len(close))
    reference_window = min(width_references, key=lambda item: (abs(item - len(close)), item))
    reference = width_references[reference_window]
    volatility_percentile = _percentile_rank(reference.volatility, realized_volatility)
    range_percentile = _percentile_rank(
        reference.duration_adjusted_range, duration_adjusted_range
    )
    width_score = 0.60 * volatility_percentile + 0.40 * range_percentile

    if len(returns) > 1 and float(np.std(returns, ddof=1)) > EPSILON:
        direction_t = abs(
            float(np.mean(returns) / np.std(returns, ddof=1) * math.sqrt(len(returns)))
        )
    else:
        direction_t = 4.0 if abs_net_move > 0.0 else 0.0
    direction_score = (
        0.45 * float(np.clip(atr_move / 3.0, 0.0, 1.0))
        + 0.35 * float(np.clip(direction_t / 2.0, 0.0, 1.0))
        + 0.20 * float(np.clip((aligned_share - 0.50) / 0.25, 0.0, 1.0))
    )
    path_quality = (
        0.35 * efficiency
        + 0.30 * r2
        + 0.20 * adverse_component
        + 0.15 * (1.0 - float(np.clip(reversal_rate, 0.0, 1.0)))
    )
    strong_displacement = _is_strong_displacement_values(
        cumulative_return,
        atr_move,
        abs_net_move / max(len(close) - 1, 1),
        direction_score,
        config,
    )
    return V4SegmentMetrics(
        net_move=net_move,
        cumulative_return=cumulative_return,
        atr_move=atr_move,
        slope=float(slope),
        r2=r2,
        efficiency_ratio=efficiency,
        aligned_share=aligned_share,
        reversal_rate=reversal_rate,
        max_pullback=max_pullback,
        max_rebound=max_rebound,
        adverse_ratio=adverse_ratio,
        adverse_component=adverse_component,
        range_pct=range_pct,
        realized_volatility=realized_volatility,
        volatility_percentile=volatility_percentile,
        range_atr=range_atr,
        duration_adjusted_range=duration_adjusted_range,
        range_percentile=range_percentile,
        width_score=width_score,
        direction_t=direction_t,
        direction_score=direction_score,
        path_quality=path_quality,
        strong_displacement=strong_displacement,
    )


def _classify_segment(
    metrics: V4SegmentMetrics,
    config: V4Config,
) -> tuple[RegimeState, float, tuple[str, ...]]:
    settings = config.classification
    directional = (
        metrics.direction_score >= settings.direction_score_min
        and metrics.atr_move >= settings.direction_atr_min
        and (
            metrics.direction_t >= settings.direction_t_min
            or metrics.efficiency_ratio >= settings.direction_er_aux_min
        )
    )
    direction_confidence = min(
        _lower_margin(metrics.direction_score, settings.direction_score_min, config),
        _lower_margin(metrics.atr_move, settings.direction_atr_min, config),
        max(
            _lower_margin(metrics.direction_t, settings.direction_t_min, config),
            _lower_margin(metrics.efficiency_ratio, settings.direction_er_aux_min, config),
        ),
    )
    reasons: list[str] = []
    if directional:
        upward = metrics.net_move > 0.0
        reasons.append("DIRECTION_UP" if upward else "DIRECTION_DOWN")
        unilateral = (
            metrics.path_quality >= settings.unilateral_quality_min
            and metrics.efficiency_ratio >= settings.unilateral_er_min
            and metrics.adverse_ratio <= settings.unilateral_adverse_max
        )
        if unilateral:
            reasons.append("PATH_QUALITY_UNILATERAL")
            path_confidence = min(
                _lower_margin(metrics.path_quality, settings.unilateral_quality_min, config),
                _lower_margin(metrics.efficiency_ratio, settings.unilateral_er_min, config),
                _upper_margin(metrics.adverse_ratio, settings.unilateral_adverse_max, config),
            )
            state = RegimeState.UNILATERAL_UP if upward else RegimeState.UNILATERAL_DOWN
        else:
            reasons.append("PATH_QUALITY_OSCILLATING")
            path_confidence = max(
                _upper_margin(metrics.path_quality, settings.unilateral_quality_min, config),
                _upper_margin(metrics.efficiency_ratio, settings.unilateral_er_min, config),
                _lower_margin(metrics.adverse_ratio, settings.unilateral_adverse_max, config),
            )
            state = RegimeState.CHOPPY_UP if upward else RegimeState.CHOPPY_DOWN
        confidence = min(direction_confidence, path_confidence)
    else:
        reasons.append("DIRECTION_NOT_ESTABLISHED")
        no_direction_confidence = max(
            _upper_margin(metrics.direction_score, settings.direction_score_min, config),
            _upper_margin(metrics.atr_move, settings.direction_atr_min, config),
            min(
                _upper_margin(metrics.direction_t, settings.direction_t_min, config),
                _upper_margin(metrics.efficiency_ratio, settings.direction_er_aux_min, config),
            ),
        )
        if metrics.width_score >= settings.wide_width_score:
            state = RegimeState.WIDE_RANGE
            reasons.append("WIDE_RANGE")
            width_confidence = _lower_margin(
                metrics.width_score, settings.wide_width_score, config
            )
        else:
            state = RegimeState.NARROW_RANGE
            reasons.append("NARROW_RANGE")
            width_confidence = _upper_margin(
                metrics.width_score, settings.wide_width_score, config
            )
        confidence = min(no_direction_confidence, width_confidence)
    if metrics.strong_displacement:
        reasons.append("STRONG_DISPLACEMENT")
    return state, float(np.clip(confidence, 0.0, 1.0)), tuple(reasons)


def _lower_margin(value: float, threshold: float, config: V4Config) -> float:
    scale = max(threshold * config.classification.confidence_scale_fraction, EPSILON)
    return float(np.clip(0.5 + (value - threshold) / (2.0 * scale), 0.0, 1.0))


def _upper_margin(value: float, threshold: float, config: V4Config) -> float:
    scale = max(threshold * config.classification.confidence_scale_fraction, EPSILON)
    return float(np.clip(0.5 + (threshold - value) / (2.0 * scale), 0.0, 1.0))


def _is_strong_displacement_values(
    cumulative_return: float,
    atr_move: float,
    daily_log_return: float,
    direction_score: float,
    config: V4Config,
) -> bool:
    settings = config.classification
    return (
        abs(cumulative_return) >= settings.strong_move_return_min
        and atr_move >= settings.strong_move_atr_min
        and daily_log_return >= settings.strong_move_daily_log_return_min
        and direction_score >= settings.strong_move_direction_score_min
    )


def _daily_feature_snapshot(
    timestamp: pd.Timestamp,
    atr: float,
    close: float,
    segment: V4Segment,
) -> FeatureSnapshot:
    metrics = segment.metrics
    direction = 1 if metrics.net_move > 0.0 else -1 if metrics.net_move < 0.0 else 0
    trend_score = 100.0 * metrics.direction_score * direction
    return FeatureSnapshot(
        as_of_time=timestamp.to_pydatetime(),
        trend_score=trend_score,
        ret_z_10=metrics.direction_t * direction,
        ret_z_20=metrics.direction_t * direction,
        ret_z_30=metrics.direction_t * direction,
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
        vote_agreement=metrics.aligned_share,
        reversal_count_30=metrics.reversal_rate * max(segment.duration - 2, 1),
        reversal_rate_30=metrics.reversal_rate,
        monotonic_score=100.0 * metrics.path_quality,
        range_pct_30=metrics.range_pct,
        rv_30=metrics.realized_volatility,
        range_rank=metrics.range_percentile,
        rv_rank=metrics.volatility_percentile,
        width_score=100.0 * metrics.width_score,
        trend_score_delta=0.0,
        monotonic_score_delta=0.0,
        width_score_delta=0.0,
        adx_delta=0.0,
        trend_evidence_score=100.0 * metrics.direction_score,
        adaptive_er=metrics.efficiency_ratio,
        effective_move_atr=metrics.atr_move,
        swing_direction_score=trend_score,
        up_pullback_ratio=metrics.max_pullback,
        down_rebound_ratio=metrics.max_rebound,
        up_path_score=100.0 * metrics.path_quality if direction > 0 else 0.0,
        down_path_score=100.0 * metrics.path_quality if direction < 0 else 0.0,
        v3_ready=True,
        segment_id=segment.segment_id,
        segment_duration=segment.duration,
        segment_return=metrics.cumulative_return,
        segment_atr_move=metrics.atr_move,
        segment_slope=metrics.slope,
        segment_r2=metrics.r2,
        segment_er=metrics.efficiency_ratio,
        segment_direction_consistency=metrics.aligned_share,
        segment_reversal_rate=metrics.reversal_rate,
        segment_max_pullback=metrics.max_pullback,
        segment_max_rebound=metrics.max_rebound,
        segment_range_pct=metrics.range_pct,
        segment_realized_volatility=metrics.realized_volatility,
        segment_width_score=metrics.width_score,
        segment_direction_score=metrics.direction_score,
        segment_trend_quality=metrics.path_quality,
        segment_start_boundary_score=segment.start_boundary_score,
        segment_end_boundary_score=segment.end_boundary_score,
        segment_is_open=segment.is_open,
        hindsight_label=True,
        v4_ready=True,
        segment_aligned_share=metrics.aligned_share,
        segment_adverse_ratio=metrics.adverse_ratio,
        segment_direction_t=metrics.direction_t,
        segment_path_quality=metrics.path_quality,
        segment_strong_displacement=metrics.strong_displacement,
    )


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
            incoming_strength = (
                abs(log_close[pivot.index] - log_close[previous_pivot.index])
                / max(natr[pivot.index], EPSILON)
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


def _is_trend_end_pivot(pivot: _Pivot, config: V4Config) -> bool:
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


def _semantic_boundary_kind(
    deltas: np.ndarray,
    *,
    prefix: str = "SEMANTIC_CHANGE",
) -> str:
    labels = ("D", "Q", "W")
    return f"{prefix}_{labels[int(np.argmax(deltas))]}"


def _dqw_delta(
    left: V4SegmentMetrics,
    right: V4SegmentMetrics,
) -> tuple[float, float, float]:
    return (
        abs(left.direction_score - right.direction_score),
        abs(left.path_quality - right.path_quality),
        abs(left.width_score - right.width_score),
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


def _percentile_rank(reference: np.ndarray, value: float) -> float:
    if len(reference) == 0:
        return 0.5
    return float(np.mean(reference <= value))


def _bars_digest(bars: pd.DataFrame) -> str:
    rows = [
        {
            "timestamp": pd.Timestamp(row.timestamp).isoformat(),
            "open": round(float(row.open), 8),
            "high": round(float(row.high), 8),
            "low": round(float(row.low), 8),
            "close": round(float(row.close), 8),
        }
        for row in bars.itertuples(index=False)
    ]
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _utc_day(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(UTC)
    else:
        timestamp = timestamp.tz_convert(UTC)
    return timestamp.normalize()
