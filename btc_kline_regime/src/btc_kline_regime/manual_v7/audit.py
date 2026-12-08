from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_UP_STATES = {"UNILATERAL_UP", "CHOPPY_UP"}
_DOWN_STATES = {"UNILATERAL_DOWN", "CHOPPY_DOWN"}
_RANGE_STATES = {"NARROW_RANGE", "WIDE_RANGE"}
_DIRECTIONAL_STATES = _UP_STATES | _DOWN_STATES
_REVIEW_WEIGHTS = {
    "DIRECTION_CONTRADICTION": 3,
    "CHOPPY_STRONG_COUNTERTREND": 2,
    "UNILATERAL_STRONG_COUNTERTREND": 2,
    "UNILATERAL_WEAK_DISPLACEMENT": 2,
    "UNILATERAL_AMPLITUDE_TOO_SMALL": 3,
    "RANGE_DIRECTION_DOMINATED": 2,
    "NARROW_TOO_WIDE": 2,
    "WIDE_TOO_NARROW": 2,
    "RANGE_TOO_FEW_SWINGS": 1,
    "SEGMENT_TOO_SHORT": 3,
    "SHORT_SEGMENT": 1,
    "SHORT_SANDWICH_SEGMENT": 3,
}


@dataclass(frozen=True)
class V7AuditThresholds:
    direction_contradiction_return: float = 0.03
    choppy_countertrend_move: float = 0.08
    choppy_countertrend_recovery: float = 0.70
    choppy_dominant_return: float = 0.20
    choppy_dominant_min_swings: int = 5
    choppy_dominant_end_position: float = 0.75
    unilateral_countertrend_move: float = 0.12
    unilateral_countertrend_ratio: float = 0.55
    unilateral_min_displacement: float = 0.10
    unilateral_min_range: float = 0.15
    unilateral_min_directional_excursion: float = 0.45
    range_direction_share: float = 0.65
    range_direction_return: float = 0.10
    narrow_adjusted_range_max: float = 0.028
    narrow_total_range_max: float = 0.18
    wide_adjusted_range_min: float = 0.026
    wide_total_range_min: float = 0.16
    width_min_duration: int = 14
    min_segment_days: int = 5
    short_segment_days: int = 7
    short_sandwich_max_days: int = 7
    short_sandwich_outer_min_days: int = 14
    structural_bridge_min_range: float = 0.10
    structural_bridge_min_efficiency: float = 0.75
    short_trend_min_return: float = 0.07
    short_trend_min_efficiency: float = 0.75
    short_wide_min_range: float = 0.12
    short_narrow_max_range: float = 0.10
    swing_threshold: float = 0.05


def audit_v7_segments(
    bars: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    thresholds: V7AuditThresholds | None = None,
) -> pd.DataFrame:
    """Calculate review evidence without changing any human-authored label."""
    limits = thresholds or V7AuditThresholds()
    prepared = _prepare_bars(bars)
    rows = [
        _audit_segment(prepared, segment, limits)
        for segment in segments.itertuples(index=False)
    ]
    audit = pd.DataFrame(rows).sort_values("segment_id").reset_index(drop=True)
    return _apply_short_sandwich_reviews(audit, limits)


def flagged_segments(audit: pd.DataFrame) -> pd.DataFrame:
    return audit[audit["review_score"] > 0].sort_values(
        ["review_score", "segment_id"], ascending=[False, True]
    )


def _prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"source K-lines are missing columns: {sorted(missing)}")
    frame = bars.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.normalize()
    if "is_closed" in frame.columns:
        frame = frame[frame["is_closed"].astype(bool)]
    return frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last")


def _audit_segment(
    bars: pd.DataFrame,
    segment,
    limits: V7AuditThresholds,
) -> dict[str, object]:
    start = pd.Timestamp(segment.start_date)
    end = pd.Timestamp(segment.end_date)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    selected = bars[(bars["timestamp"] >= start) & (bars["timestamp"] <= end)]
    if selected.empty:
        raise ValueError(f"segment {segment.segment_id} has no source K-lines")

    prior = bars[bars["timestamp"] < start].tail(1)
    boundary_close = float(prior["close"].iloc[0]) if not prior.empty else float(
        selected["open"].iloc[0]
    )
    closes = selected["close"].to_numpy(dtype=float)
    path = np.concatenate(([boundary_close], closes))
    path_dates = [start - pd.Timedelta(days=1), *selected["timestamp"].tolist()]
    duration = len(selected)
    end_close = float(closes[-1])
    boundary_return = end_close / boundary_close - 1.0
    start_close = float(closes[0])
    net_return = end_close / start_close - 1.0
    high = float(selected["high"].max())
    low = float(selected["low"].min())
    range_pct = high / low - 1.0
    adjusted_range = float(np.log(high / low) / np.sqrt(duration))
    absolute_path = float(np.abs(np.diff(np.log(path))).sum())
    efficiency = abs(float(np.log(path[-1] / path[0]))) / absolute_path if absolute_path else 0.0
    end_position = (end_close - low) / (high - low) if high > low else 0.5
    directional_excursion = _directional_excursion(
        state=str(segment.state),
        boundary_close=boundary_close,
        high=high,
        low=low,
    )
    countertrend = _countertrend_evidence(path, path_dates, str(segment.state))
    swing_legs = _zigzag_legs(path, limits.swing_threshold)
    flags = _review_flags(
        state=str(segment.state),
        duration=duration,
        boundary_return=boundary_return,
        range_pct=range_pct,
        adjusted_range=adjusted_range,
        directional_efficiency=efficiency,
        end_position=end_position,
        directional_excursion=directional_excursion,
        countertrend_move=countertrend["move"],
        countertrend_ratio=countertrend["ratio"],
        swing_legs=swing_legs,
        limits=limits,
    )
    return {
        "segment_id": int(segment.segment_id),
        "start_date": start.date().isoformat(),
        "end_date": end.date().isoformat(),
        "state": str(segment.state),
        "duration_days": duration,
        "boundary_start_close": boundary_close,
        "start_close": start_close,
        "end_close": end_close,
        "boundary_return": boundary_return,
        "net_return": net_return,
        "range_pct": range_pct,
        "duration_adjusted_range": adjusted_range,
        "directional_efficiency": efficiency,
        "end_position": end_position,
        "directional_excursion": directional_excursion,
        "countertrend_move": countertrend["move"],
        "countertrend_recovery_ratio": countertrend["ratio"],
        "countertrend_start": countertrend["start"],
        "countertrend_end": countertrend["end"],
        "swing_legs_5pct": swing_legs,
        "review_score": sum(_REVIEW_WEIGHTS[flag] for flag in flags),
        "review_flags": "|".join(flags),
        "visual_rationale": str(segment.visual_rationale),
    }


def _apply_short_sandwich_reviews(
    audit: pd.DataFrame,
    limits: V7AuditThresholds,
) -> pd.DataFrame:
    reviewed = audit.copy()
    for index in range(1, len(reviewed) - 1):
        before = reviewed.iloc[index - 1]
        middle = reviewed.iloc[index]
        after = reviewed.iloc[index + 1]
        if before["state"] != after["state"]:
            continue
        if int(middle["duration_days"]) > limits.short_sandwich_max_days:
            continue
        if min(int(before["duration_days"]), int(after["duration_days"])) < (
            limits.short_sandwich_outer_min_days
        ):
            continue
        if _is_structural_range_bridge(before, middle, limits):
            continue
        existing = str(middle["review_flags"])
        flags = [flag for flag in existing.split("|") if flag]
        if "SHORT_SANDWICH_SEGMENT" not in flags:
            flags.append("SHORT_SANDWICH_SEGMENT")
            reviewed.at[index, "review_score"] = int(middle["review_score"]) + (
                _REVIEW_WEIGHTS["SHORT_SANDWICH_SEGMENT"]
            )
            reviewed.at[index, "review_flags"] = "|".join(flags)
    return reviewed


def _is_structural_range_bridge(
    before: pd.Series,
    middle: pd.Series,
    limits: V7AuditThresholds,
) -> bool:
    state = str(middle["state"])
    boundary_return = float(middle["boundary_return"])
    direction_matches = (state in _UP_STATES and boundary_return > 0.0) or (
        state in _DOWN_STATES and boundary_return < 0.0
    )
    return (
        str(before["state"]) in _RANGE_STATES
        and state in _DIRECTIONAL_STATES
        and direction_matches
        and float(middle["range_pct"]) >= limits.structural_bridge_min_range
        and float(middle["directional_efficiency"])
        >= limits.structural_bridge_min_efficiency
    )


def _countertrend_evidence(
    path: np.ndarray,
    dates: list[pd.Timestamp],
    state: str,
) -> dict[str, object]:
    if state in _DOWN_STATES:
        anchors = np.minimum.accumulate(path)
        moves = path / anchors - 1.0
        end_index = int(np.argmax(moves))
        start_index = int(np.argmin(path[: end_index + 1]))
        move = float(moves[end_index])
        denominator = path[0] - path[start_index]
        ratio = (
            float((path[end_index] - path[start_index]) / denominator)
            if denominator > 0
            else 0.0
        )
    elif state in _UP_STATES:
        anchors = np.maximum.accumulate(path)
        moves = 1.0 - path / anchors
        end_index = int(np.argmax(moves))
        start_index = int(np.argmax(path[: end_index + 1]))
        move = float(moves[end_index])
        denominator = path[start_index] - path[0]
        ratio = (
            float((path[start_index] - path[end_index]) / denominator)
            if denominator > 0
            else 0.0
        )
    else:
        return {"move": 0.0, "ratio": 0.0, "start": "", "end": ""}
    return {
        "move": move,
        "ratio": ratio,
        "start": pd.Timestamp(dates[start_index]).date().isoformat(),
        "end": pd.Timestamp(dates[end_index]).date().isoformat(),
    }


def _zigzag_legs(path: np.ndarray, threshold: float) -> int:
    if len(path) < 2:
        return 0
    pivot = float(path[0])
    direction = 0
    legs = 0
    extreme = pivot
    for value in path[1:]:
        value = float(value)
        if direction == 0:
            change = value / pivot - 1.0
            if abs(change) >= threshold:
                direction = 1 if change > 0 else -1
                extreme = value
                legs = 1
            continue
        if direction > 0:
            extreme = max(extreme, value)
            if value / extreme - 1.0 <= -threshold:
                direction = -1
                extreme = value
                legs += 1
        else:
            extreme = min(extreme, value)
            if value / extreme - 1.0 >= threshold:
                direction = 1
                extreme = value
                legs += 1
    return legs


def _review_flags(
    *,
    state: str,
    duration: int,
    boundary_return: float,
    range_pct: float,
    adjusted_range: float,
    directional_efficiency: float,
    end_position: float,
    directional_excursion: float,
    countertrend_move: float,
    countertrend_ratio: float,
    swing_legs: int,
    limits: V7AuditThresholds,
) -> list[str]:
    flags: list[str] = []
    if state in _UP_STATES and boundary_return <= -limits.direction_contradiction_return:
        flags.append("DIRECTION_CONTRADICTION")
    if state in _DOWN_STATES and boundary_return >= limits.direction_contradiction_return:
        flags.append("DIRECTION_CONTRADICTION")
    if state.startswith("CHOPPY_") and (
        countertrend_move >= limits.choppy_countertrend_move
        and countertrend_ratio >= limits.choppy_countertrend_recovery
        and not _choppy_direction_is_dominant(
            state=state,
            boundary_return=boundary_return,
            end_position=end_position,
            swing_legs=swing_legs,
            limits=limits,
        )
    ):
        flags.append("CHOPPY_STRONG_COUNTERTREND")
    if state.startswith("UNILATERAL_") and (
        countertrend_move >= limits.unilateral_countertrend_move
        and countertrend_ratio >= limits.unilateral_countertrend_ratio
    ):
        flags.append("UNILATERAL_STRONG_COUNTERTREND")
    if state.startswith("UNILATERAL_") and duration >= 7 and (
        abs(boundary_return) < limits.unilateral_min_displacement
        and range_pct < limits.unilateral_min_range
    ):
        flags.append("UNILATERAL_WEAK_DISPLACEMENT")
    if state.startswith("UNILATERAL_") and (
        directional_excursion < limits.unilateral_min_directional_excursion
    ):
        flags.append("UNILATERAL_AMPLITUDE_TOO_SMALL")
    if state in _RANGE_STATES and (
        abs(boundary_return) >= limits.range_direction_return
        and abs(boundary_return) / max(range_pct, 1e-12) >= limits.range_direction_share
        and swing_legs < 3
    ):
        flags.append("RANGE_DIRECTION_DOMINATED")
    if state == "NARROW_RANGE" and duration >= limits.width_min_duration and (
        adjusted_range > limits.narrow_adjusted_range_max
        or range_pct > limits.narrow_total_range_max
    ):
        flags.append("NARROW_TOO_WIDE")
    if state == "WIDE_RANGE" and duration >= limits.width_min_duration and (
        adjusted_range < limits.wide_adjusted_range_min
        and range_pct < limits.wide_total_range_min
    ):
        flags.append("WIDE_TOO_NARROW")
    if state == "WIDE_RANGE" and duration >= limits.width_min_duration and swing_legs < 2:
        flags.append("RANGE_TOO_FEW_SWINGS")
    if duration < limits.min_segment_days:
        flags.append("SEGMENT_TOO_SHORT")
    elif duration <= limits.short_segment_days and not _short_segment_is_salient(
        state=state,
        boundary_return=boundary_return,
        range_pct=range_pct,
        directional_efficiency=directional_efficiency,
        limits=limits,
    ):
        flags.append("SHORT_SEGMENT")
    return flags


def _directional_excursion(
    *,
    state: str,
    boundary_close: float,
    high: float,
    low: float,
) -> float:
    if state in _UP_STATES:
        return high / boundary_close - 1.0
    if state in _DOWN_STATES:
        return boundary_close / low - 1.0
    return 0.0


def _choppy_direction_is_dominant(
    *,
    state: str,
    boundary_return: float,
    end_position: float,
    swing_legs: int,
    limits: V7AuditThresholds,
) -> bool:
    if abs(boundary_return) < limits.choppy_dominant_return:
        return False
    if swing_legs < limits.choppy_dominant_min_swings:
        return False
    if state == "CHOPPY_UP":
        return end_position >= limits.choppy_dominant_end_position
    return end_position <= 1.0 - limits.choppy_dominant_end_position


def _short_segment_is_salient(
    *,
    state: str,
    boundary_return: float,
    range_pct: float,
    directional_efficiency: float,
    limits: V7AuditThresholds,
) -> bool:
    if state in _UP_STATES | _DOWN_STATES:
        return (
            abs(boundary_return) >= limits.short_trend_min_return
            and directional_efficiency >= limits.short_trend_min_efficiency
        )
    if state == "WIDE_RANGE":
        return range_pct >= limits.short_wide_min_range
    if state == "NARROW_RANGE":
        return range_pct <= limits.short_narrow_max_range
    return False
