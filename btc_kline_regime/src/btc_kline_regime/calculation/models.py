from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class RegimeState(StrEnum):
    UNILATERAL_UP = "UNILATERAL_UP"
    CHOPPY_UP = "CHOPPY_UP"
    NARROW_RANGE = "NARROW_RANGE"
    WIDE_RANGE = "WIDE_RANGE"
    UNILATERAL_DOWN = "UNILATERAL_DOWN"
    CHOPPY_DOWN = "CHOPPY_DOWN"
    DATA_UNAVAILABLE = "DATA_UNAVAILABLE"


UP_STATES = frozenset({RegimeState.UNILATERAL_UP, RegimeState.CHOPPY_UP})
DOWN_STATES = frozenset({RegimeState.UNILATERAL_DOWN, RegimeState.CHOPPY_DOWN})
TREND_STATES = UP_STATES | DOWN_STATES
RANGE_STATES = frozenset({RegimeState.NARROW_RANGE, RegimeState.WIDE_RANGE})
UNILATERAL_STATES = frozenset({RegimeState.UNILATERAL_UP, RegimeState.UNILATERAL_DOWN})
CHOPPY_STATES = frozenset({RegimeState.CHOPPY_UP, RegimeState.CHOPPY_DOWN})


@dataclass(frozen=True)
class DataQuality:
    score: float
    completeness: float
    continuity: float
    freshness: float
    source_status_score: float
    unrepaired_ratio: float
    confidence_cap: float
    usable_for_transition: bool
    flags: tuple[str, ...] = ()
    latest_anomaly: bool = False
    latest_source_degraded: bool = False
    latest_quality_degraded: bool = False
    is_stale: bool = False


@dataclass(frozen=True)
class FeatureSnapshot:
    as_of_time: datetime
    trend_score: float
    ret_z_10: float
    ret_z_20: float
    ret_z_30: float
    slope_30: float
    slope_return_30: float
    r2_30: float
    er_30: float
    atr_14: float
    natr_14: float
    move_atr_30: float
    adx_14: float
    plus_di_14: float
    minus_di_14: float
    majority_direction: int
    vote_agreement: float
    reversal_count_30: float
    reversal_rate_30: float
    monotonic_score: float
    range_pct_30: float
    rv_30: float
    range_rank: float
    rv_rank: float
    width_score: float
    trend_score_delta: float
    monotonic_score_delta: float
    width_score_delta: float
    adx_delta: float
    v2_ready: bool = False
    legacy_trend_score: float = 0.0
    short_trend_score: float = 0.0
    medium_trend_score: float = 0.0
    long_trend_score: float = 0.0
    trend_evidence_score: float = 0.0
    ret_z_45: float = 0.0
    ret_z_60: float = 0.0
    er_10: float = 0.0
    er_20: float = 0.0
    adaptive_er: float = 0.0
    r2_20: float = 0.0
    move_atr_10: float = 0.0
    move_atr_20: float = 0.0
    effective_move_atr: float = 0.0
    swing_direction_score: float = 0.0
    swing_up_score: float = 50.0
    swing_down_score: float = 50.0
    swing_count: int = 0
    up_pullback_ratio: float = 1.0
    down_rebound_ratio: float = 1.0
    up_path_score: float = 0.0
    down_path_score: float = 0.0
    break_below_swing_low: bool = False
    break_above_swing_high: bool = False
    rv_7: float = 0.0
    volatility_ratio: float = 1.0
    historical_width_score: float = 50.0
    local_width_score: float = 50.0
    expansion_width_score: float = 50.0
    range_mean_window: int = 7
    range_window_high: float = 0.0
    range_window_low: float = 0.0
    range_mean_close: float = 0.0
    range_mean_pct: float = 0.0
    preview_ready: bool = False
    preview_hours: int = 0
    preview_return: float = 0.0
    preview_move_atr: float = 0.0
    preview_range_atr: float = 0.0
    preview_body_atr: float = 0.0
    preview_excursion_balance_atr: float = 0.0
    preview_direction_score: float = 0.0
    preview_break_above: bool = False
    preview_break_below: bool = False
    v3_ready: bool = False
    segment_id: int = 0
    segment_duration: int = 0
    segment_return: float = 0.0
    segment_atr_move: float = 0.0
    segment_slope: float = 0.0
    segment_r2: float = 0.0
    segment_er: float = 0.0
    segment_direction_consistency: float = 0.0
    segment_reversal_rate: float = 0.0
    segment_max_pullback: float = 0.0
    segment_max_rebound: float = 0.0
    segment_range_pct: float = 0.0
    segment_realized_volatility: float = 0.0
    segment_width_score: float = 0.0
    segment_direction_score: float = 0.0
    segment_trend_quality: float = 0.0
    segment_start_boundary_score: float = 0.0
    segment_end_boundary_score: float = 0.0
    segment_is_open: bool = False
    hindsight_label: bool = False
    v4_ready: bool = False
    segment_aligned_share: float = 0.0
    segment_adverse_ratio: float = 0.0
    segment_direction_t: float = 0.0
    segment_path_quality: float = 0.0
    segment_strong_displacement: bool = False
    v5_ready: bool = False
    fusion_source_segments: int = 0
    fusion_hard_anchor: bool = False

    def all_finite(self) -> bool:
        for key, value in asdict(self).items():
            if key == "as_of_time":
                continue
            if not math.isfinite(float(value)):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("as_of_time", None)
        return {key: _json_number(value) for key, value in values.items()}


@dataclass(frozen=True)
class ClassificationDecision:
    raw_state: RegimeState
    trend_candidate: bool
    single_trend: bool
    base_confidence: float
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class StateMemory:
    stable_state: RegimeState | None = None
    pending_state: RegimeState | None = None
    pending_days: int = 0
    last_stable_state: RegimeState | None = None
    stable_days: int = 0
    protected_direction: int = 0
    protected_direction_days: int = 0


@dataclass(frozen=True)
class StateTransition:
    previous_stable_state: RegimeState | None
    stable_state: RegimeState
    pending_state: RegimeState | None
    pending_days: int
    state_changed: bool
    change_reason: str | None
    memory: StateMemory
    transition_rule: str | None = None


@dataclass(frozen=True)
class RegimeResult:
    symbol: str
    market: str
    interval: str
    as_of_time: datetime
    data_source: str
    window: int
    raw_state: RegimeState
    stable_state: RegimeState
    previous_stable_state: RegimeState | None
    pending_state: RegimeState | None
    pending_days: int
    state_changed: bool
    change_reason: str | None
    confidence: float
    raw_confidence: float
    transition_risk: float
    transition_rule: str | None
    features: FeatureSnapshot
    reason_codes: tuple[str, ...]
    quality: DataQuality
    calculation_version: str
    config_digest: str = ""
    data_validation_version: str = "kline_validation_v1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "market": self.market,
            "interval": self.interval,
            "as_of_time": self.as_of_time.isoformat().replace("+00:00", "Z"),
            "data_source": self.data_source,
            "window": self.window,
            "raw_state": self.raw_state.value,
            "stable_state": self.stable_state.value,
            "previous_stable_state": (
                self.previous_stable_state.value if self.previous_stable_state else None
            ),
            "pending_state": self.pending_state.value if self.pending_state else None,
            "pending_days": self.pending_days,
            "state_changed": self.state_changed,
            "change_reason": self.change_reason,
            "confidence": round(self.confidence, 8),
            "raw_confidence": round(self.raw_confidence, 8),
            "transition_risk": round(self.transition_risk, 8),
            "transition_rule": self.transition_rule,
            "features": self.features.to_dict(),
            "reason_codes": list(self.reason_codes),
            "quality": {
                "score": round(self.quality.score, 8),
                "completeness": round(self.quality.completeness, 8),
                "continuity": round(self.quality.continuity, 8),
                "freshness": round(self.quality.freshness, 8),
                "source_status_score": round(self.quality.source_status_score, 8),
                "unrepaired_ratio": round(self.quality.unrepaired_ratio, 8),
                "confidence_cap": round(self.quality.confidence_cap, 8),
                "usable_for_transition": self.quality.usable_for_transition,
                "quality_flags": list(self.quality.flags),
                "latest_anomaly": self.quality.latest_anomaly,
                "latest_source_degraded": self.quality.latest_source_degraded,
                "latest_quality_degraded": self.quality.latest_quality_degraded,
                "is_stale": self.quality.is_stale,
            },
            "calculation_version": self.calculation_version,
            "config_digest": self.config_digest,
            "data_validation_version": self.data_validation_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RegimeResult:
        as_of_time = _parse_utc_datetime(payload["as_of_time"])
        feature_values = dict(payload["features"])
        features = FeatureSnapshot(as_of_time=as_of_time, **feature_values)
        quality_values = dict(payload["quality"])
        quality = DataQuality(
            score=float(quality_values["score"]),
            completeness=float(quality_values["completeness"]),
            continuity=float(quality_values["continuity"]),
            freshness=float(quality_values["freshness"]),
            source_status_score=float(quality_values["source_status_score"]),
            unrepaired_ratio=float(quality_values["unrepaired_ratio"]),
            confidence_cap=float(quality_values["confidence_cap"]),
            usable_for_transition=bool(quality_values["usable_for_transition"]),
            flags=tuple(quality_values.get("quality_flags", [])),
            latest_anomaly=bool(quality_values.get("latest_anomaly", False)),
            latest_source_degraded=bool(quality_values.get("latest_source_degraded", False)),
            latest_quality_degraded=bool(quality_values.get("latest_quality_degraded", False)),
            is_stale=bool(quality_values.get("is_stale", False)),
        )
        return cls(
            symbol=str(payload["symbol"]),
            market=str(payload["market"]),
            interval=str(payload["interval"]),
            as_of_time=as_of_time,
            data_source=str(payload["data_source"]),
            window=int(payload["window"]),
            raw_state=RegimeState(payload["raw_state"]),
            stable_state=RegimeState(payload["stable_state"]),
            previous_stable_state=_optional_state(payload.get("previous_stable_state")),
            pending_state=_optional_state(payload.get("pending_state")),
            pending_days=int(payload["pending_days"]),
            state_changed=bool(payload["state_changed"]),
            change_reason=payload.get("change_reason"),
            confidence=float(payload["confidence"]),
            raw_confidence=float(payload.get("raw_confidence", payload["confidence"])),
            transition_risk=float(payload["transition_risk"]),
            transition_rule=payload.get("transition_rule"),
            features=features,
            reason_codes=tuple(payload.get("reason_codes", [])),
            quality=quality,
            calculation_version=str(payload["calculation_version"]),
            config_digest=str(payload.get("config_digest", "")),
            data_validation_version=str(
                payload.get("data_validation_version", "kline_validation_v1.0")
            ),
        )


@dataclass(frozen=True)
class IncrementalState:
    """Serializable state required to classify exactly one newly closed daily bar."""

    as_of_time: datetime
    memory: StateMemory
    calculation_version: str
    config_digest: str
    bars_digest: str
    latest_result: RegimeResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of_time": self.as_of_time.isoformat().replace("+00:00", "Z"),
            "memory": {
                "stable_state": _optional_state_text(self.memory.stable_state),
                "pending_state": _optional_state_text(self.memory.pending_state),
                "pending_days": self.memory.pending_days,
                "last_stable_state": _optional_state_text(self.memory.last_stable_state),
                "stable_days": self.memory.stable_days,
                "protected_direction": self.memory.protected_direction,
                "protected_direction_days": self.memory.protected_direction_days,
            },
            "calculation_version": self.calculation_version,
            "config_digest": self.config_digest,
            "bars_digest": self.bars_digest,
            "latest_result": self.latest_result.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> IncrementalState:
        memory_values = dict(payload["memory"])
        memory = StateMemory(
            stable_state=_optional_state(memory_values.get("stable_state")),
            pending_state=_optional_state(memory_values.get("pending_state")),
            pending_days=int(memory_values.get("pending_days", 0)),
            last_stable_state=_optional_state(memory_values.get("last_stable_state")),
            stable_days=int(memory_values.get("stable_days", 0)),
            protected_direction=_safe_direction(memory_values.get("protected_direction", 0)),
            protected_direction_days=max(int(memory_values.get("protected_direction_days", 0)), 0),
        )
        return cls(
            as_of_time=_parse_utc_datetime(payload["as_of_time"]),
            memory=memory,
            calculation_version=str(payload["calculation_version"]),
            config_digest=str(payload.get("config_digest", "")),
            bars_digest=str(payload["bars_digest"]),
            latest_result=RegimeResult.from_dict(dict(payload["latest_result"])),
        )


@dataclass(frozen=True)
class IncrementalRun:
    result: RegimeResult
    state: IncrementalState
    processed_new_bar: bool


def _json_number(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if not math.isfinite(number):
        return None
    return round(number, 10)


def _parse_utc_datetime(value: Any) -> datetime:
    text = str(value).replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _optional_state(value: Any) -> RegimeState | None:
    return RegimeState(str(value)) if value is not None else None


def _safe_direction(value: Any) -> int:
    direction = int(value)
    return direction if direction in {-1, 0, 1} else 0


def _optional_state_text(value: RegimeState | None) -> str | None:
    return value.value if value is not None else None
