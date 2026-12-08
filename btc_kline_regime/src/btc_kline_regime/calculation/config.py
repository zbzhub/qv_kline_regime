from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any, TypeVar


@dataclass(frozen=True)
class ModelSettings:
    name: str = "btc_kline_regime"
    version: str = "v2.3.3"
    algorithm: str = "v2"


@dataclass(frozen=True)
class DataSettings:
    source: str = "binance"
    market: str = "spot"
    symbol: str = "BTCUSDT"
    interval: str = "1d"
    timezone: str = "UTC"
    default_start_date: str = "2020-01-01"
    min_bars: int = 90
    recommended_bars: int = 800


@dataclass(frozen=True)
class WindowSettings:
    shape: int = 30
    trend_fast: int = 10
    trend_medium: int = 20
    trend_slow: int = 30
    trend_extended: int = 45
    trend_context: int = 60
    swing: int = 45
    volatility_fast: int = 7
    atr: int = 14
    adx: int = 14
    percentile: int = 730
    percentile_min_history: int = 60


@dataclass(frozen=True)
class TrendSettings:
    weight_fast: float = 0.20
    weight_medium: float = 0.30
    weight_slow: float = 0.50
    score_scale: float = 1.50
    raw_threshold: float = 24.0
    enter_threshold: float = 30.0
    exit_threshold: float = 15.0
    strong_threshold: float = 65.0
    strong_adx_min: float = 25.0
    vote_agreement_min: float = 0.75
    move_atr_min: float = 2.50
    er_min: float = 0.18
    adx_min: float = 18.0


@dataclass(frozen=True)
class AdaptiveTrendSettings:
    short_fast_weight: float = 0.65
    short_medium_weight: float = 0.35
    medium_medium_weight: float = 0.35
    medium_slow_weight: float = 0.65
    long_slow_weight: float = 0.30
    long_extended_weight: float = 0.35
    long_context_weight: float = 0.35
    score_short_weight: float = 0.45
    score_medium_weight: float = 0.35
    score_long_weight: float = 0.20
    conflict_short_weight: float = 0.70
    conflict_medium_weight: float = 0.20
    conflict_long_weight: float = 0.10
    conflict_activation: float = 35.0
    evidence_threshold: float = 52.0
    move_atr_min: float = 1.40
    vote_agreement_min: float = 0.60
    structure_neutral_band: float = 15.0


@dataclass(frozen=True)
class MonotonicSettings:
    er_weight: float = 0.45
    adx_weight: float = 0.30
    r2_weight: float = 0.25
    enter_threshold: float = 65.0
    exit_threshold: float = 55.0
    er_hard_min: float = 0.35


@dataclass(frozen=True)
class SwingSettings:
    pivot_lookback: int = 2
    prominence_atr: float = 0.45
    er_weight: float = 0.30
    adx_weight: float = 0.20
    r2_weight: float = 0.15
    structure_weight: float = 0.20
    pullback_weight: float = 0.15
    unilateral_enter: float = 62.0
    unilateral_exit: float = 52.0
    er_hard_min: float = 0.28
    pullback_max: float = 0.60
    break_buffer_atr: float = 0.15


@dataclass(frozen=True)
class RangeSettings:
    absolute_enabled: bool = False
    absolute_window: int = 7
    absolute_split: float = 0.05
    absolute_narrow_enter: float = 0.045
    absolute_wide_enter: float = 0.055
    raw_split: float = 50.0
    narrow_enter: float = 45.0
    wide_enter: float = 55.0
    history_weight: float = 0.45
    local_weight: float = 0.35
    expansion_weight: float = 0.20
    local_narrow: float = 0.10
    local_wide: float = 0.22
    volatility_ratio_low: float = 0.65
    volatility_ratio_high: float = 1.35


@dataclass(frozen=True)
class ReversalSettings:
    short_score_threshold: float = 45.0
    immediate_score_threshold: float = 65.0
    require_pivot_break_for_immediate: bool = True


@dataclass(frozen=True)
class DirectionPrioritySettings:
    enabled: bool = False
    short_weight: float = 0.20
    medium_weight: float = 0.40
    long_weight: float = 0.40
    swing_weight: float = 0.00
    di_weight: float = 0.00
    up_score_threshold: float = 40.0
    down_score_threshold: float = 20.0
    evidence_threshold: float = 40.0
    move_atr_min: float = 0.40
    vote_agreement_min: float = 0.60
    confirmation_days: int = 2


@dataclass(frozen=True)
class PreviewSettings:
    enabled: bool = False
    classification_support_enabled: bool = False
    required_hours: int = 11
    direction_weight: float = 0.25
    score_scale_atr: float = 0.75
    close_weight: float = 0.50
    body_weight: float = 0.15
    excursion_weight: float = 0.20
    breakout_weight: float = 0.15
    evidence_multiplier: float = 0.80
    move_multiplier: float = 1.00
    fast_confirmation_score: float = 101.0
    fast_confirmation_move_atr: float = 0.40
    transition_veto_score: float = 101.0
    transition_veto_move_atr: float = 0.40


@dataclass(frozen=True)
class StateMachineSettings:
    confirmation_days: int = 2
    trend_exit_confirmation_days: int = 1
    opposite_confirmation_days: int = 1
    unilateral_promotion_confirmation_days: int = 2
    unilateral_downgrade_confirmation_days: int = 2
    reentry_cooldown_days: int = 2
    protected_directional_confirmation_days: int = 2
    narrow_range_protection_width_max: float = 25.0
    narrow_range_breakout_move_atr_min: float = 3.0
    narrow_range_breakout_evidence_min: float = 70.0
    allow_strong_immediate_switch: bool = False
    min_quality_for_transition: float = 0.70


@dataclass(frozen=True)
class QualitySettings:
    repaired_confidence_cap: float = 0.60
    short_history_confidence_cap: float = 0.80
    anomaly_confidence_cap: float = 0.40
    degraded_source_confidence_cap: float = 0.50
    stale_confidence_cap: float = 0.00
    block_on_latest_anomaly: bool = True
    block_on_latest_source_degraded: bool = True
    full_history_bars: int = 365


@dataclass(frozen=True)
class RegimeConfig:
    model: ModelSettings = field(default_factory=ModelSettings)
    data: DataSettings = field(default_factory=DataSettings)
    windows: WindowSettings = field(default_factory=WindowSettings)
    trend: TrendSettings = field(default_factory=TrendSettings)
    adaptive_trend: AdaptiveTrendSettings = field(default_factory=AdaptiveTrendSettings)
    monotonic: MonotonicSettings = field(default_factory=MonotonicSettings)
    swings: SwingSettings = field(default_factory=SwingSettings)
    range: RangeSettings = field(default_factory=RangeSettings)
    reversal: ReversalSettings = field(default_factory=ReversalSettings)
    direction_priority: DirectionPrioritySettings = field(
        default_factory=DirectionPrioritySettings
    )
    preview: PreviewSettings = field(default_factory=PreviewSettings)
    state_machine: StateMachineSettings = field(default_factory=StateMachineSettings)
    quality: QualitySettings = field(default_factory=QualitySettings)

    def validate(self) -> None:
        windows = self.windows
        try:
            date.fromisoformat(self.data.default_start_date)
        except ValueError as exc:
            raise ValueError("data.default_start_date must use YYYY-MM-DD") from exc
        if not 2 <= windows.trend_fast < windows.trend_medium < windows.trend_slow:
            raise ValueError("trend windows must be strictly increasing and >= 2")
        if not windows.trend_slow < windows.trend_extended < windows.trend_context:
            raise ValueError("extended trend windows must be strictly increasing")
        if self.model.algorithm != "v2":
            raise ValueError("model.algorithm must be 'v2'")
        if windows.swing < windows.shape:
            raise ValueError("swing window must be >= shape window")
        if not 2 <= windows.volatility_fast < windows.shape:
            raise ValueError("volatility_fast must be in [2, shape)")
        if self.data.min_bars < windows.shape + windows.percentile_min_history:
            raise ValueError("min_bars must cover shape + percentile_min_history")
        if self.data.min_bars < max(windows.trend_context, windows.swing):
            raise ValueError("min_bars must cover the longest V2 context window")
        if windows.percentile < windows.percentile_min_history:
            raise ValueError("percentile window must be >= percentile_min_history")
        trend_weight = self.trend.weight_fast + self.trend.weight_medium + self.trend.weight_slow
        mono_weight = (
            self.monotonic.er_weight + self.monotonic.adx_weight + self.monotonic.r2_weight
        )
        if not math.isclose(trend_weight, 1.0, abs_tol=1e-9):
            raise ValueError("trend weights must sum to 1")
        if not math.isclose(mono_weight, 1.0, abs_tol=1e-9):
            raise ValueError("monotonic weights must sum to 1")
        adaptive_weight_groups = {
            "short trend": (
                self.adaptive_trend.short_fast_weight + self.adaptive_trend.short_medium_weight
            ),
            "medium trend": (
                self.adaptive_trend.medium_medium_weight + self.adaptive_trend.medium_slow_weight
            ),
            "long trend": (
                self.adaptive_trend.long_slow_weight
                + self.adaptive_trend.long_extended_weight
                + self.adaptive_trend.long_context_weight
            ),
            "adaptive score": (
                self.adaptive_trend.score_short_weight
                + self.adaptive_trend.score_medium_weight
                + self.adaptive_trend.score_long_weight
            ),
            "conflict score": (
                self.adaptive_trend.conflict_short_weight
                + self.adaptive_trend.conflict_medium_weight
                + self.adaptive_trend.conflict_long_weight
            ),
            "swing path": (
                self.swings.er_weight
                + self.swings.adx_weight
                + self.swings.r2_weight
                + self.swings.structure_weight
                + self.swings.pullback_weight
            ),
            "range width": (
                self.range.history_weight + self.range.local_weight + self.range.expansion_weight
            ),
        }
        for name, total in adaptive_weight_groups.items():
            if not math.isclose(total, 1.0, abs_tol=1e-9):
                raise ValueError(f"{name} weights must sum to 1")
        direction_weight = (
            self.direction_priority.short_weight
            + self.direction_priority.medium_weight
            + self.direction_priority.long_weight
            + self.direction_priority.swing_weight
            + self.direction_priority.di_weight
        )
        if not math.isclose(direction_weight, 1.0, abs_tol=1e-9):
            raise ValueError("direction_priority weights must sum to 1")
        preview_component_weight = (
            self.preview.close_weight
            + self.preview.body_weight
            + self.preview.excursion_weight
            + self.preview.breakout_weight
        )
        if not math.isclose(preview_component_weight, 1.0, abs_tol=1e-9):
            raise ValueError("preview component weights must sum to 1")
        if not 1 <= self.preview.required_hours <= 23:
            raise ValueError("preview.required_hours must be in [1, 23]")
        if not 0.0 <= self.preview.direction_weight <= 1.0:
            raise ValueError("preview.direction_weight must be in [0, 1]")
        if self.preview.score_scale_atr <= 0.0:
            raise ValueError("preview.score_scale_atr must be positive")
        if self.preview.evidence_multiplier < 0.0 or self.preview.move_multiplier < 0.0:
            raise ValueError("preview support multipliers must be non-negative")
        if not 0.0 <= self.preview.fast_confirmation_score <= 101.0:
            raise ValueError("preview.fast_confirmation_score must be in [0, 101]")
        if self.preview.fast_confirmation_move_atr < 0.0:
            raise ValueError("preview.fast_confirmation_move_atr must be non-negative")
        if not 0.0 <= self.preview.transition_veto_score <= 101.0:
            raise ValueError("preview.transition_veto_score must be in [0, 101]")
        if self.preview.transition_veto_move_atr < 0.0:
            raise ValueError("preview.transition_veto_move_atr must be non-negative")
        for name, value in {
            "up_score_threshold": self.direction_priority.up_score_threshold,
            "down_score_threshold": self.direction_priority.down_score_threshold,
            "evidence_threshold": self.direction_priority.evidence_threshold,
        }.items():
            if not 0.0 <= value <= 100.0:
                raise ValueError(f"direction_priority.{name} must be in [0, 100]")
        if self.direction_priority.move_atr_min < 0.0:
            raise ValueError("direction_priority.move_atr_min must be non-negative")
        if not 0.0 <= self.direction_priority.vote_agreement_min <= 1.0:
            raise ValueError("direction_priority.vote_agreement_min must be in [0, 1]")
        if self.direction_priority.confirmation_days not in {1, 2, 3}:
            raise ValueError("direction_priority.confirmation_days must be 1, 2 or 3")
        if not self.trend.exit_threshold < self.trend.enter_threshold < self.trend.strong_threshold:
            raise ValueError("trend thresholds must satisfy exit < enter < strong")
        if self.trend.raw_threshold < 0.0 or self.trend.strong_adx_min < 0.0:
            raise ValueError("trend thresholds must be non-negative")
        if not 0.0 <= self.trend.vote_agreement_min <= 1.0:
            raise ValueError("trend.vote_agreement_min must be in [0, 1]")
        if self.trend.move_atr_min < 0.0 or not 0.0 <= self.trend.er_min <= 1.0:
            raise ValueError("trend move and efficiency thresholds are invalid")
        if self.trend.adx_min < 0.0 or self.trend.score_scale <= 0.0:
            raise ValueError("trend ADX threshold and score_scale must be positive")
        if not 0.0 <= self.adaptive_trend.evidence_threshold <= 100.0:
            raise ValueError("adaptive_trend.evidence_threshold must be in [0, 100]")
        if self.adaptive_trend.move_atr_min < 0.0:
            raise ValueError("adaptive_trend.move_atr_min must be non-negative")
        if not 0.0 <= self.adaptive_trend.vote_agreement_min <= 1.0:
            raise ValueError("adaptive_trend.vote_agreement_min must be in [0, 1]")
        if not 0.0 <= self.adaptive_trend.structure_neutral_band <= 100.0:
            raise ValueError("adaptive_trend.structure_neutral_band must be in [0, 100]")
        if not self.range.narrow_enter < self.range.raw_split < self.range.wide_enter:
            raise ValueError("range thresholds must satisfy narrow < split < wide")
        if not 2 <= self.range.absolute_window <= self.data.min_bars:
            raise ValueError("range.absolute_window must be in [2, min_bars]")
        if not (
            0 < self.range.absolute_narrow_enter
            < self.range.absolute_split < self.range.absolute_wide_enter
        ):
            raise ValueError("absolute range thresholds must satisfy 0 < narrow < split < wide")
        if not self.range.local_narrow < self.range.local_wide:
            raise ValueError("local width thresholds must satisfy narrow < wide")
        if not self.range.volatility_ratio_low < self.range.volatility_ratio_high:
            raise ValueError("volatility ratio thresholds must satisfy low < high")
        if self.swings.pivot_lookback < 1:
            raise ValueError("pivot_lookback must be >= 1")
        if not self.swings.unilateral_exit < self.swings.unilateral_enter:
            raise ValueError("unilateral thresholds must satisfy exit < enter")
        if not 0.0 <= self.swings.unilateral_exit <= 100.0:
            raise ValueError("swings.unilateral_exit must be in [0, 100]")
        if not 0.0 <= self.swings.er_hard_min <= 1.0:
            raise ValueError("swings.er_hard_min must be in [0, 1]")
        if not 0.0 <= self.swings.pullback_max <= 1.0:
            raise ValueError("swings.pullback_max must be in [0, 1]")
        if self.swings.prominence_atr < 0.0 or self.swings.break_buffer_atr < 0.0:
            raise ValueError("swing ATR thresholds must be non-negative")
        if not 0.0 <= self.state_machine.min_quality_for_transition <= 1.0:
            raise ValueError("min_quality_for_transition must be in [0, 1]")
        if self.state_machine.confirmation_days < 1:
            raise ValueError("confirmation_days must be >= 1")
        if self.state_machine.trend_exit_confirmation_days < 1:
            raise ValueError("trend_exit_confirmation_days must be >= 1")
        if self.state_machine.opposite_confirmation_days < 1:
            raise ValueError("opposite_confirmation_days must be >= 1")
        if self.state_machine.unilateral_promotion_confirmation_days < 1:
            raise ValueError("unilateral_promotion_confirmation_days must be >= 1")
        if self.state_machine.unilateral_downgrade_confirmation_days < 1:
            raise ValueError("unilateral_downgrade_confirmation_days must be >= 1")
        if self.state_machine.reentry_cooldown_days < 0:
            raise ValueError("reentry_cooldown_days must be >= 0")
        if self.state_machine.protected_directional_confirmation_days < 1:
            raise ValueError("protected_directional_confirmation_days must be >= 1")
        if not 0.0 <= self.state_machine.narrow_range_protection_width_max <= 100.0:
            raise ValueError("narrow_range_protection_width_max must be in [0, 100]")
        if self.state_machine.narrow_range_breakout_move_atr_min < 0.0:
            raise ValueError("narrow_range_breakout_move_atr_min must be >= 0")
        if not 0.0 <= self.state_machine.narrow_range_breakout_evidence_min <= 100.0:
            raise ValueError("narrow_range_breakout_evidence_min must be in [0, 100]")
        for name, value in {
            "quality.repaired_confidence_cap": self.quality.repaired_confidence_cap,
            "quality.short_history_confidence_cap": self.quality.short_history_confidence_cap,
            "quality.anomaly_confidence_cap": self.quality.anomaly_confidence_cap,
            "quality.degraded_source_confidence_cap": self.quality.degraded_source_confidence_cap,
            "quality.stale_confidence_cap": self.quality.stale_confidence_cap,
        }.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.quality.full_history_bars < self.data.min_bars:
            raise ValueError("quality.full_history_bars must be >= data.min_bars")


T = TypeVar("T")


def _build_dataclass(cls: type[T], values: dict[str, Any] | None) -> T:
    values = values or {}
    allowed = {item.name for item in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path | None = None) -> RegimeConfig:
    if path is None:
        config = RegimeConfig()
    else:
        config_path = Path(path)
        with config_path.open("rb") as file_obj:
            raw = tomllib.load(file_obj)
        known_sections = {
            "model",
            "data",
            "windows",
            "trend",
            "adaptive_trend",
            "monotonic",
            "swings",
            "range",
            "reversal",
            "direction_priority",
            "preview",
            "state_machine",
            "quality",
        }
        unknown_sections = set(raw) - known_sections
        if unknown_sections:
            raise ValueError(f"unknown config sections: {sorted(unknown_sections)}")
        config = RegimeConfig(
            model=_build_dataclass(ModelSettings, raw.get("model")),
            data=_build_dataclass(DataSettings, raw.get("data")),
            windows=_build_dataclass(WindowSettings, raw.get("windows")),
            trend=_build_dataclass(TrendSettings, raw.get("trend")),
            adaptive_trend=_build_dataclass(AdaptiveTrendSettings, raw.get("adaptive_trend")),
            monotonic=_build_dataclass(MonotonicSettings, raw.get("monotonic")),
            swings=_build_dataclass(SwingSettings, raw.get("swings")),
            range=_build_dataclass(RangeSettings, raw.get("range")),
            reversal=_build_dataclass(ReversalSettings, raw.get("reversal")),
            direction_priority=_build_dataclass(
                DirectionPrioritySettings, raw.get("direction_priority")
            ),
            preview=_build_dataclass(PreviewSettings, raw.get("preview")),
            state_machine=_build_dataclass(StateMachineSettings, raw.get("state_machine")),
            quality=_build_dataclass(QualitySettings, raw.get("quality")),
        )
    config.validate()
    return config


def config_digest(config: RegimeConfig) -> str:
    """Return a stable fingerprint of every calculation-affecting configuration field."""
    config.validate()
    payload = json.dumps(asdict(config), ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
