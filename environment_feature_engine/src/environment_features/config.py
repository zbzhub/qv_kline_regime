from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.toml"


@dataclass(frozen=True)
class EngineSettings:
    scope: str = "BTC"
    calculation_version: str = "structured_feature_v1.0"
    baseline_window: int = 365
    long_baseline_window: int = 730
    min_history: int = 90
    daily_cutoff_utc: str = "00:15"
    z_scale: float = 2.0
    z_cap: float = 3.0


@dataclass(frozen=True)
class ScheduleSettings:
    timezone: str = "Asia/Hong_Kong"
    time: str = "08:15"
    misfire_grace_seconds: int = 3600
    lock_stale_hours: int = 6


@dataclass(frozen=True)
class QualitySettings:
    lookback_days: int = 30
    freshness_sla_hours: float = 36.0
    minimum_usable_score: float = 60.0
    required_sources: tuple[str, ...] = ()
    required_metrics: tuple[str, ...] = ()
    daily_metrics: tuple[str, ...] = ()


@dataclass(frozen=True)
class LabelSettings:
    direction_high: float = 50.0
    risk_high: float = 70.0
    quality_low: float = 60.0
    prediction_uncertainty_high: float = 70.0


@dataclass(frozen=True)
class FeatureConfig:
    engine: EngineSettings
    schedule: ScheduleSettings
    quality: QualitySettings
    labels: LabelSettings
    weights: dict[str, dict[str, float]]

    def validate(self) -> None:
        if self.engine.baseline_window < self.engine.min_history:
            raise ValueError("baseline_window must be at least min_history")
        if self.engine.long_baseline_window < self.engine.baseline_window:
            raise ValueError("long_baseline_window must be at least baseline_window")
        if self.engine.z_scale <= 0 or self.engine.z_cap <= 0:
            raise ValueError("z_scale and z_cap must be positive")
        _validate_clock(self.engine.daily_cutoff_utc, "engine.daily_cutoff_utc")
        _validate_clock(self.schedule.time, "schedule.time")
        if self.schedule.misfire_grace_seconds < 1:
            raise ValueError("misfire_grace_seconds must be positive")
        if self.quality.lookback_days < 1:
            raise ValueError("quality.lookback_days must be positive")
        for group, weights in self.weights.items():
            if not weights or sum(abs(value) for value in weights.values()) <= 0:
                raise ValueError(f"weight group {group!r} must contain non-zero weights")

    def weight_group(self, name: str) -> dict[str, float]:
        if name not in self.weights:
            raise KeyError(f"missing weight group: {name}")
        return self.weights[name]


def load_config(path: str | Path | None = None) -> FeatureConfig:
    source = Path(path) if path else DEFAULT_CONFIG_PATH
    with source.open("rb") as handle:
        raw = tomllib.load(handle)

    allowed = {"engine", "schedule", "quality", "labels", "weights"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown top-level config sections: {sorted(unknown)}")

    quality_raw = dict(raw.get("quality", {}))
    for name in ("required_sources", "required_metrics", "daily_metrics"):
        if name in quality_raw:
            quality_raw[name] = tuple(str(value) for value in quality_raw[name])

    config = FeatureConfig(
        engine=_load_dataclass(EngineSettings, raw.get("engine", {}), "engine"),
        schedule=_load_dataclass(ScheduleSettings, raw.get("schedule", {}), "schedule"),
        quality=_load_dataclass(QualitySettings, quality_raw, "quality"),
        labels=_load_dataclass(LabelSettings, raw.get("labels", {}), "labels"),
        weights={
            str(group): {str(key): float(value) for key, value in values.items()}
            for group, values in raw.get("weights", {}).items()
        },
    )
    config.validate()
    return config


def _load_dataclass(cls, values: dict[str, Any], section: str):
    valid = {field.name for field in fields(cls)}
    unknown = set(values) - valid
    if unknown:
        raise ValueError(f"unknown fields in [{section}]: {sorted(unknown)}")
    return cls(**values)


def _validate_clock(value: str, field: str) -> None:
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError(f"{field} must use HH:MM")
    try:
        hour, minute = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"{field} must use HH:MM") from exc
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise ValueError(f"{field} is outside the valid clock range")
