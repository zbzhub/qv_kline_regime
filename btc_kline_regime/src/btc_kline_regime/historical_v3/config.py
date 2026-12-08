from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Any, TypeVar


@dataclass(frozen=True)
class V3ModelSettings:
    algorithm: str = "v3"
    version: str = "v3.4.0"


@dataclass(frozen=True)
class V3DataSettings:
    symbol: str = "BTCUSDT"
    market: str = "spot"
    interval: str = "1d"
    source: str = "coinbase_binance_composite"
    history_start_date: str = "2015-07-20"
    label_start_date: str = "2016-01-01"


@dataclass(frozen=True)
class V3SegmentationSettings:
    atr_window: int = 14
    volatility_window: int = 21
    signal_window: int = 10
    min_segment_days: int = 10
    pelt_penalty: float = 8.5
    pivot_atr_multiplier: float = 2.4
    pivot_min_return: float = 0.025
    strong_pivot_atr: float = 3.5
    trend_end_incoming_atr_min: float = 8.0
    trend_end_reversal_atr_min: float = 2.2
    trend_end_persistence_days: int = 10
    pivot_snap_days: int = 5
    boundary_merge_score: float = 0.62
    macro_min_segment_days: int = 14
    macro_bridge_days: int = 12
    subtype_min_segment_days: int = 10
    subtype_bridge_days: int = 8
    short_segment_preserve_atr: float = 3.2
    short_segment_preserve_return: float = 0.10
    boundary_refine_days: int = 5


@dataclass(frozen=True)
class V3ClassificationSettings:
    direction_atr_min: float = 1.35
    direction_t_min: float = 0.80
    direction_score_min: float = 0.46
    unilateral_er_min: float = 0.52
    unilateral_r2_min: float = 0.58
    unilateral_pullback_max: float = 0.48
    unilateral_reversal_rate_max: float = 0.48
    strong_move_return_min: float = 0.08
    strong_move_atr_min: float = 2.40
    strong_move_daily_log_return_min: float = 0.006
    strong_move_direction_score_min: float = 0.60
    wide_width_score: float = 0.55
    wide_absolute_range_min: float = 0.16
    wide_range_duration_scale: float = 0.035
    open_segment_confidence_cap: float = 0.58


@dataclass(frozen=True)
class V3Config:
    model: V3ModelSettings = V3ModelSettings()
    data: V3DataSettings = V3DataSettings()
    segmentation: V3SegmentationSettings = V3SegmentationSettings()
    classification: V3ClassificationSettings = V3ClassificationSettings()

    def validate(self) -> None:
        if self.model.algorithm != "v3":
            raise ValueError("V3 model.algorithm must be 'v3'")
        if not self.model.version.startswith("v3."):
            raise ValueError("V3 model.version must start with 'v3.'")
        history_start = date.fromisoformat(self.data.history_start_date)
        label_start = date.fromisoformat(self.data.label_start_date)
        if history_start >= label_start:
            raise ValueError("history_start_date must be earlier than label_start_date")
        segmentation = self.segmentation
        if segmentation.atr_window < 2 or segmentation.volatility_window < 3:
            raise ValueError("ATR and volatility windows are too short")
        if segmentation.signal_window < 3:
            raise ValueError("signal_window must be at least 3")
        if segmentation.min_segment_days < 3:
            raise ValueError("min_segment_days must be at least 3")
        if segmentation.macro_min_segment_days < segmentation.min_segment_days:
            raise ValueError("macro_min_segment_days must cover the candidate minimum")
        if segmentation.subtype_min_segment_days < 3:
            raise ValueError("subtype_min_segment_days must be at least 3")
        if not 0 <= segmentation.macro_bridge_days < segmentation.macro_min_segment_days:
            raise ValueError("macro_bridge_days must be below macro_min_segment_days")
        if not 0 <= segmentation.subtype_bridge_days < segmentation.subtype_min_segment_days:
            raise ValueError("subtype_bridge_days must be below subtype_min_segment_days")
        if segmentation.short_segment_preserve_atr <= 0:
            raise ValueError("short_segment_preserve_atr must be positive")
        if not 0 < segmentation.short_segment_preserve_return < 1:
            raise ValueError("short_segment_preserve_return must be between 0 and 1")
        if segmentation.boundary_refine_days < 0:
            raise ValueError("boundary_refine_days must be non-negative")
        if segmentation.pelt_penalty <= 0.0:
            raise ValueError("pelt_penalty must be positive")
        if segmentation.pivot_atr_multiplier <= 0.0:
            raise ValueError("pivot_atr_multiplier must be positive")
        if segmentation.trend_end_incoming_atr_min <= segmentation.strong_pivot_atr:
            raise ValueError("trend-end incoming threshold must exceed strong pivot threshold")
        if not 0.0 < segmentation.trend_end_reversal_atr_min < segmentation.pivot_atr_multiplier:
            raise ValueError(
                "trend-end reversal threshold must be below the normal pivot threshold"
            )
        if segmentation.trend_end_persistence_days < segmentation.min_segment_days:
            raise ValueError("trend-end persistence must cover at least one minimum segment")
        if not 0.0 < segmentation.pivot_min_return < 1.0:
            raise ValueError("pivot_min_return must be between 0 and 1")
        for name, value in asdict(self.classification).items():
            if name == "direction_t_min":
                if value < 0.0:
                    raise ValueError(f"{name} must be non-negative")
            elif not 0.0 < value < 1.0 and name not in {
                "direction_atr_min",
                "strong_move_atr_min",
            }:
                raise ValueError(f"{name} must be between 0 and 1")


T = TypeVar("T")


def load_v3_config(path: str | Path | None = None) -> V3Config:
    config = V3Config()
    if path is not None:
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
        config = V3Config(
            model=_update(config.model, raw.get("model", {})),
            data=_update(config.data, raw.get("data", {})),
            segmentation=_update(config.segmentation, raw.get("segmentation", {})),
            classification=_update(config.classification, raw.get("classification", {})),
        )
    config.validate()
    return config


def v3_config_digest(config: V3Config) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def with_v3_overrides(
    config: V3Config,
    *,
    label_start_date: str | None = None,
) -> V3Config:
    if label_start_date is None:
        return config
    updated = replace(config, data=replace(config.data, label_start_date=label_start_date))
    updated.validate()
    return updated


def _update(instance: T, values: Any) -> T:
    if not isinstance(values, dict):
        raise ValueError("V3 config sections must be TOML tables")
    allowed = {item.name for item in fields(instance)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown V3 config keys: {sorted(unknown)}")
    return replace(instance, **values)
