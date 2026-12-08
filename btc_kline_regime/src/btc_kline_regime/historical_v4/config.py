from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Any, TypeVar


@dataclass(frozen=True)
class V4ModelSettings:
    algorithm: str = "v4"
    version: str = "v4.0.0"


@dataclass(frozen=True)
class V4DataSettings:
    symbol: str = "BTCUSDT"
    market: str = "spot"
    interval: str = "1d"
    source: str = "binance"
    history_start_date: str = "2017-08-17"
    label_start_date: str = "2021-01-01"


@dataclass(frozen=True)
class V4SegmentationSettings:
    atr_window: int = 14
    volatility_window: int = 21
    signal_window: int = 10
    semantic_window: int = 14
    semantic_side_days: int = 7
    width_reference_windows: tuple[int, ...] = (7, 14, 28, 56, 112)
    min_segment_days: int = 7
    pelt_penalty: float = 7.5
    pivot_atr_multiplier: float = 2.4
    pivot_min_return: float = 0.025
    strong_pivot_atr: float = 3.5
    trend_end_incoming_atr_min: float = 8.0
    trend_end_reversal_atr_min: float = 2.2
    trend_end_persistence_days: int = 10
    pivot_snap_days: int = 5
    boundary_merge_score: float = 0.62
    merge_feature_delta_max: float = 0.12
    semantic_dq_delta_min: float = 0.18
    semantic_w_delta_min: float = 0.20
    semantic_boundary_score_min: float = 0.50
    heterogeneity_min_days: int = 21
    heterogeneity_delta_min: float = 0.18
    heterogeneity_confidence_min: float = 0.55


@dataclass(frozen=True)
class V4ClassificationSettings:
    direction_score_min: float = 0.50
    direction_atr_min: float = 1.50
    direction_t_min: float = 0.80
    direction_er_aux_min: float = 0.20
    unilateral_quality_min: float = 0.65
    unilateral_er_min: float = 0.38
    unilateral_adverse_max: float = 0.65
    wide_width_score: float = 0.60
    strong_move_return_min: float = 0.08
    strong_move_atr_min: float = 2.40
    strong_move_daily_log_return_min: float = 0.006
    strong_move_direction_score_min: float = 0.60
    confidence_scale_fraction: float = 0.25
    open_segment_confidence_cap: float = 0.58


@dataclass(frozen=True)
class V4Config:
    model: V4ModelSettings = V4ModelSettings()
    data: V4DataSettings = V4DataSettings()
    segmentation: V4SegmentationSettings = V4SegmentationSettings()
    classification: V4ClassificationSettings = V4ClassificationSettings()

    def validate(self) -> None:
        if self.model.algorithm != "v4":
            raise ValueError("V4 model.algorithm must be 'v4'")
        if not self.model.version.startswith("v4."):
            raise ValueError("V4 model.version must start with 'v4.'")
        history_start = date.fromisoformat(self.data.history_start_date)
        label_start = date.fromisoformat(self.data.label_start_date)
        if history_start >= label_start:
            raise ValueError("history_start_date must be earlier than label_start_date")

        segmentation = self.segmentation
        if segmentation.atr_window < 2 or segmentation.volatility_window < 3:
            raise ValueError("ATR and volatility windows are too short")
        if segmentation.signal_window < 3 or segmentation.semantic_window < 3:
            raise ValueError("signal windows must be at least 3")
        if segmentation.min_segment_days < 3:
            raise ValueError("min_segment_days must be at least 3")
        if segmentation.semantic_side_days < segmentation.min_segment_days:
            raise ValueError("semantic_side_days must cover one minimum segment")
        if not segmentation.width_reference_windows:
            raise ValueError("width_reference_windows must not be empty")
        if any(
            window < segmentation.min_segment_days
            for window in segmentation.width_reference_windows
        ):
            raise ValueError("width reference windows must cover one minimum segment")
        normalized_windows = tuple(sorted(set(segmentation.width_reference_windows)))
        if normalized_windows != segmentation.width_reference_windows:
            raise ValueError("width_reference_windows must be unique and sorted")
        if segmentation.pelt_penalty <= 0.0:
            raise ValueError("pelt_penalty must be positive")
        if segmentation.trend_end_incoming_atr_min <= segmentation.strong_pivot_atr:
            raise ValueError("trend-end incoming threshold must exceed strong pivot threshold")
        if not 0.0 < segmentation.trend_end_reversal_atr_min < segmentation.pivot_atr_multiplier:
            raise ValueError("trend-end reversal threshold must be below normal pivot threshold")
        if segmentation.trend_end_persistence_days < segmentation.min_segment_days:
            raise ValueError("trend-end persistence must cover one minimum segment")
        for name in (
            "boundary_merge_score",
            "merge_feature_delta_max",
            "semantic_dq_delta_min",
            "semantic_w_delta_min",
            "semantic_boundary_score_min",
            "heterogeneity_delta_min",
            "heterogeneity_confidence_min",
        ):
            if not 0.0 < getattr(segmentation, name) < 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

        classification = self.classification
        bounded = (
            "direction_score_min",
            "direction_er_aux_min",
            "unilateral_quality_min",
            "unilateral_er_min",
            "unilateral_adverse_max",
            "wide_width_score",
            "strong_move_return_min",
            "strong_move_daily_log_return_min",
            "strong_move_direction_score_min",
            "confidence_scale_fraction",
            "open_segment_confidence_cap",
        )
        for name in bounded:
            if not 0.0 < getattr(classification, name) < 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if classification.direction_atr_min <= 0.0 or classification.direction_t_min < 0.0:
            raise ValueError("direction thresholds must be non-negative")
        if classification.strong_move_atr_min <= 0.0:
            raise ValueError("strong_move_atr_min must be positive")


T = TypeVar("T")


def load_v4_config(path: str | Path | None = None) -> V4Config:
    config = V4Config()
    if path is not None:
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
        config = V4Config(
            model=_update(config.model, raw.get("model", {})),
            data=_update(config.data, raw.get("data", {})),
            segmentation=_update(config.segmentation, raw.get("segmentation", {})),
            classification=_update(config.classification, raw.get("classification", {})),
        )
    config.validate()
    return config


def v4_config_digest(config: V4Config) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def with_v4_overrides(
    config: V4Config,
    *,
    label_start_date: str | None = None,
) -> V4Config:
    if label_start_date is None:
        return config
    updated = replace(config, data=replace(config.data, label_start_date=label_start_date))
    updated.validate()
    return updated


def _update(instance: T, values: Any) -> T:
    if not isinstance(values, dict):
        raise ValueError("V4 config sections must be TOML tables")
    allowed = {item.name for item in fields(instance)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown V4 config keys: {sorted(unknown)}")
    normalized = dict(values)
    for item in fields(instance):
        if isinstance(getattr(instance, item.name), tuple) and item.name in normalized:
            normalized[item.name] = tuple(normalized[item.name])
    return replace(instance, **normalized)
