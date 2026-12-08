from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Any, TypeVar


@dataclass(frozen=True)
class V5ModelSettings:
    algorithm: str = "v5"
    version: str = "v5.0.0"


@dataclass(frozen=True)
class V5DataSettings:
    symbol: str = "BTCUSDT"
    market: str = "spot"
    interval: str = "1d"
    source: str = "binance"
    history_start_date: str = "2017-08-17"
    label_start_date: str = "2021-01-01"


@dataclass(frozen=True)
class V5FusionSettings:
    anchor_score_min: float = 0.80
    minimum_segment_days: int = 10
    style_min_segment_days: int = 14
    trend_style_q_delta_min: float = 0.20
    range_style_w_delta_min: float = 0.25
    island_max_days: int = 10
    island_confidence_max: float = 0.65
    island_atr_move_max: float = 1.50
    fast_segment_min_days: int = 7
    fast_return_min: float = 0.08
    fast_atr_move_min: float = 2.40
    fast_direction_score_min: float = 0.65
    fast_confidence_min: float = 0.65
    macro_state_bonus: float = 0.12
    same_family_bonus: float = 0.10
    feature_distance_penalty: float = 0.20
    open_segment_confidence_cap: float = 0.58


@dataclass(frozen=True)
class V5Config:
    model: V5ModelSettings = V5ModelSettings()
    data: V5DataSettings = V5DataSettings()
    fusion: V5FusionSettings = V5FusionSettings()

    def validate(self) -> None:
        if self.model.algorithm != "v5":
            raise ValueError("V5 model.algorithm must be 'v5'")
        if not self.model.version.startswith("v5."):
            raise ValueError("V5 model.version must start with 'v5.'")
        if date.fromisoformat(self.data.history_start_date) >= date.fromisoformat(
            self.data.label_start_date
        ):
            raise ValueError("history_start_date must be earlier than label_start_date")
        fusion = self.fusion
        if fusion.fast_segment_min_days < 3:
            raise ValueError("fast_segment_min_days must be at least 3")
        if fusion.minimum_segment_days < fusion.fast_segment_min_days:
            raise ValueError("minimum_segment_days must cover the fast segment minimum")
        if fusion.style_min_segment_days < fusion.minimum_segment_days:
            raise ValueError("style_min_segment_days must cover the regular minimum")
        if fusion.island_max_days > fusion.style_min_segment_days:
            raise ValueError("island_max_days must not exceed style_min_segment_days")
        bounded = (
            "anchor_score_min",
            "trend_style_q_delta_min",
            "range_style_w_delta_min",
            "island_confidence_max",
            "fast_return_min",
            "fast_direction_score_min",
            "fast_confidence_min",
            "macro_state_bonus",
            "same_family_bonus",
            "feature_distance_penalty",
            "open_segment_confidence_cap",
        )
        for name in bounded:
            value = getattr(fusion, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if fusion.island_atr_move_max <= 0.0 or fusion.fast_atr_move_min <= 0.0:
            raise ValueError("ATR thresholds must be positive")


T = TypeVar("T")


def load_v5_config(path: str | Path | None = None) -> V5Config:
    config = V5Config()
    if path is not None:
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
        config = V5Config(
            model=_update(config.model, raw.get("model", {})),
            data=_update(config.data, raw.get("data", {})),
            fusion=_update(config.fusion, raw.get("fusion", {})),
        )
    config.validate()
    return config


def v5_config_digest(config: V5Config) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _update(instance: T, values: Any) -> T:
    if not isinstance(values, dict):
        raise ValueError("V5 config sections must be TOML tables")
    allowed = {item.name for item in fields(instance)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown V5 config keys: {sorted(unknown)}")
    return replace(instance, **values)
