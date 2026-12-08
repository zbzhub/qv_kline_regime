from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ...calculation.classifier import classify_raw
from ...calculation.config import RegimeConfig, load_config
from ...calculation.engine import KlineRegimeEngine
from ...calculation.indicators import compute_feature_frame, snapshot_from_row
from ...calculation.models import FeatureSnapshot, RegimeResult, StateMemory
from ...calculation.state_machine import apply_state_machine
from ...calculation.validation import (
    DataValidationError,
    canonicalize_columns,
    evaluate_data_quality,
    prepare_daily_bars,
)


def aggregate_preview_hours(
    hourly_bars: pd.DataFrame,
    *,
    required_hours: int = 11,
) -> pd.DataFrame:
    """Aggregate each UTC day's first N closed hourly bars into one partial candle."""
    if not 1 <= required_hours <= 23:
        raise ValueError("required_hours must be in [1, 23]")
    hourly = canonicalize_columns(hourly_bars).copy()
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(hourly.columns)
    if missing:
        raise DataValidationError(f"hourly preview input is missing columns: {sorted(missing)}")
    if "volume" not in hourly.columns:
        hourly["volume"] = np.nan
    if "is_closed" not in hourly.columns:
        hourly["is_closed"] = True

    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], utc=True, errors="coerce")
    hourly = hourly.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    if hourly["timestamp"].duplicated().any():
        raise DataValidationError("hourly preview input contains duplicate timestamps")
    aligned = (
        (hourly["timestamp"].dt.minute == 0)
        & (hourly["timestamp"].dt.second == 0)
        & (hourly["timestamp"].dt.microsecond == 0)
    )
    if not bool(aligned.all()):
        raise DataValidationError("hourly preview timestamps must be aligned to UTC hours")
    for column in ("open", "high", "low", "close", "volume"):
        hourly[column] = pd.to_numeric(hourly[column], errors="coerce")
    required_values = hourly[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(required_values).all():
        raise DataValidationError("hourly preview OHLC contains non-finite values")
    if (required_values <= 0.0).any():
        raise DataValidationError("hourly preview OHLC must be positive")

    hourly["preview_day"] = hourly["timestamp"].dt.floor("D")
    hourly["hour"] = hourly["timestamp"].dt.hour
    preview = hourly.loc[hourly["hour"] < required_hours].copy()
    grouped = preview.groupby("preview_day", sort=True)
    complete_days = []
    expected_hours = tuple(range(required_hours))
    for day, group in grouped:
        hours = tuple(int(value) for value in group["hour"].to_list())
        if hours == expected_hours and bool(group["is_closed"].astype(bool).all()):
            complete_days.append(day)
    if not complete_days:
        raise DataValidationError(f"no UTC day has {required_hours} complete preview hours")
    preview = preview.loc[preview["preview_day"].isin(complete_days)].copy()
    aggregated = preview.groupby("preview_day", sort=True).agg(
        preview_open=("open", "first"),
        preview_high=("high", "max"),
        preview_low=("low", "min"),
        preview_close=("close", "last"),
        preview_volume=("volume", lambda values: values.sum(min_count=1)),
        preview_hours=("hour", "size"),
    )
    aggregated = aggregated.reset_index()
    aggregated["timestamp"] = aggregated["preview_day"] - pd.Timedelta(days=1)
    return aggregated.reset_index(drop=True)


def build_preview_feature_frame(
    daily_bars: pd.DataFrame,
    feature_frame: pd.DataFrame,
    hourly_bars: pd.DataFrame,
    config: RegimeConfig,
) -> pd.DataFrame:
    """Build T-day preview features using only T+1's first configured UTC hours."""
    preview = aggregate_preview_hours(
        hourly_bars,
        required_hours=config.preview.required_hours,
    )
    daily = daily_bars.loc[:, ["timestamp", "high", "low", "close"]].copy()
    daily["timestamp"] = pd.to_datetime(daily["timestamp"], utc=True)
    atr = feature_frame.loc[:, ["timestamp", "atr_14"]].copy()
    atr["timestamp"] = pd.to_datetime(atr["timestamp"], utc=True)
    joined = preview.merge(daily, on="timestamp", how="inner", validate="one_to_one")
    joined = joined.merge(atr, on="timestamp", how="inner", validate="one_to_one")
    if joined.empty:
        raise DataValidationError("daily and hourly preview inputs do not share target dates")

    scale = joined["atr_14"].to_numpy(dtype=float)
    valid_scale = np.isfinite(scale) & (scale > 0.0)
    joined = joined.loc[valid_scale].copy()
    if joined.empty:
        raise DataValidationError("preview dates do not have a valid daily ATR")
    atr_values = joined["atr_14"].to_numpy(dtype=float)
    previous_close = joined["close"].to_numpy(dtype=float)
    preview_close = joined["preview_close"].to_numpy(dtype=float)
    preview_open = joined["preview_open"].to_numpy(dtype=float)
    up_excursion = (
        joined["preview_high"].to_numpy(dtype=float) - previous_close
    ) / atr_values
    down_excursion = (
        previous_close - joined["preview_low"].to_numpy(dtype=float)
    ) / atr_values
    move_atr = (preview_close - previous_close) / atr_values
    body_atr = (preview_close - preview_open) / atr_values
    excursion_balance = up_excursion - down_excursion
    break_above = preview_close > joined["high"].to_numpy(dtype=float)
    break_below = preview_close < joined["low"].to_numpy(dtype=float)
    breakout_score = np.where(break_above, 100.0, np.where(break_below, -100.0, 0.0))
    score_scale = config.preview.score_scale_atr
    settings = config.preview
    joined["preview_return"] = preview_close / previous_close - 1.0
    joined["preview_move_atr"] = move_atr
    joined["preview_range_atr"] = (
        joined["preview_high"].to_numpy(dtype=float)
        - joined["preview_low"].to_numpy(dtype=float)
    ) / atr_values
    joined["preview_body_atr"] = body_atr
    joined["preview_excursion_balance_atr"] = excursion_balance
    joined["preview_break_above"] = break_above
    joined["preview_break_below"] = break_below
    joined["preview_direction_score"] = np.clip(
        settings.close_weight * np.tanh(move_atr / score_scale) * 100.0
        + settings.body_weight * np.tanh(body_atr / score_scale) * 100.0
        + settings.excursion_weight
        * np.tanh(excursion_balance / score_scale)
        * 100.0
        + settings.breakout_weight * breakout_score,
        -100.0,
        100.0,
    )
    return joined.reset_index(drop=True)


def attach_preview_features(
    features: FeatureSnapshot,
    preview_row: pd.Series,
) -> FeatureSnapshot:
    return replace(
        features,
        preview_ready=True,
        preview_hours=int(preview_row["preview_hours"]),
        preview_return=float(preview_row["preview_return"]),
        preview_move_atr=float(preview_row["preview_move_atr"]),
        preview_range_atr=float(preview_row["preview_range_atr"]),
        preview_body_atr=float(preview_row["preview_body_atr"]),
        preview_excursion_balance_atr=float(
            preview_row["preview_excursion_balance_atr"]
        ),
        preview_direction_score=float(preview_row["preview_direction_score"]),
        preview_break_above=bool(preview_row["preview_break_above"]),
        preview_break_below=bool(preview_row["preview_break_below"]),
    )


class PreviewKlineRegimeEngine(KlineRegimeEngine):
    """Classify UTC day T at Beijing 22:00 using T+1's first 11 hourly bars."""

    def __init__(self, config: RegimeConfig | None = None):
        super().__init__(config or load_config())
        if not self.config.preview.enabled:
            raise ValueError("PreviewKlineRegimeEngine requires preview.enabled=true")

    def classify_history(
        self,
        daily_bars: pd.DataFrame,
        hourly_bars: pd.DataFrame,
        *,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> list[RegimeResult]:
        prepared = prepare_daily_bars(daily_bars, self.config)
        feature_frame = compute_feature_frame(prepared, self.config)
        preview_frame = build_preview_feature_frame(
            prepared,
            feature_frame,
            hourly_bars,
            self.config,
        )
        preview_by_time = {
            pd.Timestamp(row["timestamp"]): row for _, row in preview_frame.iterrows()
        }
        memory = StateMemory()
        results: list[RegimeResult] = []
        start_index = self.config.data.min_bars - 1
        for index in range(start_index, len(prepared)):
            timestamp = pd.Timestamp(prepared.iloc[index]["timestamp"])
            preview_row = preview_by_time.get(timestamp)
            if preview_row is None:
                continue
            features = attach_preview_features(
                snapshot_from_row(feature_frame.iloc[index]),
                preview_row,
            )
            if not features.all_finite():
                continue
            quality = evaluate_data_quality(prepared.iloc[: index + 1], self.config)
            if memory.stable_state is None and not quality.usable_for_transition:
                continue
            decision = classify_raw(features, quality, self.config)
            transition = apply_state_machine(decision, features, quality, memory, self.config)
            results.append(
                self._build_result(
                    features=features,
                    quality=quality,
                    decision=decision,
                    transition=transition,
                    symbol=symbol,
                    market=market,
                    source=source,
                )
            )
            memory = transition.memory
        if not results:
            raise DataValidationError("no date has both valid daily features and 11-hour preview")
        return results

    def classify_latest(
        self,
        daily_bars: pd.DataFrame,
        hourly_bars: pd.DataFrame,
        *,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> RegimeResult:
        return self.classify_history(
            daily_bars,
            hourly_bars,
            symbol=symbol,
            market=market,
            source=source,
        )[-1]
