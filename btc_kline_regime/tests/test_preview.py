from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from btc_kline_regime.calculation.config import PreviewSettings, RegimeConfig
from btc_kline_regime.calculation.indicators import compute_feature_frame, snapshot_from_row
from btc_kline_regime.calculation.preview import (
    aggregate_preview_hours,
    attach_preview_features,
    build_preview_feature_frame,
)
from btc_kline_regime.calculation.validation import DataValidationError, prepare_daily_bars


def _hourly(day: str, hours: int = 12) -> pd.DataFrame:
    timestamp = pd.date_range(day, periods=hours, freq="h", tz="UTC")
    close = 100.0 + np.arange(hours, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 10.0,
            "is_closed": True,
        }
    )


def _daily(periods: int = 120) -> pd.DataFrame:
    timestamp = pd.date_range("2020-01-01", periods=periods, freq="D", tz="UTC")
    close = 90.0 + np.arange(periods, dtype=float) * 0.1
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "open": close - 0.2,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 100.0,
            "is_closed": True,
        }
    )


def test_preview_uses_only_first_eleven_hours_and_maps_to_previous_day():
    hourly = _hourly("2020-04-30", hours=12)
    hourly.loc[hourly.index[-1], "close"] = 9999.0
    aggregated = aggregate_preview_hours(hourly, required_hours=11)
    row = aggregated.iloc[0]
    assert row["timestamp"] == pd.Timestamp("2020-04-29", tz="UTC")
    assert row["preview_hours"] == 11
    assert row["preview_close"] == 110.0


def test_preview_rejects_missing_hour_inside_observation_window():
    hourly = _hourly("2020-04-30", hours=11).drop(index=5)
    with pytest.raises(DataValidationError, match="no UTC day"):
        aggregate_preview_hours(hourly, required_hours=11)


def test_preview_feature_snapshot_is_attached_to_target_daily_bar():
    config = replace(RegimeConfig(), preview=PreviewSettings(enabled=True))
    daily = prepare_daily_bars(_daily(), config)
    features = compute_feature_frame(daily, config)
    target = daily.iloc[-1]["timestamp"]
    preview_day = pd.Timestamp(target) + pd.Timedelta(days=1)
    hourly = _hourly(preview_day.isoformat(), hours=11)
    preview = build_preview_feature_frame(daily, features, hourly, config)
    row = preview.iloc[0]
    snapshot = attach_preview_features(snapshot_from_row(features.iloc[-1]), row)
    assert snapshot.as_of_time == pd.Timestamp(target).to_pydatetime()
    assert snapshot.preview_ready
    assert snapshot.preview_hours == 11
    assert snapshot.preview_direction_score > 0.0
