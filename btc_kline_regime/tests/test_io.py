import numpy as np
import pandas as pd

from btc_kline_regime.io import aggregate_hourly_to_daily, infer_frequency, load_daily_bars


def make_hourly(size=48):
    close = np.arange(size, dtype=float) + 100.0
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=size, freq="h", tz="UTC"),
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1.0,
            "confirm": True,
        }
    )


def test_aggregate_hourly_to_complete_utc_days():
    daily = aggregate_hourly_to_daily(make_hourly())
    assert len(daily) == 2
    assert daily.iloc[0]["open"] == 99.5
    assert daily.iloc[0]["close"] == 123.0
    assert daily.iloc[0]["high"] == 124.0
    assert daily.iloc[0]["low"] == 99.0
    assert daily.iloc[0]["volume"] == 24.0


def test_infer_frequency():
    assert infer_frequency(make_hourly()["timestamp"]) == "1h"
    daily = pd.date_range("2025-01-01", periods=10, freq="D", tz="UTC")
    assert infer_frequency(pd.Series(daily)) == "1d"


def test_load_daily_csv_filters_symbol(tmp_path):
    frame = make_hourly(48)
    first = frame.assign(ticker="BTCUSDT")
    second = frame.assign(ticker="ETHUSDT")
    path = tmp_path / "bars.csv"
    pd.concat([first, second], ignore_index=True).to_csv(path, index=False)
    loaded = load_daily_bars(path, symbol="BTCUSDT", input_frequency="1h")
    assert len(loaded) == 2
