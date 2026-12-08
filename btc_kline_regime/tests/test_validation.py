import pandas as pd
import pytest

from btc_kline_regime.config import RegimeConfig
from btc_kline_regime.demo import generate_demo_bars
from btc_kline_regime.validation import (
    DataValidationError,
    evaluate_data_quality,
    prepare_daily_bars,
)


def test_repaired_bar_caps_confidence_and_sets_flag():
    bars = prepare_daily_bars(generate_demo_bars(120), RegimeConfig())
    bars.loc[bars.index[-1], "repaired"] = True
    quality = evaluate_data_quality(bars, RegimeConfig())
    assert quality.confidence_cap == pytest.approx(0.60)
    assert "REPAIRED_BAR" in quality.flags


def test_latest_anomaly_blocks_transition_and_caps_confidence():
    bars = prepare_daily_bars(generate_demo_bars(120), RegimeConfig())
    bars.loc[bars.index[-1], "anomaly_flags"] = 1

    quality = evaluate_data_quality(bars, RegimeConfig())

    assert quality.latest_anomaly is True
    assert quality.usable_for_transition is False
    assert quality.confidence_cap == pytest.approx(0.40)
    assert "LATEST_BAR_ANOMALOUS" in quality.flags


def test_stale_latest_bar_blocks_transition():
    bars = prepare_daily_bars(generate_demo_bars(120), RegimeConfig())
    expected = bars["timestamp"].iloc[-1] + pd.Timedelta(days=1)

    quality = evaluate_data_quality(bars, RegimeConfig(), expected_latest_time=expected)

    assert quality.is_stale is True
    assert quality.freshness == 0.0
    assert quality.usable_for_transition is False
    assert quality.confidence_cap == 0.0


def test_invalid_ohlc_fails():
    bars = generate_demo_bars(120)
    bars.loc[10, "high"] = bars.loc[10, "close"] - 1.0
    with pytest.raises(DataValidationError, match="high is below"):
        prepare_daily_bars(bars, RegimeConfig())


def test_duplicate_timestamp_fails():
    bars = generate_demo_bars(120)
    bars.loc[20, "timestamp"] = bars.loc[19, "timestamp"]
    with pytest.raises(DataValidationError, match="duplicate daily timestamps"):
        prepare_daily_bars(bars, RegimeConfig())


def test_non_midnight_daily_timestamp_fails():
    bars = generate_demo_bars(120)
    bars["timestamp"] = bars["timestamp"] + pd.Timedelta(hours=1)
    with pytest.raises(DataValidationError, match="aligned to UTC 00:00"):
        prepare_daily_bars(bars, RegimeConfig())
