import numpy as np
import pandas as pd
import pytest

from btc_kline_regime.config import RegimeConfig
from btc_kline_regime.indicators import (
    compute_feature_frame,
    confirmed_swing_features,
    historical_percentile,
    wilder_average,
)


def make_monotonic_bars(size=150):
    close = 100.0 * np.exp(np.arange(size) * 0.01)
    open_price = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=size, freq="D", tz="UTC"),
            "open": open_price,
            "high": np.maximum(open_price, close) * 1.002,
            "low": np.minimum(open_price, close) * 0.998,
            "close": close,
            "volume": 1.0,
            "is_closed": True,
        }
    )


def test_wilder_average_uses_mean_seed_and_recursive_update():
    values = np.array([1.0, 2.0, 3.0, 4.0, 8.0])
    result = wilder_average(values, 3)
    assert np.isnan(result[0])
    assert np.isnan(result[1])
    assert result[2] == pytest.approx(2.0)
    assert result[3] == pytest.approx((2.0 * 2 + 4.0) / 3)
    assert result[4] == pytest.approx((result[3] * 2 + 8.0) / 3)


def test_monotonic_path_has_efficiency_ratio_one_and_positive_trend():
    frame = compute_feature_frame(make_monotonic_bars(), RegimeConfig())
    latest = frame.iloc[-1]
    assert latest["er_30"] == pytest.approx(1.0)
    assert latest["trend_score"] > 50
    assert latest["slope_30"] > 0
    assert latest["r2_30"] > 0.99
    assert latest["adx_14"] > 90


def test_historical_percentile_uses_only_prior_values():
    values = pd.Series([1.0, 2.0, 3.0, 100.0])
    result = historical_percentile(values, window=10, min_history=3)
    assert result.iloc[:3].isna().all()
    assert result.iloc[3] == pytest.approx(1.0)


def test_feature_frame_is_point_in_time_consistent():
    bars = make_monotonic_bars(180)
    full = compute_feature_frame(bars, RegimeConfig())
    cutoff = 140
    truncated = compute_feature_frame(bars.iloc[:cutoff], RegimeConfig())
    columns = [
        "trend_score",
        "short_trend_score",
        "medium_trend_score",
        "long_trend_score",
        "trend_evidence_score",
        "er_30",
        "adaptive_er",
        "adx_14",
        "swing_direction_score",
        "up_pullback_ratio",
        "down_rebound_ratio",
        "range_rank",
        "rv_rank",
        "local_width_score",
        "expansion_width_score",
        "width_score",
    ]
    np.testing.assert_allclose(
        full.iloc[cutoff - 1][columns].to_numpy(dtype=float),
        truncated.iloc[-1][columns].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
    )


def test_swing_pivot_is_visible_only_after_right_side_confirmation():
    index = pd.RangeIndex(7)
    high = pd.Series([10.0, 11.0, 15.0, 12.0, 11.0, 10.0, 9.0], index=index)
    low = pd.Series([9.0, 10.0, 13.0, 11.0, 10.0, 9.0, 8.0], index=index)
    close = pd.Series([9.5, 10.5, 14.0, 11.5, 10.5, 9.5, 8.5], index=index)
    atr = pd.Series(1.0, index=index)
    features = confirmed_swing_features(
        high=high,
        low=low,
        close=close,
        atr=atr,
        window=6,
        pivot_lookback=2,
        prominence_atr=0.45,
        break_buffer_atr=0.15,
    )
    assert features.loc[3, "swing_count"] == 0
    assert features.loc[4, "swing_count"] == 1
