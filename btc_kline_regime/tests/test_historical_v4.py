from dataclasses import replace

import numpy as np
import pandas as pd

from btc_kline_regime.historical_v4 import V4HistoricalRegimeEngine, load_v4_config
from btc_kline_regime.historical_v4.engine import _classify_segment
from btc_kline_regime.historical_v4.models import V4SegmentMetrics
from btc_kline_regime.models import RegimeState


def _synthetic_history() -> pd.DataFrame:
    rng = np.random.default_rng(20260807)
    lengths = [100, 90, 110, 90, 110]
    paths = [
        np.linspace(0.0, 0.55, lengths[0]) + 0.005 * np.sin(np.arange(lengths[0]) / 4),
        0.025 * np.sin(np.arange(lengths[1]) / 5),
        np.linspace(0.0, -0.62, lengths[2]) + 0.008 * np.sin(np.arange(lengths[2]) / 4),
        0.13 * np.sin(np.arange(lengths[3]) / 7),
        np.linspace(0.0, 0.38, lengths[4]) + 0.035 * np.sin(np.arange(lengths[4]) / 5),
    ]
    joined: list[np.ndarray] = []
    anchor = np.log(10000.0)
    for path in paths:
        segment = anchor + path
        joined.append(segment)
        anchor = float(segment[-1])
    log_close = np.concatenate(joined) + rng.normal(0.0, 0.002, sum(lengths))
    close = np.exp(log_close)
    daily_range = 0.014 + 0.004 * np.abs(np.sin(np.arange(len(close)) / 3))
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2019-01-01", periods=len(close), tz="UTC"),
            "open": close,
            "high": close * (1.0 + daily_range),
            "low": close * (1.0 - daily_range),
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )


def _test_config():
    config = load_v4_config()
    return replace(
        config,
        data=replace(
            config.data,
            history_start_date="2018-01-01",
            label_start_date="2020-01-01",
        ),
    )


def _metrics(**overrides) -> V4SegmentMetrics:
    values = {
        "net_move": 0.20,
        "cumulative_return": 0.22,
        "atr_move": 4.0,
        "slope": 0.01,
        "r2": 0.50,
        "efficiency_ratio": 0.32,
        "aligned_share": 0.65,
        "reversal_rate": 0.55,
        "max_pullback": 0.70,
        "max_rebound": 0.20,
        "adverse_ratio": 0.70,
        "adverse_component": 0.30,
        "range_pct": 0.30,
        "realized_volatility": 0.55,
        "volatility_percentile": 0.70,
        "range_atr": 5.0,
        "duration_adjusted_range": 1.0,
        "range_percentile": 0.70,
        "width_score": 0.70,
        "direction_t": 1.50,
        "direction_score": 0.78,
        "path_quality": 0.55,
        "strong_displacement": True,
    }
    values.update(overrides)
    return V4SegmentMetrics(**values)


def test_v4_strong_displacement_does_not_override_path_quality():
    state, _, reasons = _classify_segment(_metrics(), load_v4_config())

    assert state == RegimeState.CHOPPY_UP
    assert "STRONG_DISPLACEMENT" in reasons
    assert "PATH_QUALITY_OSCILLATING" in reasons


def test_v4_unilateral_state_requires_q_er_and_adverse_ratio():
    state, confidence, reasons = _classify_segment(
        _metrics(
            r2=0.82,
            efficiency_ratio=0.70,
            max_pullback=0.20,
            adverse_ratio=0.20,
            adverse_component=0.80,
            path_quality=0.78,
        ),
        load_v4_config(),
    )

    assert state == RegimeState.UNILATERAL_UP
    assert confidence > 0.50
    assert "PATH_QUALITY_UNILATERAL" in reasons


def test_v4_down_direction_uses_downward_path_semantics():
    state, _, reasons = _classify_segment(
        _metrics(
            net_move=-0.20,
            cumulative_return=-0.18,
            slope=-0.01,
            max_pullback=0.20,
            max_rebound=0.30,
            adverse_ratio=0.30,
            adverse_component=0.70,
            efficiency_ratio=0.62,
            path_quality=0.72,
        ),
        load_v4_config(),
    )

    assert state == RegimeState.UNILATERAL_DOWN
    assert "DIRECTION_DOWN" in reasons


def test_v4_segments_history_and_emits_labels_from_requested_start():
    bars = _synthetic_history()
    config = _test_config()

    run = V4HistoricalRegimeEngine(config).classify_history(bars)

    assert run.calculation_version == "v4.0.0"
    assert run.daily_results[0].as_of_time.date().isoformat() == "2020-01-01"
    assert run.daily_results[-1].as_of_time.date() == bars["timestamp"].iloc[-1].date()
    assert run.segments[-1].is_open
    assert run.segments[-1].confidence <= config.classification.open_segment_confidence_cap
    assert all(segment.duration >= config.segmentation.min_segment_days for segment in run.segments)
    assert all(result.features.v4_ready for result in run.daily_results)
    assert all("V4_OFFLINE_HINDSIGHT" in result.reason_codes for result in run.daily_results)
