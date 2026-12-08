from dataclasses import replace

import numpy as np
import pandas as pd

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.historical_v3 import (
    V3HistoricalRegimeEngine,
    build_coinbase_binance_composite,
    load_v3_config,
)
from btc_kline_regime.historical_v3.engine import (
    _adaptive_zigzag,
    _classify_segment,
    _is_trend_end_pivot,
)
from btc_kline_regime.historical_v3.models import SegmentMetrics
from btc_kline_regime.models import RegimeState
from btc_kline_regime.storage.postgres import build_regime_records


def _synthetic_history() -> pd.DataFrame:
    rng = np.random.default_rng(20260806)
    lengths = [120, 100, 130, 110, 140]
    paths = [
        np.linspace(0.0, 0.65, lengths[0]) + 0.008 * np.sin(np.arange(lengths[0]) / 4),
        0.035 * np.sin(np.arange(lengths[1]) / 5),
        np.linspace(0.0, -0.60, lengths[2]) + 0.010 * np.sin(np.arange(lengths[2]) / 4),
        0.16 * np.sin(np.arange(lengths[3]) / 7),
        np.linspace(0.0, 0.45, lengths[4]) + 0.035 * np.sin(np.arange(lengths[4]) / 5),
    ]
    joined: list[np.ndarray] = []
    anchor = np.log(10000.0)
    for path in paths:
        segment = anchor + path
        joined.append(segment)
        anchor = float(segment[-1])
    log_close = np.concatenate(joined) + rng.normal(0.0, 0.002, sum(lengths))
    close = np.exp(log_close)
    daily_range = 0.015 + 0.004 * np.abs(np.sin(np.arange(len(close)) / 3))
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
    config = load_v3_config()
    return replace(
        config,
        data=replace(
            config.data,
            history_start_date="2018-01-01",
            label_start_date="2020-01-01",
        ),
    )


def test_v3_segments_complete_history_and_only_emits_labels_from_requested_start():
    bars = _synthetic_history()
    config = _test_config()

    run = V3HistoricalRegimeEngine(config).classify_history(bars)

    assert run.daily_results[0].as_of_time.date().isoformat() == "2020-01-01"
    assert run.daily_results[-1].as_of_time.date() == bars["timestamp"].iloc[-1].date()
    assert all(result.features.v3_ready for result in run.daily_results)
    assert all(result.features.hindsight_label for result in run.daily_results)
    assert run.segments[-1].is_open
    assert run.segments[-1].end_boundary_type == "DATA_CUTOFF"
    assert run.segments[-1].confidence <= config.classification.open_segment_confidence_cap
    assert all(segment.duration >= config.segmentation.min_segment_days for segment in run.segments)


def test_v3_synthetic_history_contains_directional_and_range_families():
    run = V3HistoricalRegimeEngine(_test_config()).classify_history(
        _synthetic_history(),
        label_start="2019-01-01",
    )
    states = {segment.state.value for segment in run.segments}

    assert states & {"UNILATERAL_UP", "CHOPPY_UP"}
    assert states & {"UNILATERAL_DOWN", "CHOPPY_DOWN"}
    assert states & {"NARROW_RANGE", "WIDE_RANGE"}


def test_v3_daily_results_map_to_versioned_offline_database_records():
    run = V3HistoricalRegimeEngine(_test_config()).classify_history(_synthetic_history())

    records = build_regime_records(
        run.bars,
        run.daily_results,
        load_config(),
        calculation_mode="offline_historical",
        model_algorithm="v3",
    )

    assert len(records) == len(run.daily_results)
    assert records[0]["model_algorithm"] == "v3"
    assert records[0]["calculation_version"] == "v3.4.0"
    assert records[0]["calculation_mode"] == "offline_historical"
    assert records[0]["transition_rule"] == "OFFLINE_HINDSIGHT_SEGMENT"


def _strong_move_metrics(cumulative_return: float) -> SegmentMetrics:
    return SegmentMetrics(
        cumulative_return=cumulative_return,
        atr_move=4.2,
        slope=0.01 if cumulative_return > 0 else -0.01,
        r2=0.42,
        efficiency_ratio=0.38,
        direction_consistency=0.62,
        reversal_rate=0.62,
        max_pullback=0.58,
        max_rebound=0.58,
        range_pct=0.30,
        realized_volatility=0.55,
        volatility_rank=0.70,
        range_rank=0.70,
        width_score=0.70,
        direction_t=1.5 if cumulative_return > 0 else -1.5,
        direction_score=0.78,
        trend_quality=0.48,
    )


def test_v3_strong_short_move_promotes_choppy_path_to_unilateral():
    config = load_v3_config()

    up_state, _ = _classify_segment(_strong_move_metrics(0.24), 20, config)
    down_state, _ = _classify_segment(_strong_move_metrics(-0.20), 20, config)

    assert up_state == RegimeState.UNILATERAL_UP
    assert down_state == RegimeState.UNILATERAL_DOWN


def test_v3_slow_move_does_not_use_strong_displacement_override():
    state, _ = _classify_segment(_strong_move_metrics(0.24), 80, load_v3_config())

    assert state == RegimeState.CHOPPY_UP


def test_v3_trend_end_channel_accepts_a_persistent_reversal_after_a_large_swing():
    close = np.concatenate(
        [
            np.array([100.0, 110.0, 120.0, 150.0, 130.0, 100.0, 80.0, 70.0]),
            np.linspace(70.5, 78.5, 11),
        ]
    )
    normal_pivots = _adaptive_zigzag(
        np.log(close),
        np.full(len(close), 0.05),
        atr_multiplier=2.4,
        minimum_return=0.025,
    )
    trend_end_pivots = _adaptive_zigzag(
        np.log(close),
        np.full(len(close), 0.05),
        atr_multiplier=2.2,
        minimum_return=0.025,
    )

    trough = next(pivot for pivot in trend_end_pivots if pivot.kind == "TROUGH")

    assert not any(pivot.kind == "TROUGH" for pivot in normal_pivots)
    assert _is_trend_end_pivot(trough, load_v3_config())

    assert trough.index == 7
    assert trough.strength_atr < 3.5
    assert trough.incoming_strength_atr > 10.0
    assert 2.2 <= trough.confirmation_strength_atr < 2.4
    assert trough.reversal_persistence_days >= 10


def test_v3_hierarchical_output_records_direction_first_reason_and_stable_durations():
    config = _test_config()
    run = V3HistoricalRegimeEngine(config).classify_history(
        _synthetic_history(),
        label_start="2019-01-01",
    )

    assert all(
        "HIERARCHICAL_DIRECTION_FIRST" in result.reason_codes for result in run.daily_results
    )
    assert all(segment.duration >= config.segmentation.min_segment_days for segment in run.segments)
    assert all(
        left.state != right.state
        for left, right in zip(run.segments[:-1], run.segments[1:], strict=True)
    )


def test_coinbase_binance_composite_scales_overlap_and_keeps_one_row_per_day():
    coinbase_dates = pd.date_range("2019-12-25", "2020-01-05", freq="D", tz="UTC")
    binance_dates = pd.date_range("2020-01-01", "2020-01-10", freq="D", tz="UTC")

    def source_frame(dates: pd.DatetimeIndex, price: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": dates,
                "open": price,
                "high": price * 1.02,
                "low": price * 0.98,
                "close": price,
                "volume": 100.0,
                "quote_volume": 10_000.0,
                "trade_count": 200.0,
                "is_closed": True,
            }
        )

    combined, metadata = build_coinbase_binance_composite(
        source_frame(coinbase_dates, 100.0),
        source_frame(binance_dates, 101.0),
        switch_date="2020-01-01",
        overlap_days=5,
    )

    assert metadata["coinbase_scale_to_binance"] == 1.01
    assert combined["timestamp"].is_unique
    assert combined["timestamp"].diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert combined.loc[combined["timestamp"].lt("2020-01-01"), "close"].eq(101.0).all()
    assert (
        combined.loc[combined["timestamp"].ge("2020-01-01"), "source_name"]
        .eq("binance_spot_btcusdt")
        .all()
    )
