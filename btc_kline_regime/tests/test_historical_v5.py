from dataclasses import replace

import numpy as np
import pandas as pd

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.historical_v4 import V4HistoricalRegimeEngine, load_v4_config
from btc_kline_regime.historical_v5 import V5HistoricalRegimeEngine, load_v5_config
from btc_kline_regime.historical_v5.storage import build_v5_segment_records
from btc_kline_regime.storage.postgres import build_regime_records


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
    config = load_v5_config()
    return replace(
        config,
        data=replace(
            config.data,
            history_start_date="2018-01-01",
            label_start_date="2020-01-01",
        ),
    )


def test_v5_fuses_v3_anchors_and_coarsens_v4_micro_segments():
    bars = _synthetic_history()
    run = V5HistoricalRegimeEngine(_test_config()).classify_history(bars)
    v4_run = V4HistoricalRegimeEngine(load_v4_config()).classify_history(
        bars,
        label_start="2020-01-01",
    )

    assert run.calculation_version == "v5.0.0"
    assert len(run.segments) < len(v4_run.segments)
    assert any(segment.source_segment_count > 1 for segment in run.segments)
    assert any(segment.start_is_hard_anchor for segment in run.segments)
    assert all(
        "V3_STRUCTURAL_ANCHOR_V4_DQW_FUSION" in segment.reason_codes for segment in run.segments
    )


def test_v5_accepts_high_score_v3_4_visual_boundaries_as_hard_anchors():
    engine = V5HistoricalRegimeEngine(_test_config())
    segment = engine.v3_engine.classify_history(
        _synthetic_history(),
        label_start="2019-01-01",
    ).segments
    visual = [item for item in segment if item.start_boundary_type.startswith("VISUAL_")]

    assert visual
    assert any(
        engine._is_hard_v3_anchor(item)
        for item in visual
        if item.start_boundary_score >= engine.config.fusion.anchor_score_min
    )


def test_v5_emits_requested_daily_labels_and_exposes_fusion_features():
    bars = _synthetic_history()
    config = _test_config()

    run = V5HistoricalRegimeEngine(config).classify_history(bars)

    assert run.daily_results[0].as_of_time.date().isoformat() == "2020-01-01"
    assert run.daily_results[-1].as_of_time.date() == bars["timestamp"].iloc[-1].date()
    assert run.segments[-1].is_open
    assert run.segments[-1].confidence <= config.fusion.open_segment_confidence_cap
    assert all(result.features.v5_ready for result in run.daily_results)
    assert all(result.features.hindsight_label for result in run.daily_results)
    assert all(
        "V5_OFFLINE_HIERARCHICAL_FUSION" in result.reason_codes for result in run.daily_results
    )


def test_v5_short_segments_are_only_fast_moves_or_hard_anchors():
    config = _test_config()
    run = V5HistoricalRegimeEngine(config).classify_history(
        _synthetic_history(),
        label_start="2019-01-01",
    )

    for segment in run.segments:
        if segment.duration >= config.fusion.minimum_segment_days:
            continue
        metrics = segment.metrics
        is_fast = (
            segment.duration >= config.fusion.fast_segment_min_days
            and abs(metrics.cumulative_return) >= config.fusion.fast_return_min
            and metrics.atr_move >= config.fusion.fast_atr_move_min
            and metrics.direction_score >= config.fusion.fast_direction_score_min
            and segment.confidence >= config.fusion.fast_confidence_min
        )
        assert segment.start_is_hard_anchor or is_fast


def test_v5_results_map_to_versioned_database_records():
    run = V5HistoricalRegimeEngine(_test_config()).classify_history(_synthetic_history())

    daily_records = build_regime_records(
        run.bars,
        run.daily_results,
        load_config(),
        calculation_mode="offline_historical",
        model_algorithm="v5",
    )
    segment_records = build_v5_segment_records(run)

    assert len(daily_records) == len(run.daily_results)
    assert daily_records[0]["model_algorithm"] == "v5"
    assert daily_records[0]["calculation_version"] == "v5.0.0"
    assert daily_records[0]["transition_rule"] == "OFFLINE_HIERARCHICAL_FUSION_V5"
    assert len(segment_records) == len(run.segments)
    assert segment_records[0]["model_algorithm"] == "v5"
    assert segment_records[0]["source_segment_count"] >= 1
