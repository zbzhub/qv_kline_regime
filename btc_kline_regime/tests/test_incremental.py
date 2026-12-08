from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.calculation.engine import (
    IncrementalUpdateError,
    KlineRegimeEngine,
    _bars_digest,
)
from btc_kline_regime.calculation.io import load_daily_bars
from btc_kline_regime.calculation.models import IncrementalState
from btc_kline_regime.calculation.validation import prepare_daily_bars
from btc_kline_regime.demo import generate_demo_bars


def test_range_defaults_to_2020_and_supports_explicit_end():
    bars = generate_demo_bars(900, seed=21)
    bars["timestamp"] = pd.date_range("2019-01-01", periods=len(bars), freq="D", tz="UTC")
    engine = KlineRegimeEngine()

    default_range = engine.classify_range(bars)
    bounded_range = engine.classify_range(bars, start="2020-02-01", end="2020-02-10")

    assert default_range
    assert default_range[0].as_of_time >= pd.Timestamp("2020-01-01", tz="UTC")
    assert [item.as_of_time.date().isoformat() for item in bounded_range] == [
        "2020-02-01",
        "2020-02-02",
        "2020-02-03",
        "2020-02-04",
        "2020-02-05",
        "2020-02-06",
        "2020-02-07",
        "2020-02-08",
        "2020-02-09",
        "2020-02-10",
    ]


def test_incremental_latest_bar_matches_full_replay_and_round_trips_state():
    bars = generate_demo_bars(320, seed=25)
    engine = KlineRegimeEngine()
    initial = bars.iloc[:-1].copy()

    _, state = engine.bootstrap_incremental(initial)
    restored_state = IncrementalState.from_dict(state.to_dict())
    update = engine.classify_incremental(bars, restored_state)
    expected = engine.classify_latest(bars)

    assert update.processed_new_bar is True
    assert update.result.to_dict() == expected.to_dict()
    assert update.state.latest_result.to_dict() == expected.to_dict()


def test_v24_direction_candidate_incremental_matches_full_replay():
    config = load_config(Path("configs/v2.4.direction.toml"))
    bars = generate_demo_bars(320, seed=45)
    engine = KlineRegimeEngine(config)

    _, state = engine.bootstrap_incremental(bars.iloc[:-1].copy())
    update = engine.classify_incremental(bars, IncrementalState.from_dict(state.to_dict()))
    expected = engine.classify_latest(bars)

    assert update.processed_new_bar is True
    assert update.result.to_dict() == expected.to_dict()


def test_incremental_returns_cached_result_when_no_new_closed_bar_exists():
    bars = generate_demo_bars(300, seed=26)
    engine = KlineRegimeEngine()
    _, state = engine.bootstrap_incremental(bars)

    update = engine.classify_incremental(bars, state)

    assert update.processed_new_bar is False
    assert update.result.to_dict() == state.latest_result.to_dict()


def test_incremental_rejects_revised_history_or_multiple_missing_days():
    bars = generate_demo_bars(320, seed=27)
    engine = KlineRegimeEngine()
    initial = bars.iloc[:-1].copy()
    _, state = engine.bootstrap_incremental(initial)

    revised = initial.copy()
    revised.loc[revised.index[-2], "high"] *= 1.01
    with pytest.raises(IncrementalUpdateError, match="historical bars changed"):
        engine.classify_incremental(revised, state)

    skipped = pd.concat([initial, bars.iloc[[-1]]], ignore_index=True)
    skipped.loc[skipped.index[-1], "timestamp"] += pd.Timedelta(days=1)
    with pytest.raises(IncrementalUpdateError, match="incremental input failed validation"):
        engine.classify_incremental(skipped, state)


def test_incremental_rejects_config_parameter_drift_without_a_version_change():
    bars = generate_demo_bars(320, seed=33)
    initial = bars.iloc[:-1].copy()
    base_engine = KlineRegimeEngine()
    _, state = base_engine.bootstrap_incremental(initial)
    changed_config = replace(
        base_engine.config,
        adaptive_trend=replace(
            base_engine.config.adaptive_trend,
            evidence_threshold=base_engine.config.adaptive_trend.evidence_threshold + 1.0,
        ),
    )

    with pytest.raises(IncrementalUpdateError, match="config_digest"):
        KlineRegimeEngine(changed_config).classify_incremental(bars, state)


def test_bars_digest_survives_the_persisted_csv_round_trip(tmp_path):
    engine = KlineRegimeEngine()
    source = generate_demo_bars(180, seed=37)
    source["anomaly_flags"] = 0
    source["source_status"] = 0
    source["quality_level"] = 0
    source["timestamp"] = source["timestamp"].astype("datetime64[ms, UTC]")
    original = prepare_daily_bars(source, engine.config)
    path = tmp_path / "daily.csv"
    original.to_csv(path, index=False)
    restored = prepare_daily_bars(load_daily_bars(path, input_frequency="1d"), engine.config)

    assert _bars_digest(original) == _bars_digest(restored)
