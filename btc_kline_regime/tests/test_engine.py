import pandas as pd
import pytest

from btc_kline_regime.demo import generate_demo_bars
from btc_kline_regime.engine import KlineRegimeEngine
from btc_kline_regime.models import RegimeState
from btc_kline_regime.validation import DataValidationError


def test_engine_runs_end_to_end_and_outputs_only_six_market_states():
    bars = generate_demo_bars(900, seed=11)
    engine = KlineRegimeEngine()
    results = engine.classify_history(bars)
    assert len(results) > 700
    allowed = {
        RegimeState.UNILATERAL_UP,
        RegimeState.CHOPPY_UP,
        RegimeState.NARROW_RANGE,
        RegimeState.WIDE_RANGE,
        RegimeState.UNILATERAL_DOWN,
        RegimeState.CHOPPY_DOWN,
    }
    assert {result.stable_state for result in results} <= allowed
    payload = results[-1].to_dict()
    assert payload["features"]["trend_score"] is not None
    assert 0.0 <= payload["confidence"] <= 1.0
    assert 0.0 <= payload["raw_confidence"] <= 1.0
    assert 0.0 <= payload["transition_risk"] <= 100.0
    assert len(payload["config_digest"]) == 64


def test_point_in_time_matches_history_result():
    bars = generate_demo_bars(500, seed=17)
    engine = KlineRegimeEngine()
    history = engine.classify_history(bars)
    expected = history[-50]
    point = engine.classify_point_in_time(bars, expected.as_of_time)
    assert point.raw_state == expected.raw_state
    assert point.stable_state == expected.stable_state
    assert point.features.to_dict() == expected.features.to_dict()


def test_missing_date_in_shape_window_fails():
    bars = generate_demo_bars(120)
    bars = bars.drop(index=110).reset_index(drop=True)
    with pytest.raises(DataValidationError, match="missing dates in the shape window"):
        KlineRegimeEngine().classify_latest(bars)


def test_unclosed_final_bar_is_excluded():
    bars = generate_demo_bars(150)
    bars.loc[bars.index[-1], "is_closed"] = False
    result = KlineRegimeEngine().classify_latest(bars)
    assert pd.Timestamp(result.as_of_time) == bars["timestamp"].iloc[-2]


def test_initial_state_waits_for_a_usable_observation():
    bars = generate_demo_bars(150, seed=41)
    engine = KlineRegimeEngine()
    first_computable = engine.config.data.min_bars - 1
    bars.loc[first_computable, "anomaly_flags"] = 1

    results = engine.classify_history(bars)

    assert results[0].as_of_time == bars["timestamp"].iloc[first_computable + 1]
    assert results[0].transition_rule == "INITIAL_STATE"
