from dataclasses import replace

import pytest

from btc_kline_regime.classifier import classify_raw
from btc_kline_regime.config import RegimeConfig
from btc_kline_regime.models import RegimeState

from .helpers import feature_snapshot, good_quality


@pytest.mark.parametrize(
    ("features", "expected"),
    [
        (feature_snapshot(), RegimeState.UNILATERAL_UP),
        (
            feature_snapshot(up_path_score=54.0, adaptive_er=0.32),
            RegimeState.CHOPPY_UP,
        ),
        (
            feature_snapshot(
                trend_score=-65.0,
                short_trend_score=-72.0,
                medium_trend_score=-55.0,
                long_trend_score=-35.0,
                trend_evidence_score=78.0,
                adaptive_er=0.52,
                effective_move_atr=3.2,
                majority_direction=-1,
                down_path_score=76.0,
                down_rebound_ratio=0.25,
                swing_direction_score=-45.0,
            ),
            RegimeState.UNILATERAL_DOWN,
        ),
        (
            feature_snapshot(
                trend_score=-48.0,
                short_trend_score=-58.0,
                medium_trend_score=-42.0,
                long_trend_score=-25.0,
                trend_evidence_score=70.0,
                adaptive_er=0.32,
                effective_move_atr=2.8,
                majority_direction=-1,
                down_path_score=54.0,
                down_rebound_ratio=0.45,
                swing_direction_score=-38.0,
            ),
            RegimeState.CHOPPY_DOWN,
        ),
        (
            feature_snapshot(
                trend_score=10.0,
                majority_direction=1,
                trend_evidence_score=35.0,
                effective_move_atr=0.8,
                width_score=35.0,
            ),
            RegimeState.NARROW_RANGE,
        ),
        (
            feature_snapshot(
                trend_score=-8.0,
                majority_direction=-1,
                short_trend_score=-10.0,
                medium_trend_score=-6.0,
                long_trend_score=-4.0,
                trend_evidence_score=35.0,
                effective_move_atr=0.8,
                width_score=75.0,
            ),
            RegimeState.WIDE_RANGE,
        ),
    ],
)
def test_six_raw_states(features, expected):
    decision = classify_raw(features, good_quality(), RegimeConfig())
    assert decision.raw_state == expected
    assert 0.0 <= decision.base_confidence <= 1.0


def test_v2_trend_score_vote_conflict_is_not_a_trend():
    features = feature_snapshot(
        trend_score=60.0,
        short_trend_score=10.0,
        medium_trend_score=20.0,
        long_trend_score=35.0,
        majority_direction=-1,
        vote_agreement=0.5,
    )
    decision = classify_raw(features, good_quality(), RegimeConfig())
    assert decision.raw_state in {RegimeState.NARROW_RANGE, RegimeState.WIDE_RANGE}
    assert "ADAPTIVE_TREND_DIRECTION_CONFLICT" in decision.reason_codes


@pytest.mark.parametrize(
    ("features", "expected"),
    [
        (
            feature_snapshot(
                v2_ready=True,
                trend_score=58.0,
                short_trend_score=72.0,
                medium_trend_score=55.0,
                long_trend_score=35.0,
                trend_evidence_score=78.0,
                effective_move_atr=3.2,
                adaptive_er=0.52,
                up_path_score=76.0,
                up_pullback_ratio=0.25,
                swing_direction_score=45.0,
            ),
            RegimeState.UNILATERAL_UP,
        ),
        (
            feature_snapshot(
                v2_ready=True,
                trend_score=-52.0,
                short_trend_score=-68.0,
                medium_trend_score=-48.0,
                long_trend_score=-30.0,
                trend_evidence_score=70.0,
                effective_move_atr=2.8,
                adaptive_er=0.32,
                majority_direction=-1,
                down_path_score=54.0,
                down_rebound_ratio=0.45,
                swing_direction_score=-38.0,
            ),
            RegimeState.CHOPPY_DOWN,
        ),
        (
            feature_snapshot(
                v2_ready=True,
                trend_score=12.0,
                short_trend_score=18.0,
                medium_trend_score=10.0,
                long_trend_score=5.0,
                trend_evidence_score=35.0,
                effective_move_atr=0.8,
                adaptive_er=0.12,
                width_score=30.0,
            ),
            RegimeState.NARROW_RANGE,
        ),
    ],
)
def test_v2_classifier_uses_continuous_evidence_and_directional_path(features, expected):
    decision = classify_raw(features, good_quality(), RegimeConfig())
    assert decision.raw_state == expected


def test_v2_unilateral_requires_confirmed_directional_structure():
    features = feature_snapshot(
        v2_ready=True,
        trend_score=-76.0,
        short_trend_score=-74.0,
        medium_trend_score=-70.0,
        long_trend_score=-82.0,
        trend_evidence_score=89.0,
        effective_move_atr=2.9,
        majority_direction=-1,
        adaptive_er=0.44,
        down_path_score=71.0,
        down_rebound_ratio=0.34,
        swing_direction_score=-2.0,
        break_below_swing_low=False,
    )

    decision = classify_raw(features, good_quality(), RegimeConfig())

    assert decision.raw_state == RegimeState.CHOPPY_DOWN
    assert "DIRECTIONAL_STRUCTURE_UNCONFIRMED" in decision.reason_codes


def test_v24_direction_priority_can_promote_a_legacy_range_to_up():
    base = RegimeConfig()
    config = replace(
        base,
        direction_priority=replace(base.direction_priority, enabled=True),
    )
    features = feature_snapshot(
        short_trend_score=50.0,
        medium_trend_score=45.0,
        long_trend_score=40.0,
        trend_evidence_score=45.0,
        effective_move_atr=1.2,
        vote_agreement=0.8,
        majority_direction=1,
    )

    decision = classify_raw(features, good_quality(), config)

    assert decision.raw_state == RegimeState.CHOPPY_UP
    assert "DIRECTION_PRIORITY_UP" in decision.reason_codes
    assert "DIRECTION_OVERRULED_LEGACY_CLASS" in decision.reason_codes


def test_v24_direction_priority_uses_an_independent_down_threshold():
    base = RegimeConfig()
    config = replace(
        base,
        direction_priority=replace(base.direction_priority, enabled=True),
    )
    features = feature_snapshot(
        trend_score=-25.0,
        short_trend_score=-25.0,
        medium_trend_score=-25.0,
        long_trend_score=-25.0,
        trend_evidence_score=45.0,
        effective_move_atr=1.2,
        vote_agreement=0.8,
        majority_direction=-1,
    )

    decision = classify_raw(features, good_quality(), config)

    assert decision.raw_state == RegimeState.CHOPPY_DOWN
    assert "DIRECTION_PRIORITY_DOWN" in decision.reason_codes
