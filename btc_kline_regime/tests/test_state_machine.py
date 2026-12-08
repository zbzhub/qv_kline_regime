from dataclasses import replace

from btc_kline_regime.classifier import classify_raw
from btc_kline_regime.config import RegimeConfig
from btc_kline_regime.models import ClassificationDecision, RegimeState, StateMemory
from btc_kline_regime.state_machine import apply_state_machine, calculate_transition_risk

from .helpers import feature_snapshot, good_quality


def test_new_state_requires_two_consecutive_days():
    config = RegimeConfig()
    features = feature_snapshot(
        trend_score=42.0,
        trend_evidence_score=70.0,
        effective_move_atr=2.4,
        up_path_score=54.0,
        adaptive_er=0.32,
    )
    decision = classify_raw(features, good_quality(), config)
    memory = StateMemory(stable_state=RegimeState.WIDE_RANGE)

    first = apply_state_machine(decision, features, good_quality(), memory, config)
    assert first.stable_state == RegimeState.WIDE_RANGE
    assert first.pending_state == RegimeState.CHOPPY_UP
    assert first.pending_days == 1

    second = apply_state_machine(decision, features, good_quality(), first.memory, config)
    assert second.stable_state == RegimeState.CHOPPY_UP
    assert second.state_changed
    assert second.change_reason == "CONFIRMED_STATE_SWITCH"


def test_v24_direction_confirmation_survives_same_direction_subtype_changes():
    base = RegimeConfig()
    config = replace(
        base,
        direction_priority=replace(base.direction_priority, enabled=True),
    )
    features = feature_snapshot(v2_ready=True)
    unilateral = ClassificationDecision(
        raw_state=RegimeState.UNILATERAL_UP,
        trend_candidate=True,
        single_trend=True,
        base_confidence=0.8,
        reason_codes=(),
    )
    choppy = replace(
        unilateral,
        raw_state=RegimeState.CHOPPY_UP,
        single_trend=False,
    )
    memory = StateMemory(stable_state=RegimeState.WIDE_RANGE)

    first = apply_state_machine(unilateral, features, good_quality(), memory, config)
    second = apply_state_machine(choppy, features, good_quality(), first.memory, config)

    assert first.pending_state == RegimeState.CHOPPY_UP
    assert first.pending_days == 1
    assert first.transition_rule == "DIRECTION_CONFIRMATION"
    assert second.stable_state == RegimeState.CHOPPY_UP
    assert second.state_changed
    assert second.transition_rule == "DIRECTION_CONFIRMATION"


def test_v25_strong_aligned_preview_counts_as_second_direction_observation():
    base = RegimeConfig()
    config = replace(
        base,
        direction_priority=replace(base.direction_priority, enabled=True),
        preview=replace(
            base.preview,
            enabled=True,
            fast_confirmation_score=70.0,
            fast_confirmation_move_atr=0.6,
        ),
    )
    features = feature_snapshot(
        v2_ready=True,
        preview_ready=True,
        preview_hours=11,
        preview_direction_score=80.0,
        preview_move_atr=0.8,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.CHOPPY_UP,
        trend_candidate=True,
        single_trend=False,
        base_confidence=0.8,
        reason_codes=(),
    )
    memory = StateMemory(stable_state=RegimeState.WIDE_RANGE)
    transition = apply_state_machine(decision, features, good_quality(), memory, config)
    assert transition.stable_state == RegimeState.CHOPPY_UP
    assert transition.transition_rule == "PREVIEW_DUAL_CONFIRMATION"


def test_v25_opposite_preview_cancels_pending_direction_switch():
    base = RegimeConfig()
    config = replace(
        base,
        direction_priority=replace(base.direction_priority, enabled=True),
        preview=replace(
            base.preview,
            enabled=True,
            transition_veto_score=30.0,
            transition_veto_move_atr=0.6,
        ),
    )
    features = feature_snapshot(
        v2_ready=True,
        preview_ready=True,
        preview_hours=11,
        preview_direction_score=-45.0,
        preview_move_atr=-0.8,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.CHOPPY_UP,
        trend_candidate=True,
        single_trend=False,
        base_confidence=0.8,
        reason_codes=(),
    )
    memory = StateMemory(
        stable_state=RegimeState.WIDE_RANGE,
        pending_state=RegimeState.CHOPPY_UP,
        pending_days=1,
    )
    transition = apply_state_machine(decision, features, good_quality(), memory, config)
    assert transition.stable_state == RegimeState.WIDE_RANGE
    assert transition.pending_state is None
    assert transition.transition_rule == "PREVIEW_TRANSITION_VETO"


def test_v2_unilateral_promotion_requires_two_days_even_when_trend_is_strong():
    config = RegimeConfig()
    features = feature_snapshot(v2_ready=True, trend_score=75.0, adx_14=35.0)
    decision = ClassificationDecision(
        raw_state=RegimeState.UNILATERAL_UP,
        trend_candidate=True,
        single_trend=True,
        base_confidence=0.9,
        reason_codes=(),
    )
    memory = StateMemory(stable_state=RegimeState.CHOPPY_UP)

    first = apply_state_machine(decision, features, good_quality(), memory, config)
    assert first.stable_state == RegimeState.CHOPPY_UP
    assert first.pending_state == RegimeState.UNILATERAL_UP

    second = apply_state_machine(decision, features, good_quality(), first.memory, config)
    assert second.stable_state == RegimeState.UNILATERAL_UP
    assert second.change_reason == "CONFIRMED_STATE_SWITCH"


def test_range_hysteresis_retains_previous_width_state():
    config = RegimeConfig()
    features = feature_snapshot(
        trend_score=5.0,
        move_atr_30=0.5,
        er_30=0.10,
        adx_14=10.0,
        monotonic_score=15.0,
        width_score=52.0,
    )
    decision = classify_raw(features, good_quality(), config)
    memory = StateMemory(stable_state=RegimeState.NARROW_RANGE)
    transition = apply_state_machine(decision, features, good_quality(), memory, config)
    assert decision.raw_state == RegimeState.WIDE_RANGE
    assert transition.stable_state == RegimeState.NARROW_RANGE
    assert transition.pending_state is None


def test_quality_gate_prevents_state_change():
    config = RegimeConfig()
    features = feature_snapshot(trend_score=75.0, adx_14=35.0)
    decision = classify_raw(features, good_quality(), config)
    bad_quality = good_quality(score=0.5, usable_for_transition=False)
    memory = StateMemory(stable_state=RegimeState.WIDE_RANGE)
    transition = apply_state_machine(decision, features, bad_quality, memory, config)
    assert transition.stable_state == RegimeState.WIDE_RANGE
    assert transition.change_reason == "QUALITY_GATE_RETAINED_STATE"


def test_v2_confirmed_pivot_break_can_reverse_immediately():
    config = RegimeConfig()
    features = feature_snapshot(
        v2_ready=True,
        trend_score=-35.0,
        short_trend_score=-72.0,
        medium_trend_score=-12.0,
        long_trend_score=25.0,
        break_below_swing_low=True,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.NARROW_RANGE,
        trend_candidate=False,
        single_trend=False,
        base_confidence=0.7,
        reason_codes=(),
    )
    transition = apply_state_machine(
        decision,
        features,
        good_quality(),
        StateMemory(stable_state=RegimeState.UNILATERAL_UP),
        config,
    )
    assert transition.stable_state == RegimeState.CHOPPY_DOWN
    assert transition.change_reason == "FAST_REVERSAL_IMMEDIATE_SWITCH"


def test_v2_trend_exit_uses_one_day_confirmation():
    config = RegimeConfig()
    features = feature_snapshot(
        v2_ready=True,
        trend_score=5.0,
        short_trend_score=-15.0,
        medium_trend_score=2.0,
        trend_evidence_score=20.0,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.NARROW_RANGE,
        trend_candidate=False,
        single_trend=False,
        base_confidence=0.7,
        reason_codes=(),
    )
    transition = apply_state_machine(
        decision,
        features,
        good_quality(),
        StateMemory(stable_state=RegimeState.CHOPPY_UP),
        config,
    )
    assert transition.stable_state == RegimeState.NARROW_RANGE
    assert transition.state_changed
    assert transition.change_reason == "CONFIRMED_STATE_SWITCH"


def test_v2_short_rebound_does_not_break_a_well_supported_downtrend():
    config = RegimeConfig()
    features = feature_snapshot(
        v2_ready=True,
        trend_score=-23.0,
        short_trend_score=28.0,
        medium_trend_score=-65.0,
        long_trend_score=-70.0,
        trend_evidence_score=68.0,
        down_path_score=79.0,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.WIDE_RANGE,
        trend_candidate=False,
        single_trend=False,
        base_confidence=0.7,
        reason_codes=(),
    )
    transition = apply_state_machine(
        decision,
        features,
        good_quality(),
        StateMemory(stable_state=RegimeState.UNILATERAL_DOWN),
        config,
    )
    assert transition.stable_state == RegimeState.UNILATERAL_DOWN
    assert transition.pending_state is None


def test_v2_degraded_directional_path_downgrades_unilateral_to_choppy():
    config = RegimeConfig()
    features = feature_snapshot(
        v2_ready=True,
        trend_score=-45.0,
        short_trend_score=-16.0,
        medium_trend_score=-55.0,
        long_trend_score=-65.0,
        trend_evidence_score=50.0,
        down_path_score=45.0,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.WIDE_RANGE,
        trend_candidate=False,
        single_trend=False,
        base_confidence=0.7,
        reason_codes=(),
    )
    first = apply_state_machine(
        decision,
        features,
        good_quality(),
        StateMemory(stable_state=RegimeState.UNILATERAL_DOWN),
        config,
    )
    assert first.stable_state == RegimeState.UNILATERAL_DOWN
    assert first.pending_state == RegimeState.CHOPPY_DOWN
    assert first.transition_rule == "UNILATERAL_DOWNGRADE"

    confirmed = apply_state_machine(decision, features, good_quality(), first.memory, config)
    assert confirmed.stable_state == RegimeState.CHOPPY_DOWN
    assert confirmed.change_reason == "CONFIRMED_STATE_SWITCH"
    assert confirmed.transition_rule == "UNILATERAL_DOWNGRADE"


def test_v2_transition_risk_includes_width_boundary_for_range_judgements():
    config = RegimeConfig()
    decision = ClassificationDecision(
        raw_state=RegimeState.WIDE_RANGE,
        trend_candidate=False,
        single_trend=False,
        base_confidence=0.7,
        reason_codes=(),
    )
    near_width = feature_snapshot(
        v2_ready=True,
        trend_evidence_score=10.0,
        effective_move_atr=0.1,
        width_score=50.1,
    )
    far_width = replace(near_width, width_score=90.0)
    near_transition = apply_state_machine(
        decision,
        near_width,
        good_quality(),
        StateMemory(stable_state=RegimeState.NARROW_RANGE),
        config,
    )
    far_transition = apply_state_machine(
        decision,
        far_width,
        good_quality(),
        StateMemory(stable_state=RegimeState.NARROW_RANGE),
        config,
    )

    near_risk = calculate_transition_risk(near_width, decision, near_transition, config)
    far_risk = calculate_transition_risk(far_width, decision, far_transition, config)

    assert near_risk > far_risk


def test_v2_cooldown_blocks_an_immediate_return_to_the_previous_state():
    config = RegimeConfig()
    features = feature_snapshot(
        v2_ready=True,
        trend_score=52.0,
        short_trend_score=72.0,
        medium_trend_score=18.0,
        break_above_swing_high=True,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.CHOPPY_UP,
        trend_candidate=True,
        single_trend=False,
        base_confidence=0.9,
        reason_codes=(),
    )
    memory = StateMemory(
        stable_state=RegimeState.CHOPPY_DOWN,
        last_stable_state=RegimeState.CHOPPY_UP,
        stable_days=1,
    )

    transition = apply_state_machine(decision, features, good_quality(), memory, config)

    assert transition.stable_state == RegimeState.CHOPPY_DOWN
    assert transition.pending_state == RegimeState.CHOPPY_UP
    assert transition.change_reason == "PENDING_CONFIRMATION"


def test_v2_extreme_narrow_range_protection_retains_the_current_state():
    config = RegimeConfig()
    features = feature_snapshot(
        v2_ready=True,
        trend_score=-54.0,
        effective_move_atr=2.8,
        trend_evidence_score=75.0,
        width_score=19.0,
        break_below_swing_low=True,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.UNILATERAL_DOWN,
        trend_candidate=True,
        single_trend=True,
        base_confidence=0.9,
        reason_codes=(),
    )

    transition = apply_state_machine(
        decision,
        features,
        good_quality(),
        StateMemory(stable_state=RegimeState.NARROW_RANGE),
        config,
    )

    assert transition.stable_state == RegimeState.NARROW_RANGE
    assert transition.change_reason == "NARROW_RANGE_PROTECTED"


def test_v2_narrow_range_protection_releases_after_a_structural_breakout():
    config = RegimeConfig()
    features = feature_snapshot(
        v2_ready=True,
        trend_score=-67.0,
        effective_move_atr=3.4,
        trend_evidence_score=89.0,
        width_score=19.0,
        break_below_swing_low=True,
    )
    decision = ClassificationDecision(
        raw_state=RegimeState.UNILATERAL_DOWN,
        trend_candidate=True,
        single_trend=True,
        base_confidence=0.9,
        reason_codes=(),
    )

    transition = apply_state_machine(
        decision,
        features,
        good_quality(),
        StateMemory(stable_state=RegimeState.NARROW_RANGE),
        config,
    )

    assert transition.stable_state == RegimeState.NARROW_RANGE
    assert transition.pending_state == RegimeState.UNILATERAL_DOWN
    assert transition.change_reason == "PENDING_CONFIRMATION"


def test_v2_protected_same_direction_streak_confirms_unilateral_on_release():
    config = RegimeConfig()
    protected_unilateral = feature_snapshot(
        v2_ready=True,
        trend_score=-67.0,
        effective_move_atr=2.8,
        trend_evidence_score=78.0,
        width_score=19.0,
        break_below_swing_low=True,
    )
    protected_choppy = feature_snapshot(
        v2_ready=True,
        trend_score=-46.0,
        effective_move_atr=2.4,
        trend_evidence_score=66.0,
        width_score=21.0,
        break_below_swing_low=True,
    )
    unilateral_down = ClassificationDecision(
        raw_state=RegimeState.UNILATERAL_DOWN,
        trend_candidate=True,
        single_trend=True,
        base_confidence=0.9,
        reason_codes=(),
    )
    choppy_down = ClassificationDecision(
        raw_state=RegimeState.CHOPPY_DOWN,
        trend_candidate=True,
        single_trend=False,
        base_confidence=0.8,
        reason_codes=(),
    )
    memory = StateMemory(stable_state=RegimeState.NARROW_RANGE)

    first = apply_state_machine(
        unilateral_down, protected_unilateral, good_quality(), memory, config
    )
    second = apply_state_machine(
        choppy_down, protected_choppy, good_quality(), first.memory, config
    )
    released = apply_state_machine(
        unilateral_down,
        replace(protected_unilateral, width_score=33.0, effective_move_atr=3.4),
        good_quality(),
        second.memory,
        config,
    )

    assert first.change_reason == "NARROW_RANGE_PROTECTED"
    assert second.change_reason == "NARROW_RANGE_PROTECTED"
    assert second.memory.protected_direction == -1
    assert second.memory.protected_direction_days == 2
    assert released.stable_state == RegimeState.UNILATERAL_DOWN
    assert released.state_changed
    assert released.change_reason == "PROTECTED_DIRECTIONAL_STREAK_CONFIRMED"


def test_v2_protected_streak_does_not_confirm_the_opposite_direction():
    config = RegimeConfig()
    protected_down = feature_snapshot(
        v2_ready=True,
        trend_score=-67.0,
        effective_move_atr=2.8,
        trend_evidence_score=78.0,
        width_score=19.0,
        break_below_swing_low=True,
    )
    unilateral_down = ClassificationDecision(
        raw_state=RegimeState.UNILATERAL_DOWN,
        trend_candidate=True,
        single_trend=True,
        base_confidence=0.9,
        reason_codes=(),
    )
    unilateral_up = ClassificationDecision(
        raw_state=RegimeState.UNILATERAL_UP,
        trend_candidate=True,
        single_trend=True,
        base_confidence=0.9,
        reason_codes=(),
    )
    memory = StateMemory(stable_state=RegimeState.NARROW_RANGE)
    first = apply_state_machine(unilateral_down, protected_down, good_quality(), memory, config)
    second = apply_state_machine(
        unilateral_down, protected_down, good_quality(), first.memory, config
    )

    released_up = apply_state_machine(
        unilateral_up,
        feature_snapshot(
            v2_ready=True,
            trend_score=67.0,
            effective_move_atr=3.4,
            trend_evidence_score=89.0,
            width_score=33.0,
            break_above_swing_high=True,
        ),
        good_quality(),
        second.memory,
        config,
    )

    assert released_up.stable_state == RegimeState.NARROW_RANGE
    assert released_up.pending_state == RegimeState.UNILATERAL_UP
    assert released_up.change_reason == "PENDING_CONFIRMATION"
