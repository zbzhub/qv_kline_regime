from __future__ import annotations

import numpy as np

from .config import RegimeConfig
from .models import (
    CHOPPY_STATES,
    DOWN_STATES,
    RANGE_STATES,
    TREND_STATES,
    UNILATERAL_STATES,
    UP_STATES,
    ClassificationDecision,
    DataQuality,
    FeatureSnapshot,
    RegimeState,
    StateMemory,
    StateTransition,
)


def apply_state_machine(
    decision: ClassificationDecision,
    features: FeatureSnapshot,
    quality: DataQuality,
    memory: StateMemory,
    config: RegimeConfig,
) -> StateTransition:
    previous = memory.stable_state
    if previous is None:
        initial = decision.raw_state
        new_memory = StateMemory(stable_state=initial, stable_days=1)
        return StateTransition(
            previous_stable_state=None,
            stable_state=initial,
            pending_state=None,
            pending_days=0,
            state_changed=False,
            change_reason="INITIAL_STATE",
            memory=new_memory,
            transition_rule="INITIAL_STATE",
        )

    if not quality.usable_for_transition:
        retained = _retain_memory(memory)
        return StateTransition(
            previous_stable_state=previous,
            stable_state=previous,
            pending_state=None,
            pending_days=0,
            state_changed=False,
            change_reason="QUALITY_GATE_RETAINED_STATE",
            memory=retained,
            transition_rule="QUALITY_GATE",
        )

    if not features.v2_ready:
        raise ValueError("V2 state machine requires a V2-ready feature snapshot")
    if config.direction_priority.enabled:
        reversal_target, reversal_immediate = None, False
        raw_target = decision.raw_state
        direction_changed = _direction(previous) != _direction(raw_target)
        target = (
            (raw_target if config.range.absolute_enabled and raw_target in RANGE_STATES
             else _canonical_direction_target(raw_target))
            if direction_changed
            else _hysteresis_target_v2(previous, raw_target, features, config)
        )
        narrow_range_protected = False
    else:
        reversal_target, reversal_immediate = _v2_reversal_target(
            previous, decision.raw_state, features, config
        )
        raw_target = reversal_target or decision.raw_state
        target = _hysteresis_target_v2(previous, raw_target, features, config)
        protected_target = _narrow_range_protection_target(previous, target, features, config)
        narrow_range_protected = protected_target != target
        target = protected_target
    if target == previous:
        retained = (
            _retain_protected_direction(memory, raw_target)
            if narrow_range_protected
            else _retain_memory(memory)
        )
        return StateTransition(
            previous_stable_state=previous,
            stable_state=previous,
            pending_state=None,
            pending_days=0,
            state_changed=False,
            change_reason="NARROW_RANGE_PROTECTED" if narrow_range_protected else None,
            memory=retained,
            transition_rule=(
                "NARROW_RANGE_PROTECTION" if narrow_range_protected else "HYSTERESIS_RETAINED"
            ),
        )

    if _preview_vetoes_transition(previous, target, features, config):
        retained = _retain_memory(memory)
        return StateTransition(
            previous_stable_state=previous,
            stable_state=previous,
            pending_state=None,
            pending_days=0,
            state_changed=False,
            change_reason="PREVIEW_TRANSITION_VETO",
            memory=retained,
            transition_rule="PREVIEW_TRANSITION_VETO",
        )

    reentry_cooldown = _is_reentry_cooldown(memory, target, config)
    if _protected_directional_streak_confirms(previous, target, memory, config, reentry_cooldown):
        new_memory = _changed_memory(previous, target)
        return StateTransition(
            previous_stable_state=previous,
            stable_state=target,
            pending_state=None,
            pending_days=0,
            state_changed=True,
            change_reason="PROTECTED_DIRECTIONAL_STREAK_CONFIRMED",
            memory=new_memory,
            transition_rule="PROTECTED_DIRECTIONAL_STREAK",
        )
    if reversal_immediate and not reentry_cooldown:
        new_memory = _changed_memory(previous, target)
        return StateTransition(
            previous_stable_state=previous,
            stable_state=target,
            pending_state=None,
            pending_days=0,
            state_changed=True,
            change_reason="FAST_REVERSAL_IMMEDIATE_SWITCH",
            memory=new_memory,
            transition_rule="FAST_REVERSAL",
        )

    required_days = config.state_machine.confirmation_days
    transition_rule = "STANDARD_CONFIRMATION"
    if config.direction_priority.enabled and _direction(previous) != _direction(target):
        required_days = config.direction_priority.confirmation_days
        transition_rule = "DIRECTION_CONFIRMATION"
        if _preview_dual_confirmation(target, features, config):
            required_days = 1
            transition_rule = "PREVIEW_DUAL_CONFIRMATION"
    elif target in UNILATERAL_STATES:
        required_days = config.state_machine.unilateral_promotion_confirmation_days
        transition_rule = "UNILATERAL_PROMOTION"
    elif _is_unilateral_downgrade(previous, target):
        required_days = config.state_machine.unilateral_downgrade_confirmation_days
        transition_rule = "UNILATERAL_DOWNGRADE"
    elif reversal_target is not None and _has_directional_pivot_break(target, features):
        required_days = config.state_machine.opposite_confirmation_days
        transition_rule = "FAST_REVERSAL"
    elif previous in TREND_STATES and target in RANGE_STATES:
        required_days = config.state_machine.trend_exit_confirmation_days
        transition_rule = "TREND_EXIT"
    if reentry_cooldown:
        required_days = max(required_days, config.state_machine.confirmation_days)
        transition_rule = f"{transition_rule}_REENTRY_COOLDOWN"
    same_pending = memory.pending_state == target
    if (
        config.direction_priority.enabled
        and _direction(previous) != _direction(target)
        and memory.pending_state is not None
        and _direction(memory.pending_state) == _direction(target)
    ):
        # Narrow/wide changes must not restart a confirmed exit from a trend.
        same_pending = True
    pending_days = memory.pending_days + 1 if same_pending else 1
    if pending_days >= required_days:
        new_memory = _changed_memory(previous, target)
        return StateTransition(
            previous_stable_state=previous,
            stable_state=target,
            pending_state=None,
            pending_days=0,
            state_changed=True,
            change_reason=(
                "FAST_REVERSAL_CONFIRMED_SWITCH"
                if reversal_target is not None
                else "CONFIRMED_STATE_SWITCH"
            ),
            memory=new_memory,
            transition_rule=transition_rule,
        )

    pending_memory = StateMemory(
        stable_state=previous,
        pending_state=target,
        pending_days=pending_days,
        last_stable_state=memory.last_stable_state,
        stable_days=max(memory.stable_days, 1) + 1,
    )
    return StateTransition(
        previous_stable_state=previous,
        stable_state=previous,
        pending_state=target,
        pending_days=pending_days,
        state_changed=False,
        change_reason="PENDING_CONFIRMATION",
        memory=pending_memory,
        transition_rule=transition_rule,
    )


def _preview_dual_confirmation(
    target: RegimeState,
    features: FeatureSnapshot,
    config: RegimeConfig,
) -> bool:
    if not config.preview.enabled or not features.preview_ready:
        return False
    target_direction = _direction(target)
    if target_direction == 0:
        return False
    preview_direction = int(np.sign(features.preview_direction_score))
    return (
        preview_direction == target_direction
        and abs(features.preview_direction_score) >= config.preview.fast_confirmation_score
        and abs(features.preview_move_atr) >= config.preview.fast_confirmation_move_atr
    )


def _preview_vetoes_transition(
    previous: RegimeState,
    target: RegimeState,
    features: FeatureSnapshot,
    config: RegimeConfig,
) -> bool:
    if not config.preview.enabled or not features.preview_ready:
        return False
    if (
        abs(features.preview_direction_score) < config.preview.transition_veto_score
        or abs(features.preview_move_atr) < config.preview.transition_veto_move_atr
    ):
        return False
    preview_direction = int(np.sign(features.preview_direction_score))
    target_direction = _direction(target)
    previous_direction = _direction(previous)
    if target_direction != 0:
        return preview_direction != target_direction
    return previous_direction != 0 and preview_direction == previous_direction


def _retain_memory(memory: StateMemory) -> StateMemory:
    return StateMemory(
        stable_state=memory.stable_state,
        last_stable_state=memory.last_stable_state,
        stable_days=max(memory.stable_days, 1) + 1,
    )


def _retain_protected_direction(memory: StateMemory, target: RegimeState) -> StateMemory:
    """Keep same-direction trend evidence while narrow-range protection is active."""
    protected_direction = _direction(target)
    protected_days = (
        memory.protected_direction_days + 1
        if memory.protected_direction == protected_direction
        else 1
    )
    return StateMemory(
        stable_state=memory.stable_state,
        last_stable_state=memory.last_stable_state,
        stable_days=max(memory.stable_days, 1) + 1,
        protected_direction=protected_direction,
        protected_direction_days=protected_days,
    )


def _changed_memory(previous: RegimeState, target: RegimeState) -> StateMemory:
    return StateMemory(
        stable_state=target,
        last_stable_state=previous,
        stable_days=1,
    )


def _is_unilateral_downgrade(previous: RegimeState, target: RegimeState) -> bool:
    return (
        previous in UNILATERAL_STATES
        and target in CHOPPY_STATES
        and _direction(previous) == _direction(target)
    )


def _protected_directional_streak_confirms(
    previous: RegimeState,
    target: RegimeState,
    memory: StateMemory,
    config: RegimeConfig,
    reentry_cooldown: bool,
) -> bool:
    return (
        previous == RegimeState.NARROW_RANGE
        and target in UNILATERAL_STATES
        and not reentry_cooldown
        and memory.protected_direction == _direction(target)
        and memory.protected_direction_days
        >= config.state_machine.protected_directional_confirmation_days
    )


def _narrow_range_protection_target(
    previous: RegimeState,
    target: RegimeState,
    features: FeatureSnapshot,
    config: RegimeConfig,
) -> RegimeState:
    settings = config.state_machine
    if (
        previous != RegimeState.NARROW_RANGE
        or target not in TREND_STATES
        or features.width_score > settings.narrow_range_protection_width_max
    ):
        return target
    if (
        features.effective_move_atr >= settings.narrow_range_breakout_move_atr_min
        and features.trend_evidence_score >= settings.narrow_range_breakout_evidence_min
        and _has_directional_pivot_break(target, features)
    ):
        return target
    return RegimeState.NARROW_RANGE


def _has_directional_pivot_break(target: RegimeState, features: FeatureSnapshot) -> bool:
    return (
        features.break_above_swing_high if target in UP_STATES else features.break_below_swing_low
    )


def _is_reentry_cooldown(memory: StateMemory, target: RegimeState, config: RegimeConfig) -> bool:
    return (
        memory.last_stable_state == target
        and memory.stable_days <= config.state_machine.reentry_cooldown_days
    )


def _direction(state: RegimeState) -> int:
    if state in UP_STATES:
        return 1
    if state in DOWN_STATES:
        return -1
    return 0


def _canonical_direction_target(state: RegimeState) -> RegimeState:
    if state in UP_STATES:
        return RegimeState.CHOPPY_UP
    if state in DOWN_STATES:
        return RegimeState.CHOPPY_DOWN
    return RegimeState.WIDE_RANGE


def calculate_transition_risk(
    features: FeatureSnapshot,
    decision: ClassificationDecision,
    transition: StateTransition,
    config: RegimeConfig,
) -> float:
    if not features.v2_ready:
        raise ValueError("V2 transition risk requires a V2-ready feature snapshot")
    return _calculate_transition_risk_v2(features, decision, transition, config)


def _calculate_transition_risk_v2(
    features: FeatureSnapshot,
    decision: ClassificationDecision,
    transition: StateTransition,
    config: RegimeConfig,
) -> float:
    evidence_boundary = _boundary_proximity(
        features.trend_evidence_score,
        config.adaptive_trend.evidence_threshold,
        scale=max(config.adaptive_trend.evidence_threshold, 1.0),
    )
    move_boundary = _boundary_proximity(
        features.effective_move_atr,
        config.adaptive_trend.move_atr_min,
        scale=max(config.adaptive_trend.move_atr_min, 0.5),
    )
    width_boundary = _boundary_proximity(
        features.width_score,
        config.range.raw_split,
        scale=25.0,
    )
    directional_state = (
        decision.raw_state if decision.raw_state in UNILATERAL_STATES else transition.stable_state
    )
    if directional_state in UP_STATES:
        path_score = features.up_path_score
    elif directional_state in DOWN_STATES:
        path_score = features.down_path_score
    else:
        path_score = 0.0
    path_threshold = (
        config.swings.unilateral_exit
        if transition.stable_state in UNILATERAL_STATES
        else config.swings.unilateral_enter
    )
    path_boundary = _boundary_proximity(path_score, path_threshold, scale=30.0)
    if decision.raw_state in RANGE_STATES:
        boundary = max(evidence_boundary, move_boundary, width_boundary)
    elif directional_state in UNILATERAL_STATES:
        boundary = max(evidence_boundary, path_boundary)
    else:
        boundary = max(evidence_boundary, move_boundary, path_boundary)
    trend_velocity = min(abs(features.trend_score_delta) / 30.0, 1.0)
    path_velocity = min(abs(features.monotonic_score_delta) / 25.0, 1.0)
    width_velocity = min(abs(features.width_score_delta) / 25.0, 1.0)
    horizon_conflict = float(
        np.sign(features.short_trend_score) != np.sign(features.long_trend_score)
        and abs(features.short_trend_score) >= config.adaptive_trend.conflict_activation
    )
    pivot_break = float(features.break_below_swing_low or features.break_above_swing_high)
    pending = 1.0 if transition.pending_state is not None else 0.0
    raw_conflict = 1.0 if decision.raw_state != transition.stable_state else 0.0
    score = 100.0 * (
        0.22 * boundary
        + 0.15 * trend_velocity
        + 0.12 * path_velocity
        + 0.12 * width_velocity
        + 0.16 * horizon_conflict
        + 0.08 * pivot_break
        + 0.08 * pending
        + 0.07 * raw_conflict
    )
    return float(np.clip(score, 0.0, 100.0))


def _boundary_proximity(value: float, threshold: float, *, scale: float) -> float:
    """Return 1 near a decision boundary and decay to 0 outside its calibration band."""
    return float(1.0 - min(abs(value - threshold) / max(scale, 1e-12), 1.0))


def _v2_reversal_target(
    stable: RegimeState,
    raw: RegimeState,
    features: FeatureSnapshot,
    config: RegimeConfig,
) -> tuple[RegimeState | None, bool]:
    if stable in UP_STATES:
        short_reversed = features.short_trend_score <= -config.reversal.short_score_threshold
        structure_confirmed = features.break_below_swing_low
        medium_confirmed = features.medium_trend_score <= 0.0
        target = RegimeState.CHOPPY_DOWN
    elif stable in DOWN_STATES:
        short_reversed = features.short_trend_score >= config.reversal.short_score_threshold
        structure_confirmed = features.break_above_swing_high
        medium_confirmed = features.medium_trend_score >= 0.0
        target = RegimeState.CHOPPY_UP
    else:
        return None, False

    if not short_reversed or not (structure_confirmed or medium_confirmed):
        return None, False
    immediate_structure = (
        structure_confirmed or not config.reversal.require_pivot_break_for_immediate
    )
    immediate = (
        abs(features.short_trend_score) >= config.reversal.immediate_score_threshold
        and immediate_structure
    )
    return target, immediate


def _hysteresis_target_v2(
    stable: RegimeState,
    raw: RegimeState,
    features: FeatureSnapshot,
    config: RegimeConfig,
) -> RegimeState:
    if config.range.absolute_enabled and stable in RANGE_STATES and raw in RANGE_STATES:
        width = features.range_mean_pct
        if stable == RegimeState.NARROW_RANGE and width < config.range.absolute_wide_enter:
            return stable
        if stable == RegimeState.WIDE_RANGE and width > config.range.absolute_narrow_enter:
            return stable
        return raw
    stable_direction = 1 if stable in UP_STATES else -1 if stable in DOWN_STATES else 0
    short_agrees = stable_direction != 0 and np.sign(features.short_trend_score) == stable_direction
    trend_score_agrees = stable_direction != 0 and np.sign(features.trend_score) == stable_direction
    if stable in UNILATERAL_STATES and raw in RANGE_STATES and trend_score_agrees:
        path_score = features.up_path_score if stable in UP_STATES else features.down_path_score
        path_degraded = path_score < config.swings.unilateral_exit
        residual_trend = (
            abs(features.trend_score) >= config.trend.exit_threshold
            and features.trend_evidence_score >= 0.75 * config.adaptive_trend.evidence_threshold
        )
        if path_degraded and residual_trend:
            return RegimeState.CHOPPY_UP if stable in UP_STATES else RegimeState.CHOPPY_DOWN

    if (
        stable in TREND_STATES
        and raw in RANGE_STATES
        and abs(features.trend_score) >= config.trend.exit_threshold
        and (
            short_agrees
            or features.trend_evidence_score >= config.adaptive_trend.evidence_threshold
        )
    ):
        return stable

    if (
        stable in RANGE_STATES
        and raw in TREND_STATES
        and abs(features.trend_score) < config.trend.enter_threshold
    ):
        return stable

    same_direction = (stable in UP_STATES and raw in UP_STATES) or (
        stable in DOWN_STATES and raw in DOWN_STATES
    )
    if same_direction and stable in UNILATERAL_STATES and raw in CHOPPY_STATES:
        path_score = features.up_path_score if stable in UP_STATES else features.down_path_score
        if path_score >= config.swings.unilateral_exit:
            return stable

    if (
        stable == RegimeState.NARROW_RANGE
        and raw == RegimeState.WIDE_RANGE
        and features.width_score <= config.range.wide_enter
    ):
        return stable
    if (
        stable == RegimeState.WIDE_RANGE
        and raw == RegimeState.NARROW_RANGE
        and features.width_score >= config.range.narrow_enter
    ):
        return stable
    return raw
