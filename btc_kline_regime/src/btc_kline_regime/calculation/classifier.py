from __future__ import annotations

import numpy as np

from .config import RegimeConfig
from .models import (
    DOWN_STATES,
    RANGE_STATES,
    UP_STATES,
    ClassificationDecision,
    DataQuality,
    FeatureSnapshot,
    RegimeState,
)


def classify_raw(
    features: FeatureSnapshot, quality: DataQuality, config: RegimeConfig
) -> ClassificationDecision:
    if not features.all_finite():
        raise ValueError("feature snapshot contains non-finite values")
    if not features.v2_ready:
        raise ValueError("V2 classification requires a V2-ready feature snapshot")
    return _classify_v2(features, quality, config)


def _classify_v2(
    features: FeatureSnapshot, quality: DataQuality, config: RegimeConfig
) -> ClassificationDecision:
    legacy = _classify_v2_legacy(features, quality, config)
    if not config.direction_priority.enabled:
        return legacy
    return _classify_v2_direction_priority(features, quality, config, legacy)


def _classify_v2_legacy(
    features: FeatureSnapshot, quality: DataQuality, config: RegimeConfig
) -> ClassificationDecision:
    score_direction = 1 if features.trend_score > 0.0 else -1
    majority_matches = features.majority_direction == score_direction
    short_override = (
        abs(features.short_trend_score) >= config.reversal.short_score_threshold
        and np.sign(features.short_trend_score) == score_direction
    )
    direction_supported = majority_matches or short_override
    vote_supported = (
        features.vote_agreement >= config.adaptive_trend.vote_agreement_min or short_override
    )
    trend_candidate = (
        abs(features.trend_score) >= config.trend.raw_threshold
        and features.trend_evidence_score >= config.adaptive_trend.evidence_threshold
        and features.effective_move_atr >= config.adaptive_trend.move_atr_min
        and direction_supported
        and vote_supported
    )
    direction_path_score = (
        features.up_path_score if score_direction > 0 else features.down_path_score
    )
    direction_pullback = (
        features.up_pullback_ratio if score_direction > 0 else features.down_rebound_ratio
    )
    structure_confirmed = _directional_structure_confirmed(score_direction, features, config)
    single_trend = (
        direction_path_score >= config.swings.unilateral_enter
        and features.adaptive_er >= config.swings.er_hard_min
        and direction_pullback <= config.swings.pullback_max
        and structure_confirmed
    )

    reasons: list[str] = []
    if trend_candidate:
        direction = "UP" if score_direction > 0 else "DOWN"
        reasons.extend(
            [
                f"ADAPTIVE_TREND_{direction}",
                "CONTINUOUS_TREND_EVIDENCE_PASSED",
                "MULTISCALE_DIRECTION_SUPPORTED",
            ]
        )
        if short_override:
            reasons.append("SHORT_HORIZON_OVERRIDE_ACTIVE")
        if abs(features.swing_direction_score) >= config.adaptive_trend.structure_neutral_band:
            swing_matches = np.sign(features.swing_direction_score) == score_direction
            reasons.append(
                "SWING_STRUCTURE_ALIGNED" if swing_matches else "SWING_STRUCTURE_CONFLICT"
            )
        if single_trend:
            reasons.append("DIRECTIONAL_PATH_MONOTONIC")
            raw_state = (
                RegimeState.UNILATERAL_UP if score_direction > 0 else RegimeState.UNILATERAL_DOWN
            )
        else:
            reasons.append(
                "DIRECTIONAL_PATH_HAS_PULLBACKS"
                if direction_path_score < config.swings.unilateral_enter
                or features.adaptive_er < config.swings.er_hard_min
                or direction_pullback > config.swings.pullback_max
                else "DIRECTIONAL_STRUCTURE_UNCONFIRMED"
            )
            raw_state = RegimeState.CHOPPY_UP if score_direction > 0 else RegimeState.CHOPPY_DOWN
        confidence = _trend_confidence_v2(features, quality, direction_path_score, config)
    else:
        reasons.extend(
            _failed_trend_reasons_v2(
                features,
                direction_supported=direction_supported,
                vote_supported=vote_supported,
                config=config,
            )
        )
        if _range_is_narrow(features, config):
            raw_state = RegimeState.NARROW_RANGE
            reasons.append("ADAPTIVE_WIDTH_BELOW_SPLIT")
        else:
            raw_state = RegimeState.WIDE_RANGE
            reasons.append("ADAPTIVE_WIDTH_ABOVE_SPLIT")
        confidence = _range_confidence_v2(features, quality, config)

    confidence = float(np.clip(confidence, 0.0, 1.0))
    return ClassificationDecision(
        raw_state=raw_state,
        trend_candidate=trend_candidate,
        single_trend=single_trend,
        base_confidence=confidence,
        reason_codes=tuple(reasons),
    )


def _classify_v2_direction_priority(
    features: FeatureSnapshot,
    quality: DataQuality,
    config: RegimeConfig,
    legacy: ClassificationDecision,
) -> ClassificationDecision:
    settings = config.direction_priority
    score = direction_priority_score(features, config)
    threshold = settings.up_score_threshold if score >= 0.0 else settings.down_score_threshold
    evidence_score, move_atr, vote_agreement = direction_priority_support(features, config)
    directional = (
        abs(score) >= threshold
        and evidence_score >= settings.evidence_threshold
        and move_atr >= settings.move_atr_min
        and vote_agreement >= settings.vote_agreement_min
    )
    reasons = [
        "DIRECTION_PRIORITY_ENABLED",
        f"DIRECTION_SCORE_{score:+.1f}",
    ]
    if config.preview.enabled:
        reasons.extend(
            [
                "T_PLUS_1_11H_PREVIEW_ENABLED",
                f"PREVIEW_SCORE_{features.preview_direction_score:+.1f}",
            ]
        )
    if directional and score > 0.0:
        raw_state = (
            legacy.raw_state
            if legacy.raw_state in UP_STATES
            else RegimeState.CHOPPY_UP
        )
        reasons.append("DIRECTION_PRIORITY_UP")
    elif directional:
        raw_state = (
            legacy.raw_state
            if legacy.raw_state in DOWN_STATES
            else RegimeState.CHOPPY_DOWN
        )
        reasons.append("DIRECTION_PRIORITY_DOWN")
    else:
        raw_state = (
            legacy.raw_state
            if legacy.raw_state in RANGE_STATES
            else (
                RegimeState.NARROW_RANGE
                if _range_is_narrow(features, config)
                else RegimeState.WIDE_RANGE
            )
        )
        reasons.append("DIRECTION_PRIORITY_RANGE")
        if config.range.absolute_enabled:
            reasons.extend([
                f"ABSOLUTE_RANGE_WINDOW_{features.range_mean_window}",
                f"RANGE_MEAN_PCT_{features.range_mean_pct:.6f}",
                "RANGE_BELOW_ABSOLUTE_SPLIT"
                if features.range_mean_pct < config.range.absolute_split
                else "RANGE_AT_OR_ABOVE_ABSOLUTE_SPLIT",
            ])
        reasons.extend(_direction_priority_failed_gates(features, score, threshold, config))
    if raw_state == legacy.raw_state:
        reasons.append("LEGACY_SUBTYPE_REUSED")
    else:
        reasons.append("DIRECTION_OVERRULED_LEGACY_CLASS")
    confidence = _direction_priority_confidence(
        features,
        quality,
        score=score,
        threshold=threshold,
        directional=directional,
    )
    return ClassificationDecision(
        raw_state=raw_state,
        trend_candidate=directional,
        single_trend=raw_state in {RegimeState.UNILATERAL_UP, RegimeState.UNILATERAL_DOWN},
        base_confidence=confidence,
        reason_codes=tuple(reasons),
    )


def direction_priority_score(features: FeatureSnapshot, config: RegimeConfig) -> float:
    settings = config.direction_priority
    di_score = float(
        np.clip((features.plus_di_14 - features.minus_di_14) * 2.5, -100.0, 100.0)
    )
    base_score = float(
        settings.short_weight * features.short_trend_score
        + settings.medium_weight * features.medium_trend_score
        + settings.long_weight * features.long_trend_score
        + settings.swing_weight * features.swing_direction_score
        + settings.di_weight * di_score
    )
    if not config.preview.enabled:
        return base_score
    _validate_preview(features, config)
    preview_weight = config.preview.direction_weight
    return float(
        (1.0 - preview_weight) * base_score
        + preview_weight * features.preview_direction_score
    )


def _range_is_narrow(features: FeatureSnapshot, config: RegimeConfig) -> bool:
    if config.range.absolute_enabled:
        return features.range_mean_pct < config.range.absolute_split
    return features.width_score < config.range.raw_split


def direction_priority_support(
    features: FeatureSnapshot,
    config: RegimeConfig,
) -> tuple[float, float, float]:
    evidence_score = features.trend_evidence_score
    move_atr = features.effective_move_atr
    vote_agreement = features.vote_agreement
    if not config.preview.enabled or not config.preview.classification_support_enabled:
        return evidence_score, move_atr, vote_agreement
    _validate_preview(features, config)
    preview_strength = abs(features.preview_direction_score)
    evidence_score = max(
        evidence_score,
        preview_strength * config.preview.evidence_multiplier,
    )
    move_atr = max(
        move_atr,
        abs(features.preview_move_atr) * config.preview.move_multiplier,
    )
    preview_vote = 0.5 + 0.5 * preview_strength / 100.0
    vote_agreement = max(vote_agreement, preview_vote)
    return float(evidence_score), float(move_atr), float(vote_agreement)


def _validate_preview(features: FeatureSnapshot, config: RegimeConfig) -> None:
    if not features.preview_ready:
        raise ValueError("preview-enabled classification requires preview features")
    if features.preview_hours != config.preview.required_hours:
        raise ValueError(
            "preview-enabled classification requires exactly "
            f"{config.preview.required_hours} closed hourly bars"
        )


def _direction_priority_failed_gates(
    features: FeatureSnapshot,
    score: float,
    threshold: float,
    config: RegimeConfig,
) -> list[str]:
    settings = config.direction_priority
    evidence_score, move_atr, vote_agreement = direction_priority_support(features, config)
    reasons = []
    if abs(score) < threshold:
        reasons.append("DIRECTION_SCORE_BELOW_THRESHOLD")
    if evidence_score < settings.evidence_threshold:
        reasons.append("DIRECTION_EVIDENCE_INSUFFICIENT")
    if move_atr < settings.move_atr_min:
        reasons.append("DIRECTION_MOVE_INSUFFICIENT")
    if vote_agreement < settings.vote_agreement_min:
        reasons.append("DIRECTION_VOTE_INSUFFICIENT")
    return reasons


def _direction_priority_confidence(
    features: FeatureSnapshot,
    quality: DataQuality,
    *,
    score: float,
    threshold: float,
    directional: bool,
) -> float:
    if directional:
        score_support = np.clip(
            (abs(score) - threshold) / max(100.0 - threshold, 1e-12), 0.0, 1.0
        )
    else:
        score_support = 1.0 - np.clip(abs(score) / max(threshold, 1e-12), 0.0, 1.0)
    evidence_support = np.clip(features.trend_evidence_score / 100.0, 0.0, 1.0)
    move_support = np.clip(features.effective_move_atr / 3.0, 0.0, 1.0)
    confidence = (
        0.35 * score_support
        + 0.25 * evidence_support
        + 0.15 * move_support
        + 0.10 * features.vote_agreement
        + 0.15 * quality.score
    )
    return float(np.clip(confidence, 0.0, 1.0))


def _directional_structure_confirmed(
    score_direction: int, features: FeatureSnapshot, config: RegimeConfig
) -> bool:
    if score_direction > 0:
        return (
            features.break_above_swing_high
            or features.swing_direction_score >= config.adaptive_trend.structure_neutral_band
        )
    return (
        features.break_below_swing_low
        or features.swing_direction_score <= -config.adaptive_trend.structure_neutral_band
    )


def _trend_confidence_v2(
    features: FeatureSnapshot,
    quality: DataQuality,
    direction_path_score: float,
    config: RegimeConfig,
) -> float:
    direction_margin = np.clip(
        (abs(features.trend_score) - config.trend.raw_threshold)
        / max(config.trend.strong_threshold - config.trend.raw_threshold, 1e-12),
        0.0,
        1.0,
    )
    evidence_margin = np.clip(
        (features.trend_evidence_score - config.adaptive_trend.evidence_threshold)
        / max(100.0 - config.adaptive_trend.evidence_threshold, 1e-12),
        0.0,
        1.0,
    )
    path_margin = np.clip(direction_path_score / 100.0, 0.0, 1.0)
    return float(
        0.25 * direction_margin
        + 0.25 * evidence_margin
        + 0.20 * path_margin
        + 0.10 * features.vote_agreement
        + 0.20 * quality.score
    )


def _range_confidence_v2(
    features: FeatureSnapshot, quality: DataQuality, config: RegimeConfig
) -> float:
    no_trend_evidence = np.clip(
        (config.adaptive_trend.evidence_threshold - features.trend_evidence_score)
        / max(config.adaptive_trend.evidence_threshold, 1e-12),
        0.0,
        1.0,
    )
    width_margin = np.clip(abs(features.width_score - config.range.raw_split) / 50.0, 0.0, 1.0)
    return float(0.40 * no_trend_evidence + 0.30 * width_margin + 0.30 * quality.score)


def _failed_trend_reasons_v2(
    features: FeatureSnapshot,
    *,
    direction_supported: bool,
    vote_supported: bool,
    config: RegimeConfig,
) -> list[str]:
    reasons: list[str] = []
    if abs(features.trend_score) < config.trend.raw_threshold:
        reasons.append("ADAPTIVE_TREND_BELOW_THRESHOLD")
    if features.trend_evidence_score < config.adaptive_trend.evidence_threshold:
        reasons.append("CONTINUOUS_TREND_EVIDENCE_INSUFFICIENT")
    if features.effective_move_atr < config.adaptive_trend.move_atr_min:
        reasons.append("MULTISCALE_MOVE_BELOW_ATR_THRESHOLD")
    if not vote_supported:
        reasons.append("MULTISCALE_DIRECTION_VOTES_MIXED")
    if not direction_supported:
        reasons.append("ADAPTIVE_TREND_DIRECTION_CONFLICT")
    return reasons or ["NO_EFFECTIVE_TREND"]
