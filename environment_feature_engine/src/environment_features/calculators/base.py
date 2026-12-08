from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..context import CalculationContext, SeriesEvidence
from ..formulas import (
    directional_score,
    historical_percentile,
    risk_score,
    robust_z,
    weighted_score,
)
from ..models import FeatureObservation


def series_observation(
    context: CalculationContext,
    evidence: SeriesEvidence,
    *,
    score_mode: str = "directional",
    direction: float = 1.0,
    raw_value: Any = None,
    transformed_value: Any = None,
    series_override: pd.Series | None = None,
    components: dict[str, Any] | None = None,
) -> FeatureObservation:
    values = evidence.values if series_override is None else series_override.dropna()
    confidence, flags = context.series_confidence(
        SeriesEvidence(
            values=values,
            sources=evidence.sources,
            latest_available_at=evidence.latest_available_at,
            availability_assumed=evidence.availability_assumed,
            backfilled_ratio=evidence.backfilled_ratio,
            anomaly_ratio=evidence.anomaly_ratio,
        )
    )
    if values.empty:
        return missing()
    raw = _number(values.iloc[-1]) if raw_value is None else raw_value
    z = robust_z(
        values,
        window=context.config.engine.baseline_window,
        min_history=context.config.engine.min_history,
    )
    percentile = historical_percentile(
        values,
        window=context.config.engine.baseline_window,
        min_history=context.config.engine.min_history,
    )
    if score_mode == "risk":
        score = risk_score(z, z_cap=context.config.engine.z_cap)
    elif score_mode == "percentile":
        score = percentile * 100.0 if percentile is not None else None
    elif score_mode == "none":
        score = None
    else:
        score = directional_score(
            z,
            direction=direction,
            scale=context.config.engine.z_scale,
        )
    return FeatureObservation(
        raw_value=raw,
        transformed_value=transformed_value,
        z_score=z,
        percentile=percentile,
        feature_score=score,
        confidence=confidence,
        coverage=min(1.0, len(values) / max(context.config.engine.min_history, 1)),
        quality_flags=flags,
        source_refs=evidence.sources,
        components=components or {},
    )


def frame_observation(
    context: CalculationContext,
    frame: pd.DataFrame,
    *,
    raw_value: Any,
    transformed_value: Any = None,
    feature_score: float | None = None,
    z_score: float | None = None,
    percentile: float | None = None,
    components: dict[str, Any] | None = None,
    coverage: float = 1.0,
) -> FeatureObservation:
    confidence, flags, sources = context.group_quality(frame)
    return FeatureObservation(
        raw_value=raw_value,
        transformed_value=transformed_value,
        z_score=z_score,
        percentile=percentile,
        feature_score=feature_score,
        confidence=confidence,
        coverage=float(np.clip(coverage, 0.0, 1.0)),
        quality_flags=flags,
        source_refs=sources,
        components=components or {},
    )


def composite_observation(
    components: Mapping[str, float | None],
    weights: Mapping[str, float],
    *,
    lower: float = -100.0,
    upper: float = 100.0,
    inputs: list[FeatureObservation] | None = None,
) -> FeatureObservation:
    score, coverage = weighted_score(components, weights, lower=lower, upper=upper)
    used_inputs = [item for item in inputs or [] if item.feature_score is not None]
    confidence = (
        sum(item.confidence for item in used_inputs) / len(used_inputs) * coverage
        if used_inputs
        else 0.0
    )
    flags = {flag for item in inputs or [] for flag in item.quality_flags}
    if score is None:
        flags.add("MISSING_COMPONENTS")
    elif coverage < 1.0:
        flags.add("PARTIAL_COMPONENT_COVERAGE")
    sources = {source for item in inputs or [] for source in item.source_refs}
    return FeatureObservation(
        raw_value=dict(components),
        transformed_value=None,
        feature_score=score,
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        coverage=coverage,
        quality_flags=tuple(sorted(flags)),
        source_refs=tuple(sorted(sources)),
        components=dict(components),
    )


def missing(*flags: str) -> FeatureObservation:
    return FeatureObservation(
        confidence=0.0,
        coverage=0.0,
        quality_flags=tuple(sorted(set(flags or ("MISSING_INPUT",)))),
    )


def observation_score(observation: FeatureObservation | None) -> float | None:
    return observation.feature_score if observation is not None else None


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None
