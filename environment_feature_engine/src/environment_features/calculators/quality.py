from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..context import CalculationContext
from ..models import FeatureObservation
from .base import missing


def calculate_quality(context: CalculationContext) -> dict[str, FeatureObservation]:
    required_metrics = context.config.quality.required_metrics
    daily_metrics = context.config.quality.daily_metrics
    required_sources = {source.lower() for source in context.config.quality.required_sources}
    available_metrics = set(context.bundle.series["metric"].astype(str).unique())
    available_sources = set(context.input_quality_rows()["source"].astype(str).str.lower().unique())

    field_coverage = (
        len(set(required_metrics) & available_metrics) / len(required_metrics)
        if required_metrics
        else 1.0
    )
    source_coverage = (
        len(required_sources & available_sources) / len(required_sources)
        if required_sources
        else 1.0
    )
    time_coverage = _time_coverage(context, daily_metrics)
    quality_rows = context.input_quality_rows()
    anomaly_rate = (
        float(quality_rows["anomaly_flag"].astype(bool).mean()) if not quality_rows.empty else 1.0
    )
    backfill_rate = (
        float(quality_rows["is_backfilled"].astype(bool).mean()) if not quality_rows.empty else 1.0
    )
    freshness_hours = _freshness_hours(context, required_metrics)
    freshness_score = (
        math.exp(
            -max(0.0, freshness_hours - context.config.quality.freshness_sla_hours)
            / context.config.quality.freshness_sla_hours
        )
        if freshness_hours is not None
        else 0.0
    )

    values = {
        "DQ01": _quality_observation(field_coverage, field_coverage * 100.0),
        "DQ02": _quality_observation(time_coverage, time_coverage * 100.0),
        "DQ03": _quality_observation(freshness_hours, freshness_score * 100.0),
        "DQ04": _quality_observation(source_coverage, source_coverage * 100.0),
        "DQ05": _quality_observation(anomaly_rate, (1.0 - anomaly_rate) * 100.0),
        "DQ06": _quality_observation(backfill_rate, (1.0 - backfill_rate) * 100.0),
    }
    quality_score = 100.0 * (
        0.30 * field_coverage
        + 0.25 * time_coverage
        + 0.15 * source_coverage
        + 0.15 * freshness_score
        + 0.10 * (1.0 - anomaly_rate)
        + 0.05 * (1.0 - backfill_rate)
    )
    flags: list[str] = []
    if field_coverage < 1.0:
        flags.append("MISSING_REQUIRED_METRIC")
    if source_coverage < 1.0:
        flags.append("MISSING_SOURCE")
    if time_coverage < 0.9:
        flags.append("INCOMPLETE_TIME_COVERAGE")
    if freshness_hours is None or freshness_hours > context.config.quality.freshness_sla_hours:
        flags.append("STALE_VALUE")
    if anomaly_rate > 0:
        flags.append("ANOMALOUS_INPUT")
    if backfill_rate > 0:
        flags.append("BACKFILLED_INPUT")
    if quality_rows.empty:
        flags.append("NO_INPUT_DATA")
    values["DQ07"] = FeatureObservation(
        raw_value={
            "field_coverage": field_coverage,
            "time_coverage": time_coverage,
            "source_coverage": source_coverage,
            "freshness_hours": freshness_hours,
            "anomaly_rate": anomaly_rate,
            "backfill_rate": backfill_rate,
        },
        transformed_value=quality_score,
        feature_score=float(np.clip(quality_score, 0.0, 100.0)),
        confidence=float(np.clip(quality_score / 100.0, 0.0, 1.0)),
        coverage=field_coverage,
        quality_flags=tuple(sorted(set(flags))),
        source_refs=tuple(sorted(available_sources)),
    )
    return values


def _time_coverage(context: CalculationContext, metrics: tuple[str, ...]) -> float:
    if not metrics:
        return 1.0
    expected = context.config.quality.lookback_days
    coverage: list[float] = []
    for metric in metrics:
        evidence = context.metric_series(metric)
        if evidence.values.empty:
            coverage.append(0.0)
            continue
        end = context.as_of_time.floor("D")
        start = end - pd.Timedelta(days=expected - 1)
        count = evidence.values.loc[
            (evidence.values.index >= start) & (evidence.values.index <= end)
        ].count()
        coverage.append(min(1.0, count / expected))
    return float(np.mean(coverage))


def _freshness_hours(
    context: CalculationContext,
    required_metrics: tuple[str, ...],
) -> float | None:
    ages: list[float] = []
    for metric in required_metrics:
        evidence = context.metric_series(metric)
        if evidence.latest_available_at is None:
            continue
        ages.append(
            max(
                0.0,
                (context.as_of_time - evidence.latest_available_at).total_seconds() / 3600.0,
            )
        )
    if ages:
        return max(ages)
    rows = context.input_quality_rows()
    if rows.empty:
        return None
    latest = rows["available_at"].max()
    return max(0.0, (context.as_of_time - latest).total_seconds() / 3600.0)


def _quality_observation(raw: float | None, score: float | None) -> FeatureObservation:
    if raw is None or score is None:
        return missing()
    return FeatureObservation(
        raw_value=raw,
        transformed_value=score,
        feature_score=float(np.clip(score, 0.0, 100.0)),
        confidence=1.0,
        coverage=1.0,
    )
