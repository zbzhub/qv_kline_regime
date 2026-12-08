from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from ..context import CalculationContext, SeriesEvidence
from ..formulas import directional_score
from ..models import FeatureObservation
from .base import composite_observation, frame_observation, missing


def calculate_macro(context: CalculationContext) -> dict[str, FeatureObservation]:
    output: dict[str, FeatureObservation] = {}
    events = context.macro_frame()
    surprise_specs = {
        "SM01": ("cpi", 1.0),
        "SM02": ("core_cpi", 1.0),
        "SM03": ("pce", 1.0),
        "SM04": ("nonfarm", 1.0),
        "SM05": ("unemployment", -1.0),
    }
    for code, (category, direction) in surprise_specs.items():
        output[code] = _surprise_observation(context, events, category, direction)

    output["SM06"] = _revision_observation(context, events)
    output.update(_event_calendar_features(context, events))
    output["SM10"] = _inflation_yoy_trend(context)
    output["SM11"] = _inflation_mom_trend(context)
    output["SM12"] = _employment_trend(context)
    output["SM13"] = _release_trend(context, "gdp_growth", short=1, long=4)
    output["SM14"] = _revision_strength(context)

    inflation_components = {
        "cpi_surprise": output["SM01"].feature_score,
        "core_cpi_surprise": output["SM02"].feature_score,
        "pce_surprise": output["SM03"].feature_score,
        "yoy_trend": output["SM10"].feature_score,
        "mom_trend": output["SM11"].feature_score,
    }
    output["SM15"] = composite_observation(
        inflation_components,
        context.config.weight_group("macro_inflation"),
        inputs=[output[code] for code in ("SM01", "SM02", "SM03", "SM10", "SM11")],
    )

    growth_components = {
        "nonfarm_surprise": output["SM04"].feature_score,
        "unemployment_surprise": output["SM05"].feature_score,
        "employment_trend": output["SM12"].feature_score,
        "gdp_trend": output["SM13"].feature_score,
        "gdp_revision": output["SM14"].feature_score,
    }
    output["SM16"] = composite_observation(
        growth_components,
        context.config.weight_group("macro_growth"),
        inputs=[output[code] for code in ("SM04", "SM05", "SM12", "SM13", "SM14")],
    )

    count_map = output["SM07"].raw_value if isinstance(output["SM07"].raw_value, dict) else {}
    hours = output["SM08"].raw_value if isinstance(output["SM08"].raw_value, (int, float)) else None
    cluster = (
        output["SM09"].raw_value if isinstance(output["SM09"].raw_value, (int, float)) else None
    )
    surprise_risks = [
        min(100.0, abs(item.z_score) / context.config.engine.z_cap * 100.0)
        for item in (output["SM01"], output["SM02"], output["SM03"], output["SM04"], output["SM05"])
        if item.z_score is not None
    ]
    event_risk_components = {
        "count": min(100.0, float(count_map.get("7d", 0)) / 5.0 * 100.0),
        "proximity": 100.0 * math.exp(-hours / 48.0) if hours is not None else None,
        "cluster": cluster * 100.0 if cluster is not None else None,
        "surprise": max(surprise_risks) if surprise_risks else None,
    }
    output["SM17"] = composite_observation(
        event_risk_components,
        context.config.weight_group("macro_event_risk"),
        lower=0.0,
        upper=100.0,
        inputs=[
            output[code]
            for code in ("SM01", "SM02", "SM03", "SM04", "SM05", "SM07", "SM08", "SM09")
        ],
    )
    return output


def _surprise_observation(
    context: CalculationContext,
    events: pd.DataFrame,
    category: str,
    direction: float,
) -> FeatureObservation:
    if events.empty:
        return missing()
    selected = events.copy()
    selected["normalized_category"] = selected.apply(_event_category, axis=1)
    selected = selected.loc[selected["normalized_category"].eq(category)]
    selected = selected.dropna(subset=["actual", "forecast"])
    if selected.empty:
        return missing()
    selected = (
        selected.sort_values(["event_time", "available_at"], kind="stable")
        .drop_duplicates("event_id", keep="last")
        .sort_values("event_time", kind="stable")
    )
    surprises = selected["actual"].astype(float) - selected["forecast"].astype(float)
    current = float(surprises.iloc[-1])
    baseline = surprises.iloc[:-1].tail(60)
    z_score = None
    if len(baseline) >= 8:
        standard_deviation = float(baseline.std(ddof=1))
        if math.isfinite(standard_deviation) and standard_deviation > 1e-12:
            z_score = current / standard_deviation
    confidence, flags, sources = context.group_quality(selected)
    if len(baseline) < 8:
        flags = tuple(sorted(set(flags + ("INSUFFICIENT_HISTORY",))))
        confidence *= len(baseline) / 8.0
    latest = selected.iloc[-1]
    return FeatureObservation(
        raw_value={
            "actual": float(latest["actual"]),
            "forecast": float(latest["forecast"]),
            "surprise": current,
            "event_time": latest["event_time"].isoformat(),
        },
        transformed_value=z_score,
        z_score=z_score,
        feature_score=directional_score(
            z_score,
            direction=direction,
            scale=context.config.engine.z_scale,
        ),
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        coverage=min(1.0, len(baseline) / 8.0),
        quality_flags=flags,
        source_refs=sources,
    )


def _revision_observation(
    context: CalculationContext,
    events: pd.DataFrame,
) -> FeatureObservation:
    if events.empty:
        return missing()
    selected = events.dropna(subset=["previous", "revised"]).sort_values(
        ["event_time", "available_at"], kind="stable"
    )
    if selected.empty:
        return missing()
    latest = selected.iloc[-1]
    revision = float(latest["revised"] - latest["previous"])
    return frame_observation(
        context,
        selected,
        raw_value={
            "previous": float(latest["previous"]),
            "revised": float(latest["revised"]),
            "revision": revision,
            "event_id": str(latest["event_id"]),
        },
        transformed_value=revision,
    )


def _event_calendar_features(
    context: CalculationContext,
    events: pd.DataFrame,
) -> dict[str, FeatureObservation]:
    if events.empty:
        return {code: missing() for code in ("SM07", "SM08", "SM09")}
    future = events.loc[
        events["event_time"].gt(context.as_of_time) & events["importance"].ge(3)
    ].copy()
    if future.empty:
        return {
            "SM07": frame_observation(
                context, events, raw_value={"1d": 0, "3d": 0, "7d": 0}, feature_score=0.0
            ),
            "SM08": missing("NO_UPCOMING_HIGH_IMPACT_EVENT"),
            "SM09": frame_observation(context, events, raw_value=0.0, feature_score=0.0),
        }
    counts = {
        f"{days}d": int(future["event_time"].le(context.as_of_time + pd.Timedelta(days=days)).sum())
        for days in (1, 3, 7)
    }
    nearest_hours = float(
        (future["event_time"].min() - context.as_of_time).total_seconds() / 3600.0
    )
    in_week = future.loc[future["event_time"].le(context.as_of_time + pd.Timedelta(days=7))].copy()
    if in_week.empty:
        cluster = 0.0
    else:
        daily_counts = in_week.groupby(in_week["event_time"].dt.floor("D")).size()
        cluster = float(daily_counts.max() / max(daily_counts.sum(), 1))
    return {
        "SM07": frame_observation(
            context,
            future,
            raw_value=counts,
            feature_score=min(100.0, counts["7d"] / 5.0 * 100.0),
        ),
        "SM08": frame_observation(
            context,
            future,
            raw_value=nearest_hours,
            transformed_value=nearest_hours / 24.0,
            feature_score=100.0 * math.exp(-nearest_hours / 48.0),
        ),
        "SM09": frame_observation(
            context,
            future,
            raw_value=cluster,
            feature_score=cluster * 100.0,
        ),
    }


def _inflation_yoy_trend(context: CalculationContext) -> FeatureObservation:
    parts = [_release_delta(context, metric, 1, 3) for metric in ("cpi_yoy", "pce_yoy")]
    return _combine_trends(context, parts)


def _inflation_mom_trend(context: CalculationContext) -> FeatureObservation:
    parts = [_release_delta(context, metric, 3, 12) for metric in ("cpi_mom", "pce_mom")]
    return _combine_trends(context, parts)


def _employment_trend(context: CalculationContext) -> FeatureObservation:
    nonfarm = _release_delta(context, "nonfarm_payrolls", 3, 12)
    unemployment = _release_delta(context, "unemployment_rate", 3, 12)
    if unemployment is not None:
        unemployment = (unemployment[0], -unemployment[1])
    return _combine_trends(context, [nonfarm, unemployment])


def _release_trend(
    context: CalculationContext,
    metric: str,
    *,
    short: int,
    long: int,
) -> FeatureObservation:
    return _combine_trends(context, [_release_delta(context, metric, short, long)])


def _release_delta(
    context: CalculationContext,
    metric: str,
    short: int,
    long: int,
) -> tuple[SeriesEvidence, float] | None:
    evidence = context.metric_series(metric)
    if len(evidence.values) < long:
        return None
    delta = float(evidence.values.tail(short).mean() - evidence.values.tail(long).mean())
    return evidence, delta


def _combine_trends(
    context: CalculationContext,
    parts: list[tuple[SeriesEvidence, float] | None],
) -> FeatureObservation:
    valid = [part for part in parts if part is not None]
    if not valid:
        return missing("INSUFFICIENT_HISTORY")
    values = [part[1] for part in valid]
    standardized: list[float] = []
    for evidence, value in valid:
        baseline = evidence.values.tail(36)
        standard_deviation = float(baseline.std(ddof=1)) if len(baseline) > 1 else 0.0
        standardized.append(value / standard_deviation if standard_deviation > 1e-12 else 0.0)
    score_z = float(np.mean(standardized))
    confidence_flags = [context.series_confidence(part[0]) for part in valid]
    return FeatureObservation(
        raw_value={"component_deltas": values},
        transformed_value=float(np.mean(values)),
        z_score=score_z,
        feature_score=directional_score(score_z, scale=context.config.engine.z_scale),
        confidence=float(np.mean([item[0] for item in confidence_flags])),
        coverage=len(valid) / len(parts),
        quality_flags=tuple(sorted({flag for _, flags in confidence_flags for flag in flags})),
        source_refs=tuple(sorted({source for evidence, _ in valid for source in evidence.sources})),
        components={"standardized_deltas": standardized},
    )


def _revision_strength(context: CalculationContext) -> FeatureObservation:
    evidence = context.metric_series("gdp_revision")
    if len(evidence.values) < 5:
        return missing("INSUFFICIENT_HISTORY")
    baseline = evidence.values.iloc[:-1].tail(20)
    standard_deviation = float(baseline.std(ddof=1))
    if not math.isfinite(standard_deviation) or standard_deviation <= 1e-12:
        return missing("ZERO_VARIANCE")
    z_score = float(evidence.values.iloc[-1] / standard_deviation)
    confidence, flags = context.series_confidence(evidence)
    return FeatureObservation(
        raw_value=float(evidence.values.iloc[-1]),
        transformed_value=z_score,
        z_score=z_score,
        feature_score=directional_score(z_score, scale=context.config.engine.z_scale),
        confidence=confidence,
        coverage=min(1.0, len(evidence.values) / 20.0),
        quality_flags=flags,
        source_refs=evidence.sources,
    )


def _event_category(row: pd.Series) -> str:
    text = f"{row.get('category', '')} {row.get('event_name', '')}".lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", text)
    if "core" in normalized and "cpi" in normalized:
        return "core_cpi"
    if "cpi" in normalized or "consumer_price" in normalized:
        return "cpi"
    if "pce" in normalized or "personal_consumption" in normalized:
        return "pce"
    if "nonfarm" in normalized or "payroll" in normalized:
        return "nonfarm"
    if "unemployment" in normalized or "jobless_rate" in normalized:
        return "unemployment"
    return normalized.strip("_")
