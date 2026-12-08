from __future__ import annotations

import numpy as np
import pandas as pd

from ..context import CalculationContext, SeriesEvidence
from ..formulas import (
    historical_percentile,
    pct_change,
    risk_score,
    robust_z,
    safe_divide,
    signed_streak,
)
from ..models import FeatureObservation
from .base import composite_observation, missing, series_observation


def calculate_onchain(context: CalculationContext) -> dict[str, FeatureObservation]:
    output: dict[str, FeatureObservation] = {}
    active = context.metric_series("active_addresses")
    new = context.metric_series("new_addresses")
    growth = context.metric_series("address_growth")
    balance = context.metric_series("exchange_balance")
    circulating = context.metric_series("circulating_supply")
    net_position = context.metric_series("exchange_net_position_change")
    inflow = context.metric_series("exchange_inflow")
    outflow = context.metric_series("exchange_outflow")

    output["SO01"] = series_observation(context, active, score_mode="percentile")
    output["SO02"] = _change(context, active, 7)
    output["SO03"] = _change(context, active, 30)
    output["SO04"] = series_observation(context, new, score_mode="percentile")
    new_week = pct_change(new.values, 7)
    new_month = pct_change(new.values, 30)
    output["SO05"] = _change(
        context,
        new,
        7,
        raw_value={"change_7d": new_week, "change_30d": new_month},
    )

    active_latest = float(active.values.iloc[-1]) if len(active.values) else None
    new_latest = float(new.values.iloc[-1]) if len(new.values) else None
    ratio = safe_divide(new_latest, active_latest)
    output["SO06"] = _direct_observation(
        context,
        ratio,
        [active, new],
        transformed=ratio,
        score=min(100.0, ratio * 200.0) if ratio is not None else None,
    )
    output["SO07"] = series_observation(
        context,
        growth,
        components={
            "current": float(growth.values.iloc[-1]) if len(growth.values) else None,
            "mean_30d": float(growth.values.tail(30).mean()) if len(growth.values) else None,
        },
    )

    balance_latest = float(balance.values.iloc[-1]) if len(balance.values) else None
    supply_latest = float(circulating.values.iloc[-1]) if len(circulating.values) else None
    balance_share = safe_divide(balance_latest, supply_latest)
    output["SO08"] = series_observation(
        context,
        balance,
        score_mode="percentile",
        raw_value={"balance": balance_latest, "share_of_supply": balance_share},
        components={"share_of_supply": balance_share},
    )
    balance_diff = _difference(balance.values, 7)
    balance_pct = pct_change(balance.values, 7)
    output["SO09"] = _change(
        context,
        balance,
        7,
        raw_value={"difference_7d": balance_diff, "change_7d": balance_pct},
    )
    output["SO10"] = series_observation(context, net_position)
    output["SO11"] = series_observation(context, inflow, score_mode="risk")
    output["SO12"] = series_observation(context, outflow, score_mode="risk")

    netflow = _derived_netflow(inflow, outflow)
    if netflow.values.empty:
        explicit_netflow = context.metric_series("exchange_netflow")
        netflow = explicit_netflow
    output["SO13"] = series_observation(context, netflow)
    netflow_z = robust_z(
        netflow.values,
        context.config.engine.baseline_window,
        context.config.engine.min_history,
    )
    netflow_confidence, netflow_flags = context.series_confidence(netflow)
    output["SO14"] = (
        FeatureObservation(
            raw_value=float(netflow.values.iloc[-1]) if len(netflow.values) else None,
            transformed_value=netflow_z,
            z_score=netflow_z,
            percentile=historical_percentile(
                netflow.values,
                context.config.engine.baseline_window,
                context.config.engine.min_history,
            ),
            feature_score=(
                float(100.0 * np.tanh(netflow_z / context.config.engine.z_scale))
                if netflow_z is not None
                else None
            ),
            confidence=netflow_confidence,
            coverage=min(1.0, len(netflow.values) / context.config.engine.min_history),
            quality_flags=netflow_flags,
            source_refs=netflow.sources,
        )
        if len(netflow.values)
        else missing()
    )

    output["SO15"], output["SO16"] = _flow_streaks(context, netflow)

    activity_components = {
        "active_addresses": output["SO01"].feature_score,
        "new_addresses": output["SO04"].feature_score,
        "address_growth": output["SO07"].feature_score,
    }
    output["SO17"] = composite_observation(
        activity_components,
        context.config.weight_group("onchain_activity"),
        inputs=[output["SO01"], output["SO04"], output["SO07"]],
    )

    balance_pressure = output["SO09"].feature_score
    netflow_pressure = output["SO14"].feature_score
    pressure_components = {
        "balance_change": _direction_to_pressure(balance_pressure),
        "netflow": _direction_to_pressure(netflow_pressure),
        "inflow_extreme": output["SO11"].feature_score,
    }
    output["SO18"] = composite_observation(
        pressure_components,
        context.config.weight_group("exchange_flow_pressure"),
        lower=0.0,
        upper=100.0,
        inputs=[output["SO09"], output["SO11"], output["SO14"]],
    )

    anomaly_components = {
        "active_addresses": risk_score(output["SO01"].z_score, z_cap=context.config.engine.z_cap),
        "new_addresses": risk_score(output["SO04"].z_score, z_cap=context.config.engine.z_cap),
        "inflow": risk_score(output["SO11"].z_score, z_cap=context.config.engine.z_cap),
        "outflow": risk_score(output["SO12"].z_score, z_cap=context.config.engine.z_cap),
        "netflow": risk_score(output["SO14"].z_score, z_cap=context.config.engine.z_cap),
    }
    valid_risks = [value for value in anomaly_components.values() if value is not None]
    anomaly_score = max(valid_risks) if valid_risks else None
    sources = tuple(sorted(set(inflow.sources + outflow.sources + active.sources + new.sources)))
    output["SO19"] = (
        FeatureObservation(
            raw_value=anomaly_components,
            feature_score=anomaly_score,
            confidence=float(
                np.mean(
                    [
                        item.confidence
                        for item in (
                            output["SO01"],
                            output["SO04"],
                            output["SO11"],
                            output["SO12"],
                            output["SO14"],
                        )
                        if item.feature_score is not None
                    ]
                )
            )
            if valid_risks
            else 0.0,
            coverage=len(valid_risks) / len(anomaly_components),
            quality_flags=tuple(
                sorted(
                    {
                        flag
                        for item in (
                            output["SO01"],
                            output["SO04"],
                            output["SO11"],
                            output["SO12"],
                            output["SO14"],
                        )
                        for flag in item.quality_flags
                    }
                )
            ),
            source_refs=sources,
            components=anomaly_components,
        )
        if valid_risks
        else missing()
    )
    return output


def _change(
    context: CalculationContext,
    evidence: SeriesEvidence,
    periods: int,
    *,
    raw_value=None,
) -> FeatureObservation:
    if len(evidence.values) <= periods:
        return missing("INSUFFICIENT_HISTORY")
    changes = evidence.values.pct_change(periods=periods, fill_method=None).dropna()
    return series_observation(
        context,
        evidence,
        raw_value=raw_value if raw_value is not None else float(changes.iloc[-1]),
        transformed_value=float(changes.iloc[-1]),
        series_override=changes,
    )


def _direct_observation(
    context: CalculationContext,
    value: float | None,
    evidence: list[SeriesEvidence],
    *,
    transformed: float | None,
    score: float | None,
) -> FeatureObservation:
    if value is None:
        return missing()
    confidences = [context.series_confidence(item)[0] for item in evidence if len(item.values)]
    flags = {flag for item in evidence for flag in context.series_confidence(item)[1]}
    sources = {source for item in evidence for source in item.sources}
    return FeatureObservation(
        raw_value=value,
        transformed_value=transformed,
        feature_score=score,
        confidence=min(confidences) if confidences else 0.0,
        coverage=len(confidences) / len(evidence),
        quality_flags=tuple(sorted(flags)),
        source_refs=tuple(sorted(sources)),
    )


def _derived_netflow(inflow: SeriesEvidence, outflow: SeriesEvidence) -> SeriesEvidence:
    joined = pd.concat(
        [inflow.values.rename("inflow"), outflow.values.rename("outflow")], axis=1
    ).dropna()
    values = joined["inflow"] - joined["outflow"] if not joined.empty else pd.Series(dtype=float)
    timestamps = [
        value
        for value in (inflow.latest_available_at, outflow.latest_available_at)
        if value is not None
    ]
    return SeriesEvidence(
        values=values,
        sources=tuple(sorted(set(inflow.sources + outflow.sources))),
        latest_available_at=max(timestamps) if timestamps else None,
        availability_assumed=inflow.availability_assumed or outflow.availability_assumed,
        backfilled_ratio=max(inflow.backfilled_ratio, outflow.backfilled_ratio),
        anomaly_ratio=max(inflow.anomaly_ratio, outflow.anomaly_ratio),
    )


def _flow_streaks(
    context: CalculationContext,
    netflow: SeriesEvidence,
) -> tuple[FeatureObservation, FeatureObservation]:
    if netflow.values.empty:
        return missing(), missing()
    streak, cumulative = signed_streak(netflow.values)
    confidence, flags = context.series_confidence(netflow)
    common = {
        "confidence": confidence,
        "coverage": min(1.0, len(netflow.values) / 30.0),
        "quality_flags": flags,
        "source_refs": netflow.sources,
    }
    inflow = FeatureObservation(
        raw_value={"days": max(streak, 0), "cumulative": cumulative if streak > 0 else 0.0},
        feature_score=min(100.0, max(streak, 0) / 14.0 * 100.0),
        **common,
    )
    outflow = FeatureObservation(
        raw_value={"days": max(-streak, 0), "cumulative": -cumulative if streak < 0 else 0.0},
        feature_score=min(100.0, max(-streak, 0) / 14.0 * 100.0),
        **common,
    )
    return inflow, outflow


def _difference(series: pd.Series, periods: int) -> float | None:
    if len(series) <= periods:
        return None
    return float(series.iloc[-1] - series.iloc[-periods - 1])


def _direction_to_pressure(score: float | None) -> float | None:
    return float(np.clip((score + 100.0) / 2.0, 0.0, 100.0)) if score is not None else None
