from __future__ import annotations

import numpy as np
import pandas as pd

from ..context import CalculationContext, SeriesEvidence
from ..formulas import directional_score, log_change, robust_z, signed_streak
from ..models import FeatureObservation
from .base import composite_observation, missing


def calculate_cross_asset(context: CalculationContext) -> dict[str, FeatureObservation]:
    output: dict[str, FeatureObservation] = {}
    us2y = context.metric_series("us2y")
    us10y = context.metric_series("us10y")
    real_yield = context.metric_series("real_yield")
    output["SX01"] = _rate_change(context, us2y)
    output["SX02"] = _rate_change(context, us10y)
    output["SX03"] = _rate_change(context, real_yield)

    curve = _curve_evidence(us10y, us2y)
    output["SX04"] = _level_observation(context, curve)
    output["SX05"] = _rate_change(context, curve, periods=(1, 30))
    output["SX06"] = _inversion_duration(context, curve)

    rate_components = {
        "us2y": _pressure(output["SX01"].feature_score),
        "us10y": _pressure(output["SX02"].feature_score),
        "real_yield": _pressure(output["SX03"].feature_score),
        "curve": _pressure(
            -output["SX05"].feature_score if output["SX05"].feature_score is not None else None
        ),
    }
    output["SX07"] = composite_observation(
        rate_components,
        context.config.weight_group("rate_pressure"),
        lower=0.0,
        upper=100.0,
        inputs=[output[code] for code in ("SX01", "SX02", "SX03", "SX05")],
    )

    fx_specs = {
        "SX08": ("dxy", 1.0),
        "SX09": ("eurusd", 1.0),
        "SX10": ("usdjpy", 1.0),
        "SX11": ("usdcnh", 1.0),
    }
    fx_evidence: dict[str, SeriesEvidence] = {}
    for code, (metric, direction) in fx_specs.items():
        evidence = context.metric_series(metric)
        fx_evidence[code] = evidence
        output[code] = _return_change(context, evidence, direction=direction)

    usd_directions = {
        "SX08": 1.0,
        "SX09": -1.0,
        "SX10": 1.0,
        "SX11": 1.0,
    }
    latest_usd_moves = [
        usd_directions[code] * log_change(fx_evidence[code].values, 1)
        for code in fx_specs
        if log_change(fx_evidence[code].values, 1) is not None
    ]
    breadth = (
        sum(move > 0 for move in latest_usd_moves) / len(latest_usd_moves)
        if latest_usd_moves
        else None
    )
    output["SX12"] = _direct_feature(
        [output[code] for code in fx_specs],
        raw=breadth,
        score=breadth * 100.0 if breadth is not None else None,
    )
    fx_extremes = [
        abs(usd_directions[code] * output[code].feature_score)
        for code in fx_specs
        if output[code].feature_score is not None
    ]
    dxy_pressure = _pressure(output["SX08"].feature_score)
    usd_components = {
        "dxy": dxy_pressure,
        "breadth": breadth * 100.0 if breadth is not None else None,
        "fx_extreme": max(fx_extremes) if fx_extremes else None,
    }
    output["SX13"] = composite_observation(
        usd_components,
        context.config.weight_group("usd_pressure"),
        lower=0.0,
        upper=100.0,
        inputs=[output[code] for code in ("SX08", "SX09", "SX10", "SX11", "SX12")],
    )

    commodity_specs = {
        "SX14": "wti",
        "SX15": "brent",
        "SX16": "gold",
        "SX17": "copper",
    }
    commodity_evidence: dict[str, SeriesEvidence] = {}
    for code, metric in commodity_specs.items():
        evidence = context.metric_series(metric)
        commodity_evidence[code] = evidence
        output[code] = _return_change(context, evidence)
    output["SX18"] = _oil_spread(context, commodity_evidence["SX14"], commodity_evidence["SX15"])

    commodity_components = {
        "wti": output["SX14"].feature_score,
        "brent": output["SX15"].feature_score,
        "gold": output["SX16"].feature_score,
        "copper": output["SX17"].feature_score,
    }
    output["SX19"] = composite_observation(
        commodity_components,
        context.config.weight_group("commodity_cycle"),
        inputs=[output[code] for code in commodity_specs],
    )

    risk_components = {
        "rate_pressure": output["SX07"].feature_score,
        "usd_pressure": output["SX13"].feature_score,
        "commodity_cycle": output["SX19"].feature_score,
        "gold": output["SX16"].feature_score,
    }
    output["SX20"] = composite_observation(
        risk_components,
        context.config.weight_group("external_risk_appetite"),
        inputs=[output[code] for code in ("SX07", "SX13", "SX16", "SX19")],
    )
    signals = [
        -output["SX07"].feature_score if output["SX07"].feature_score is not None else None,
        -output["SX13"].feature_score if output["SX13"].feature_score is not None else None,
        output["SX19"].feature_score,
        output["SX20"].feature_score,
    ]
    output["SX21"] = _conflict_feature(
        [output[code] for code in ("SX07", "SX13", "SX19", "SX20")], signals
    )
    return output


def _rate_change(
    context: CalculationContext,
    evidence: SeriesEvidence,
    periods: tuple[int, ...] = (1, 7, 30),
) -> FeatureObservation:
    if len(evidence.values) <= min(periods):
        return missing("INSUFFICIENT_HISTORY")
    changes = evidence.values.diff().dropna() * 100.0
    current = {
        f"change_{period}d_bp": _rate_difference(evidence.values, period) for period in periods
    }
    z_score = robust_z(
        changes,
        context.config.engine.baseline_window,
        context.config.engine.min_history,
    )
    confidence, flags = context.series_confidence(evidence)
    return FeatureObservation(
        raw_value=current,
        transformed_value=current.get("change_1d_bp") or next(iter(current.values())),
        z_score=z_score,
        feature_score=directional_score(z_score, scale=context.config.engine.z_scale),
        confidence=confidence,
        coverage=min(1.0, len(changes) / context.config.engine.min_history),
        quality_flags=flags,
        source_refs=evidence.sources,
    )


def _return_change(
    context: CalculationContext,
    evidence: SeriesEvidence,
    *,
    direction: float = 1.0,
) -> FeatureObservation:
    if len(evidence.values) <= 1:
        return missing("INSUFFICIENT_HISTORY")
    returns = (
        np.log(evidence.values / evidence.values.shift(1))
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    current = {f"return_{period}d": log_change(evidence.values, period) for period in (1, 7, 30)}
    z_score = robust_z(
        returns,
        context.config.engine.baseline_window,
        context.config.engine.min_history,
    )
    confidence, flags = context.series_confidence(evidence)
    return FeatureObservation(
        raw_value=current,
        transformed_value=current["return_1d"],
        z_score=z_score,
        feature_score=directional_score(
            z_score,
            direction=direction,
            scale=context.config.engine.z_scale,
        ),
        confidence=confidence,
        coverage=min(1.0, len(returns) / context.config.engine.min_history),
        quality_flags=flags,
        source_refs=evidence.sources,
    )


def _curve_evidence(us10y: SeriesEvidence, us2y: SeriesEvidence) -> SeriesEvidence:
    joined = pd.concat([us10y.values.rename("us10y"), us2y.values.rename("us2y")], axis=1).dropna()
    values = (
        (joined["us10y"] - joined["us2y"]) * 100.0 if not joined.empty else pd.Series(dtype=float)
    )
    timestamps = [
        value
        for value in (us10y.latest_available_at, us2y.latest_available_at)
        if value is not None
    ]
    return SeriesEvidence(
        values=values,
        sources=tuple(sorted(set(us10y.sources + us2y.sources))),
        latest_available_at=max(timestamps) if timestamps else None,
        availability_assumed=us10y.availability_assumed or us2y.availability_assumed,
        backfilled_ratio=max(us10y.backfilled_ratio, us2y.backfilled_ratio),
        anomaly_ratio=max(us10y.anomaly_ratio, us2y.anomaly_ratio),
    )


def _level_observation(
    context: CalculationContext,
    evidence: SeriesEvidence,
) -> FeatureObservation:
    if evidence.values.empty:
        return missing()
    z_score = robust_z(
        evidence.values,
        context.config.engine.baseline_window,
        context.config.engine.min_history,
    )
    confidence, flags = context.series_confidence(evidence)
    return FeatureObservation(
        raw_value=float(evidence.values.iloc[-1]),
        transformed_value=float(evidence.values.iloc[-1]),
        z_score=z_score,
        feature_score=directional_score(z_score, scale=context.config.engine.z_scale),
        confidence=confidence,
        coverage=min(1.0, len(evidence.values) / context.config.engine.min_history),
        quality_flags=flags,
        source_refs=evidence.sources,
    )


def _inversion_duration(
    context: CalculationContext,
    curve: SeriesEvidence,
) -> FeatureObservation:
    if curve.values.empty:
        return missing()
    streak, _ = signed_streak(curve.values)
    inversion_days = max(-streak, 0)
    confidence, flags = context.series_confidence(curve)
    return FeatureObservation(
        raw_value=inversion_days,
        transformed_value=inversion_days,
        feature_score=min(100.0, inversion_days / 90.0 * 100.0),
        confidence=confidence,
        coverage=min(1.0, len(curve.values) / 90.0),
        quality_flags=flags,
        source_refs=curve.sources,
    )


def _oil_spread(
    context: CalculationContext,
    wti: SeriesEvidence,
    brent: SeriesEvidence,
) -> FeatureObservation:
    joined = pd.concat([wti.values.rename("wti"), brent.values.rename("brent")], axis=1).dropna()
    if joined.empty:
        return missing()
    spread = joined["wti"] - joined["brent"]
    current = float(spread.iloc[-1])
    change_30d = float(spread.iloc[-1] - spread.iloc[-31]) if len(spread) > 30 else None
    confidence_flags = [context.series_confidence(item) for item in (wti, brent)]
    return FeatureObservation(
        raw_value={"spread": current, "change_30d": change_30d},
        transformed_value=change_30d,
        z_score=robust_z(
            spread,
            context.config.engine.baseline_window,
            context.config.engine.min_history,
        ),
        confidence=min(item[0] for item in confidence_flags),
        coverage=min(1.0, len(spread) / context.config.engine.min_history),
        quality_flags=tuple(sorted({flag for _, flags in confidence_flags for flag in flags})),
        source_refs=tuple(sorted(set(wti.sources + brent.sources))),
    )


def _direct_feature(
    inputs: list[FeatureObservation],
    *,
    raw: float | None,
    score: float | None,
) -> FeatureObservation:
    valid = [item for item in inputs if item.raw_value is not None]
    if raw is None:
        return missing()
    return FeatureObservation(
        raw_value=raw,
        transformed_value=raw,
        feature_score=score,
        confidence=float(np.mean([item.confidence for item in valid])) if valid else 0.0,
        coverage=len(valid) / len(inputs),
        quality_flags=tuple(sorted({flag for item in valid for flag in item.quality_flags})),
        source_refs=tuple(sorted({source for item in valid for source in item.source_refs})),
    )


def _conflict_feature(
    inputs: list[FeatureObservation],
    signals: list[float | None],
) -> FeatureObservation:
    valid = np.array([float(value) for value in signals if value is not None], dtype=float)
    if len(valid) < 2:
        return missing("MISSING_COMPONENTS")
    denominator = float(np.abs(valid).sum())
    conflict = (
        0.0 if denominator <= 1e-12 else 100.0 * (1.0 - abs(float(valid.sum())) / denominator)
    )
    used = [item for item in inputs if item.feature_score is not None]
    return FeatureObservation(
        raw_value={"signals": valid.tolist()},
        transformed_value=conflict,
        feature_score=float(np.clip(conflict, 0.0, 100.0)),
        confidence=float(np.mean([item.confidence for item in used])) if used else 0.0,
        coverage=len(valid) / len(signals),
        quality_flags=tuple(sorted({flag for item in used for flag in item.quality_flags})),
        source_refs=tuple(sorted({source for item in used for source in item.source_refs})),
    )


def _rate_difference(series: pd.Series, periods: int) -> float | None:
    if len(series) <= periods:
        return None
    return float((series.iloc[-1] - series.iloc[-periods - 1]) * 100.0)


def _pressure(score: float | None) -> float | None:
    return float(np.clip((score + 100.0) / 2.0, 0.0, 100.0)) if score is not None else None
