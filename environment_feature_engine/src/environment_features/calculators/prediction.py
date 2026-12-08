from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..context import CalculationContext, SeriesEvidence
from ..formulas import difference, normalized_entropy, rolling_std
from ..models import FeatureObservation
from .base import frame_observation, missing, series_observation


def calculate_prediction(context: CalculationContext) -> dict[str, FeatureObservation]:
    output: dict[str, FeatureObservation] = {}
    frame = context.prediction_frame()
    if frame.empty:
        return {f"SP{index:02d}": missing() for index in range(1, 12)}

    latest = _latest_rows(frame)
    active = latest.loc[latest["active"]]
    if active.empty:
        active = latest
    primary = _primary_outcomes(active)
    if primary.empty:
        return {f"SP{index:02d}": missing() for index in range(1, 12)}

    weights = _market_weights(primary)
    probability_map = dict(zip(primary["market_id"], primary["probability"], strict=True))
    aggregate_probability = _weighted_mean(primary["probability"], weights)
    output["SP01"] = frame_observation(
        context,
        active,
        raw_value=probability_map,
        transformed_value=aggregate_probability,
    )

    daily = _daily_aggregate(frame)
    probability_evidence = _evidence_from_series(context, frame, daily["probability"])
    output["SP02"] = _probability_change(context, probability_evidence, 1)
    output["SP03"] = _probability_change(context, probability_evidence, 7)
    probability_delta = daily["probability"].diff().dropna()
    acceleration = difference(probability_delta, 1)
    output["SP04"] = (
        series_observation(
            context,
            probability_evidence,
            raw_value=acceleration,
            transformed_value=acceleration,
            series_override=probability_delta.diff().dropna(),
        )
        if acceleration is not None
        else missing("INSUFFICIENT_HISTORY")
    )

    volatility_7d = rolling_std(daily["probability"], 7)
    volatility_30d = rolling_std(daily["probability"], 30)
    output["SP05"] = frame_observation(
        context,
        frame,
        raw_value={"std_7d": volatility_7d, "std_30d": volatility_30d},
        transformed_value=volatility_30d,
        feature_score=min(100.0, volatility_30d * 1000.0) if volatility_30d is not None else None,
        coverage=min(1.0, len(daily) / 30.0),
    )

    uncertainties = 4.0 * primary["probability"] * (1.0 - primary["probability"]) * 100.0
    uncertainty = _weighted_mean(uncertainties, weights)
    output["SP06"] = frame_observation(
        context,
        active,
        raw_value=dict(zip(primary["market_id"], uncertainties, strict=True)),
        transformed_value=uncertainty,
        feature_score=uncertainty,
    )

    entropies: dict[str, float] = {}
    for market_id, rows in active.groupby("market_id", sort=False):
        entropy = normalized_entropy(rows["probability"])
        if entropy is not None:
            entropies[str(market_id)] = entropy
    entropy_score = _weighted_market_dict(entropies, primary, weights)
    output["SP07"] = (
        frame_observation(
            context,
            active,
            raw_value=entropies,
            transformed_value=entropy_score,
            feature_score=entropy_score,
            coverage=len(entropies) / max(primary["market_id"].nunique(), 1),
        )
        if entropies
        else missing()
    )

    volume_evidence = _evidence_from_series(context, frame, daily["volume"])
    liquidity_evidence = _evidence_from_series(context, frame, daily["liquidity"])
    output["SP08"] = series_observation(context, volume_evidence, score_mode="percentile")
    output["SP09"] = series_observation(context, liquidity_evidence, score_mode="percentile")

    days_to_expiry = ((primary["end_date"] - context.as_of_time).dt.total_seconds() / 86400.0).clip(
        lower=0.0
    )
    expiry = _weighted_mean(days_to_expiry, weights) if days_to_expiry.notna().any() else None
    output["SP10"] = (
        frame_observation(
            context,
            primary,
            raw_value={
                "weighted_days": expiry,
                "nearest_days": float(days_to_expiry.min())
                if days_to_expiry.notna().any()
                else None,
            },
            transformed_value=expiry,
        )
        if expiry is not None
        else missing()
    )

    volume_percentile = output["SP08"].percentile
    liquidity_percentile = output["SP09"].percentile
    expiry_fit = _expiry_fit(expiry)
    active_ratio = float(latest["active"].mean()) if len(latest) else None
    components = {
        "volume": volume_percentile,
        "liquidity": liquidity_percentile,
        "time_to_expiry": expiry_fit,
        "active": active_ratio,
    }
    confidence, coverage = _weighted_ratio(
        components, context.config.weight_group("prediction_confidence")
    )
    quality_confidence, quality_flags, sources = context.group_quality(frame)
    output["SP11"] = (
        FeatureObservation(
            raw_value=components,
            transformed_value=confidence,
            feature_score=confidence,
            confidence=quality_confidence * coverage,
            coverage=coverage,
            quality_flags=quality_flags
            + (("PARTIAL_COMPONENT_COVERAGE",) if coverage < 1.0 else ()),
            source_refs=sources,
            components=components,
        )
        if confidence is not None
        else missing()
    )
    return output


def _latest_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.sort_values(["observed_at", "available_at"], kind="stable")
        .groupby(["market_id", "outcome"], sort=False, dropna=False)
        .tail(1)
        .reset_index(drop=True)
    )


def _primary_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for _, market in frame.groupby("market_id", sort=False):
        yes = market.loc[market["outcome"].astype(str).str.upper().isin({"YES", "Y", "TRUE"})]
        selected = yes.iloc[0] if not yes.empty else market.iloc[0]
        rows.append(selected)
    return (
        pd.DataFrame(rows).reset_index(drop=True) if rows else pd.DataFrame(columns=frame.columns)
    )


def _market_weights(frame: pd.DataFrame) -> pd.Series:
    volume = frame["volume"].fillna(0.0).clip(lower=0.0)
    liquidity = frame["liquidity"].fillna(0.0).clip(lower=0.0)
    raw = np.sqrt(volume + liquidity)
    return raw if raw.sum() > 0 else pd.Series(1.0, index=frame.index)


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float | None:
    valid = values.notna() & weights.notna() & weights.ge(0)
    if not valid.any() or weights.loc[valid].sum() <= 0:
        return None
    return float(
        np.average(values.loc[valid].astype(float), weights=weights.loc[valid].astype(float))
    )


def _daily_aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.copy()
    values["day"] = values["observed_at"].dt.floor("D")
    latest = (
        values.sort_values(["observed_at", "available_at"], kind="stable")
        .groupby(["day", "market_id", "outcome"], sort=True, dropna=False)
        .tail(1)
    )
    primary_rows: list[pd.DataFrame] = []
    for _, day in latest.groupby("day", sort=True):
        primary_rows.append(_primary_outcomes(day))
    primary = pd.concat(primary_rows, ignore_index=True)
    primary["day"] = primary["observed_at"].dt.floor("D")
    rows = []
    for day, group in primary.groupby("day", sort=True):
        weights = _market_weights(group)
        rows.append(
            {
                "day": day,
                "probability": _weighted_mean(group["probability"], weights),
                "volume": float(group["volume"].sum(min_count=1)),
                "liquidity": float(group["liquidity"].sum(min_count=1)),
            }
        )
    return pd.DataFrame(rows).set_index("day").sort_index()


def _evidence_from_series(
    context: CalculationContext,
    frame: pd.DataFrame,
    values: pd.Series,
) -> SeriesEvidence:
    return SeriesEvidence(
        values=values.dropna(),
        sources=tuple(sorted(frame["source"].dropna().astype(str).unique())),
        latest_available_at=frame["available_at"].max(),
        availability_assumed=bool(frame["availability_assumed"].astype(bool).any()),
        backfilled_ratio=float(frame["is_backfilled"].astype(bool).mean()),
        anomaly_ratio=float(frame["anomaly_flag"].astype(bool).mean()),
    )


def _probability_change(
    context: CalculationContext,
    evidence: SeriesEvidence,
    periods: int,
) -> FeatureObservation:
    if len(evidence.values) <= periods:
        return missing("INSUFFICIENT_HISTORY")
    changes = evidence.values.diff(periods=periods).dropna()
    return series_observation(
        context,
        evidence,
        raw_value=float(changes.iloc[-1]),
        transformed_value=float(changes.iloc[-1]),
        series_override=changes,
    )


def _weighted_market_dict(
    values: dict[str, float],
    primary: pd.DataFrame,
    weights: pd.Series,
) -> float | None:
    weight_map = dict(zip(primary["market_id"].astype(str), weights, strict=True))
    valid = [(value, weight_map.get(market, 0.0)) for market, value in values.items()]
    denominator = sum(weight for _, weight in valid)
    return sum(value * weight for value, weight in valid) / denominator if denominator > 0 else None


def _expiry_fit(days: float | None) -> float | None:
    if days is None or not math.isfinite(days):
        return None
    if 1 <= days <= 90:
        return 1.0
    if days < 1:
        return max(0.0, days)
    return max(0.0, 1.0 - (days - 90.0) / 275.0)


def _weighted_ratio(
    components: dict[str, float | None],
    weights: dict[str, float],
) -> tuple[float | None, float]:
    numerator = 0.0
    denominator = 0.0
    configured = sum(abs(weight) for weight in weights.values())
    for name, weight in weights.items():
        value = components.get(name)
        if value is None:
            continue
        numerator += float(value) * weight
        denominator += abs(weight)
    if denominator == 0:
        return None, 0.0
    return float(np.clip(numerator / denominator, 0.0, 1.0)), denominator / configured
