from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..context import CalculationContext
from ..formulas import (
    directional_score,
    hhi,
    historical_percentile,
    pct_change,
    positive_breadth,
    risk_score,
    robust_z,
    signed_streak,
)
from ..models import FeatureObservation
from .base import composite_observation, frame_observation, missing, series_observation


def calculate_derivatives(context: CalculationContext) -> dict[str, FeatureObservation]:
    output: dict[str, FeatureObservation] = {}
    oi = context.metric_series("total_oi_value")
    funding = context.metric_series("funding_rate")
    long_short = context.metric_series("long_short_ratio")
    top_trader = context.metric_series("top_trader_ratio")

    output["SD01"] = series_observation(context, oi, score_mode="percentile")
    output["SD02"] = _change_observation(context, oi, periods=1)
    output["SD03"] = _change_observation(context, oi, periods=7)
    oi_delta = oi.values.diff().dropna()
    output["SD04"] = series_observation(
        context,
        oi,
        score_mode="risk",
        raw_value=float(oi_delta.iloc[-1]) if len(oi_delta) else None,
        transformed_value=robust_z(
            oi_delta,
            context.config.engine.baseline_window,
            context.config.engine.min_history,
        ),
        series_override=oi_delta,
    )

    oi_exchange = _cross_section(context, "oi_by_exchange", "total_oi_value")
    output["SD05"], output["SD06"] = _shares_and_hhi(context, oi_exchange)
    oi_breadth = context.cross_section("oi_change_by_symbol")
    breadth = positive_breadth(oi_breadth["value"]) if not oi_breadth.empty else None
    output["SD07"] = (
        frame_observation(
            context,
            oi_breadth,
            raw_value=breadth,
            feature_score=(breadth * 200.0 - 100.0) if breadth is not None else None,
        )
        if not oi_breadth.empty
        else missing()
    )
    ranking = context.cross_section("oi_change_ranking")
    output["SD08"] = _map_observation(context, ranking)
    heatmap = context.cross_section("oi_heatmap")
    heatmap_hhi = hhi(heatmap["value"]) if not heatmap.empty else None
    output["SD09"] = (
        frame_observation(
            context,
            heatmap,
            raw_value=heatmap_hhi,
            feature_score=heatmap_hhi * 100.0 if heatmap_hhi is not None else None,
        )
        if not heatmap.empty
        else missing()
    )

    output["SD10"] = series_observation(
        context,
        funding,
        score_mode="directional",
        components={
            "daily_mean": funding.values.tail(1).mean() if len(funding.values) else None,
            "weekly_mean": funding.values.tail(7).mean() if len(funding.values) else None,
        },
    )
    funding_z = robust_z(
        funding.values,
        context.config.engine.baseline_window,
        context.config.engine.min_history,
    )
    funding_confidence, funding_flags = context.series_confidence(funding)
    output["SD11"] = (
        FeatureObservation(
            raw_value=funding.values.iloc[-1] if len(funding.values) else None,
            transformed_value=funding_z,
            z_score=funding_z,
            percentile=historical_percentile(
                funding.values,
                context.config.engine.baseline_window,
                context.config.engine.min_history,
            ),
            feature_score=directional_score(funding_z, scale=context.config.engine.z_scale),
            confidence=funding_confidence,
            coverage=min(1.0, len(funding.values) / context.config.engine.min_history),
            quality_flags=funding_flags,
            source_refs=funding.sources,
        )
        if len(funding.values)
        else missing()
    )

    if len(funding.values):
        streak, cumulative = signed_streak(funding.values)
        output["SD12"] = FeatureObservation(
            raw_value={"signed_periods": streak, "cumulative_funding": cumulative},
            transformed_value=cumulative,
            feature_score=float(np.clip(streak / 14.0 * 100.0, -100.0, 100.0)),
            confidence=funding_confidence,
            coverage=min(1.0, len(funding.values) / 14.0),
            quality_flags=funding_flags,
            source_refs=funding.sources,
        )
    else:
        output["SD12"] = missing()

    funding_exchange = _cross_section(context, "funding_by_exchange", "funding_rate")
    if not funding_exchange.empty:
        values = funding_exchange["value"].astype(float)
        output["SD13"] = frame_observation(
            context,
            funding_exchange,
            raw_value={
                "range": float(values.max() - values.min()),
                "standard_deviation": float(values.std(ddof=0)),
            },
            feature_score=min(100.0, abs(float(values.std(ddof=0))) * 100_000.0),
        )
    else:
        output["SD13"] = missing()

    output["SD14"] = series_observation(context, long_short)
    output["SD15"] = series_observation(context, top_trader)
    market_score = output["SD14"].feature_score
    trader_score = output["SD15"].feature_score
    divergence = (
        float(np.clip(trader_score - market_score, -200.0, 200.0))
        if trader_score is not None and market_score is not None
        else None
    )
    output["SD16"] = (
        FeatureObservation(
            raw_value={"top_trader_score": trader_score, "market_score": market_score},
            transformed_value=divergence,
            feature_score=divergence,
            confidence=min(output["SD14"].confidence, output["SD15"].confidence),
            coverage=float(market_score is not None and trader_score is not None),
            quality_flags=tuple(
                sorted(set(output["SD14"].quality_flags + output["SD15"].quality_flags))
            ),
            source_refs=tuple(sorted(set(long_short.sources + top_trader.sources))),
        )
        if divergence is not None
        else missing()
    )

    oi_change = pct_change(oi.values, 1)
    quadrant = _oi_funding_quadrant(oi_change, funding_z)
    output["SD17"] = (
        FeatureObservation(
            raw_value=quadrant,
            transformed_value={"oi_change_1d": oi_change, "funding_z": funding_z},
            confidence=min(output["SD02"].confidence, output["SD11"].confidence),
            coverage=float(oi_change is not None and funding_z is not None),
            quality_flags=tuple(
                sorted(set(output["SD02"].quality_flags + output["SD11"].quality_flags))
            ),
            source_refs=tuple(sorted(set(oi.sources + funding.sources))),
        )
        if quadrant
        else missing()
    )

    oi_score = output["SD02"].feature_score
    funding_score = output["SD11"].feature_score
    interaction = None
    if oi_change is not None and funding_score is not None and oi_score is not None:
        sign = math.copysign(1.0, funding_score) if funding_score != 0 else 0.0
        interaction = sign * abs(oi_score) * (1.0 if oi_change > 0 else -0.5)
    crowding_components = {
        "funding_extreme": funding_score,
        "oi_funding_interaction": interaction,
        "trader_divergence": divergence / 2.0 if divergence is not None else None,
    }
    output["SD18"] = composite_observation(
        crowding_components,
        context.config.weight_group("derivative_crowding"),
        inputs=[output["SD02"], output["SD11"], output["SD16"]],
    )

    fragility_components = {
        "oi_extreme": risk_score(output["SD01"].z_score, z_cap=context.config.engine.z_cap),
        "funding_extreme": risk_score(funding_z, z_cap=context.config.engine.z_cap),
        "exchange_concentration": (
            output["SD06"].raw_value * 100.0
            if isinstance(output["SD06"].raw_value, (int, float))
            else None
        ),
    }
    output["SD19"] = composite_observation(
        fragility_components,
        context.config.weight_group("derivative_fragility"),
        lower=0.0,
        upper=100.0,
        inputs=[output["SD01"], output["SD06"], output["SD11"]],
    )
    return output


def _change_observation(
    context: CalculationContext,
    evidence,
    *,
    periods: int,
) -> FeatureObservation:
    if len(evidence.values) <= periods:
        return missing("INSUFFICIENT_HISTORY")
    changes = evidence.values.pct_change(periods=periods, fill_method=None).dropna()
    return series_observation(
        context,
        evidence,
        raw_value=float(changes.iloc[-1]) if len(changes) else None,
        transformed_value=float(changes.iloc[-1]) if len(changes) else None,
        series_override=changes,
    )


def _cross_section(context: CalculationContext, primary: str, fallback: str) -> pd.DataFrame:
    frame = context.cross_section(primary)
    if not frame.empty:
        return frame
    fallback_frame = context.cross_section(fallback)
    if fallback_frame.empty:
        return fallback_frame
    return fallback_frame.loc[fallback_frame["dimension_value"].astype(str).ne("")].copy()


def _shares_and_hhi(
    context: CalculationContext,
    frame: pd.DataFrame,
) -> tuple[FeatureObservation, FeatureObservation]:
    if frame.empty:
        return missing(), missing()
    grouped = frame.groupby("dimension_value", dropna=False)["value"].sum()
    total = float(grouped.sum())
    if total <= 0:
        return missing("INVALID_DENOMINATOR"), missing("INVALID_DENOMINATOR")
    shares = (grouped / total).sort_values(ascending=False)
    concentration = hhi(grouped)
    shares_obs = frame_observation(context, frame, raw_value=shares.to_dict())
    hhi_obs = frame_observation(
        context,
        frame,
        raw_value=concentration,
        feature_score=concentration * 100.0 if concentration is not None else None,
    )
    return shares_obs, hhi_obs


def _map_observation(context: CalculationContext, frame: pd.DataFrame) -> FeatureObservation:
    if frame.empty:
        return missing()
    values = frame.groupby("dimension_value", dropna=False)["value"].last().to_dict()
    mean_absolute = float(np.mean(np.abs(list(values.values())))) if values else None
    return frame_observation(
        context,
        frame,
        raw_value=values,
        transformed_value=mean_absolute,
    )


def _oi_funding_quadrant(oi_change: float | None, funding_z: float | None) -> str | None:
    if oi_change is None or funding_z is None:
        return None
    if oi_change >= 0 and funding_z >= 0:
        return "OI_UP_FUNDING_POSITIVE"
    if oi_change >= 0 and funding_z < 0:
        return "OI_UP_FUNDING_NEGATIVE"
    if oi_change < 0 and funding_z >= 0:
        return "DELEVERAGING_LONG"
    return "DELEVERAGING_SHORT"
