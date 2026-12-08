from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from ..context import CalculationContext
from ..models import FeatureObservation
from .base import composite_observation, frame_observation, missing


def calculate_holders(context: CalculationContext) -> dict[str, FeatureObservation]:
    output: dict[str, FeatureObservation] = {}
    current = context.latest_holder_snapshot()
    previous = context.latest_holder_snapshot(days_ago=7)
    relations = context.latest_holder_relations(lookback_days=7)
    if current.empty:
        return {f"SH{index:02d}": missing() for index in range(1, 16)}

    shares = current["percentage_supply"].dropna().astype(float).clip(lower=0.0)
    sorted_shares = shares.sort_values(ascending=False)
    top1 = float(sorted_shares.head(1).sum())
    top10 = float(sorted_shares.head(10).sum())
    top50 = float(sorted_shares.head(50).sum())
    holder_hhi = float((shares**2).sum())
    output["SH01"] = _share_observation(context, current, top1)
    output["SH02"] = _share_observation(context, current, top10)
    output["SH03"] = _share_observation(context, current, top50)
    output["SH04"] = _share_observation(context, current, holder_hhi)

    clustered = current.loc[current["cluster_id"].fillna("").astype(str).ne("")]
    if not clustered.empty:
        cluster_shares = clustered.groupby("cluster_id")["percentage_supply"].sum()
        cluster_top10 = float(cluster_shares.nlargest(10).sum())
        cluster_hhi = float((cluster_shares**2).sum())
        output["SH05"] = _share_observation(context, clustered, cluster_top10)
        output["SH06"] = _share_observation(context, clustered, cluster_hhi)
    else:
        output["SH05"] = missing()
        output["SH06"] = missing()

    total_share = float(shares.sum())
    cex_share = _node_share(current, "cex", total_share)
    contract_share = _node_share(current, "contract", total_share)
    output["SH07"] = _share_observation(context, current, cex_share)
    output["SH08"] = _share_observation(context, current, contract_share)

    if not previous.empty:
        previous_top10 = float(
            previous["percentage_supply"].dropna().astype(float).nlargest(10).sum()
        )
        weekly_change = top10 - previous_top10
        output["SH09"] = frame_observation(
            context,
            pd.concat([current, previous], ignore_index=True),
            raw_value=weekly_change,
            transformed_value=weekly_change,
            feature_score=float(np.clip(weekly_change * 1000.0, -100.0, 100.0)),
        )
        output["SH10"] = _rank_change(context, current, previous)
    else:
        output["SH09"] = missing("INSUFFICIENT_HISTORY")
        output["SH10"] = missing("INSUFFICIENT_HISTORY")

    to_cex, from_cex, centralization = _relation_metrics(relations)
    output["SH11"] = (
        _share_observation(context, relations, to_cex) if to_cex is not None else missing()
    )
    output["SH12"] = (
        _share_observation(context, relations, from_cex) if from_cex is not None else missing()
    )
    output["SH13"] = (
        _share_observation(context, relations, centralization)
        if centralization is not None
        else missing()
    )

    concentration_components = {
        "top10_share": top10 * 100.0,
        "holder_hhi": holder_hhi * 100.0,
        "cluster_top10_share": _score(output["SH05"]),
        "cluster_hhi": _score(output["SH06"]),
        "cex_flow": to_cex * 100.0 if to_cex is not None else None,
    }
    output["SH14"] = composite_observation(
        concentration_components,
        context.config.weight_group("holder_concentration"),
        lower=0.0,
        upper=100.0,
        inputs=[output["SH02"], output["SH04"], output["SH05"], output["SH06"], output["SH11"]],
    )
    risk = output["SH14"].feature_score
    output["SH15"] = (
        FeatureObservation(
            raw_value=risk,
            transformed_value=100.0 - risk if risk is not None else None,
            feature_score=100.0 - risk if risk is not None else None,
            confidence=output["SH14"].confidence,
            coverage=output["SH14"].coverage,
            quality_flags=output["SH14"].quality_flags,
            source_refs=output["SH14"].source_refs,
            components={"concentration_risk": risk},
        )
        if risk is not None
        else missing()
    )
    return output


def _share_observation(
    context: CalculationContext,
    frame: pd.DataFrame,
    value: float | None,
) -> FeatureObservation:
    if value is None or frame.empty:
        return missing()
    return frame_observation(
        context,
        frame,
        raw_value=value,
        transformed_value=value,
        feature_score=float(np.clip(value * 100.0, 0.0, 100.0)),
    )


def _node_share(frame: pd.DataFrame, node_type: str, total_share: float) -> float | None:
    if total_share <= 0:
        return None
    selected = frame["node_type"].fillna("").astype(str).str.lower().eq(node_type)
    return float(frame.loc[selected, "percentage_supply"].sum() / total_share)


def _rank_change(
    context: CalculationContext,
    current: pd.DataFrame,
    previous: pd.DataFrame,
) -> FeatureObservation:
    left = current[["holder_address", "rank"]].dropna().rename(columns={"rank": "current"})
    right = previous[["holder_address", "rank"]].dropna().rename(columns={"rank": "previous"})
    joined = left.merge(right, on="holder_address", how="inner")
    if joined.empty:
        return missing()
    joined["change"] = joined["current"] - joined["previous"]
    changes = dict(zip(joined["holder_address"], joined["change"], strict=True))
    return frame_observation(
        context,
        pd.concat([current, previous], ignore_index=True),
        raw_value=changes,
        transformed_value=float(joined["change"].abs().mean()),
        coverage=len(joined) / max(len(current), 1),
    )


def _relation_metrics(frame: pd.DataFrame) -> tuple[float | None, float | None, float | None]:
    if frame.empty:
        return None, None, None
    amounts = frame["transfer_amount"].fillna(0.0).astype(float).abs()
    total = float(amounts.sum())
    if total <= 0:
        return None, None, None
    to_cex = float(amounts.loc[frame["to_node_type"].eq("cex")].sum() / total)
    from_cex = float(amounts.loc[frame["from_node_type"].eq("cex")].sum() / total)

    node_weights: defaultdict[str, float] = defaultdict(float)
    for row in frame.itertuples(index=False):
        weight = abs(float(row.transfer_amount))
        node_weights[str(row.from_address)] += weight
        node_weights[str(row.to_address)] += weight
    weights = pd.Series(node_weights, dtype=float)
    centralization = float(weights.nlargest(10).sum() / weights.sum()) if len(weights) else None
    return to_cex, from_cex, centralization


def _score(observation: FeatureObservation) -> float | None:
    return observation.feature_score
