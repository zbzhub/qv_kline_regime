from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .adapters import DataBundle
from .config import FeatureConfig


@dataclass(frozen=True)
class SeriesEvidence:
    values: pd.Series
    sources: tuple[str, ...]
    latest_available_at: pd.Timestamp | None
    availability_assumed: bool
    backfilled_ratio: float
    anomaly_ratio: float


class CalculationContext:
    def __init__(
        self,
        bundle: DataBundle,
        as_of_time: pd.Timestamp,
        config: FeatureConfig,
    ):
        self.as_of_time = _utc(as_of_time)
        self.config = config
        self.scope = config.engine.scope.upper()
        self.bundle = bundle.point_in_time(self.as_of_time)

    def metric_series(
        self,
        metric: str,
        *,
        aggregation: str = "median",
        include_dimensions: bool = False,
    ) -> SeriesEvidence:
        frame = self.bundle.series
        if frame.empty:
            return _empty_evidence()
        selected = frame.loc[
            frame["metric"].eq(metric) & frame["scope"].isin({self.scope, "GLOBAL", "MACRO"})
        ].copy()
        if not include_dimensions:
            scalar = selected["dimension_value"].fillna("").astype(str).eq("")
            if scalar.any():
                selected = selected.loc[scalar]
        if selected.empty:
            return _empty_evidence()

        selected["day"] = selected["observed_at"].dt.floor("D")
        latest_per_source = (
            selected.sort_values(["observed_at", "available_at"], kind="stable")
            .groupby(
                ["day", "source", "dimension_type", "dimension_value"],
                dropna=False,
                sort=True,
            )
            .tail(1)
        )
        group = latest_per_source.groupby("day", sort=True)["value"]
        if aggregation == "sum":
            values = group.sum(min_count=1)
        elif aggregation == "mean":
            values = group.mean()
        elif aggregation == "last":
            values = group.last()
        else:
            values = group.median()
        values.index = pd.DatetimeIndex(values.index)
        return SeriesEvidence(
            values=values.astype(float).sort_index(),
            sources=tuple(sorted(selected["source"].dropna().astype(str).unique())),
            latest_available_at=selected["available_at"].max(),
            availability_assumed=bool(selected["availability_assumed"].astype(bool).any()),
            backfilled_ratio=float(selected["is_backfilled"].astype(bool).mean()),
            anomaly_ratio=float(selected["anomaly_flag"].astype(bool).mean()),
        )

    def cross_section(self, metric: str) -> pd.DataFrame:
        frame = self.bundle.series
        if frame.empty:
            return frame.copy()
        selected = frame.loc[
            frame["metric"].eq(metric) & frame["scope"].isin({self.scope, "GLOBAL", "MACRO"})
        ].copy()
        if selected.empty:
            return selected
        latest_day = selected["observed_at"].dt.floor("D").max()
        selected = selected.loc[selected["observed_at"].dt.floor("D").eq(latest_day)]
        selected = selected.sort_values("available_at", kind="stable").drop_duplicates(
            ["source", "dimension_type", "dimension_value"], keep="last"
        )
        return selected.reset_index(drop=True)

    def latest_holder_snapshot(self, *, days_ago: int = 0) -> pd.DataFrame:
        frame = self.bundle.holders
        if frame.empty:
            return frame.copy()
        selected = frame.loc[frame["scope"].eq(self.scope)].copy()
        if selected.empty:
            return selected
        target = self.as_of_time.floor("D") - pd.Timedelta(days=days_ago)
        eligible = selected.loc[selected["observed_at"].dt.floor("D") <= target]
        if eligible.empty:
            return eligible
        latest_day = eligible["observed_at"].dt.floor("D").max()
        return eligible.loc[eligible["observed_at"].dt.floor("D").eq(latest_day)].copy()

    def latest_holder_relations(self, *, lookback_days: int = 7) -> pd.DataFrame:
        frame = self.bundle.holder_relations
        if frame.empty:
            return frame.copy()
        start = self.as_of_time - pd.Timedelta(days=lookback_days)
        return frame.loc[frame["scope"].eq(self.scope) & frame["observed_at"].ge(start)].copy()

    def prediction_frame(self) -> pd.DataFrame:
        frame = self.bundle.predictions
        if frame.empty:
            return frame.copy()
        return frame.loc[frame["scope"].eq(self.scope)].copy()

    def macro_frame(self) -> pd.DataFrame:
        return self.bundle.macro_events.copy()

    def series_confidence(self, evidence: SeriesEvidence) -> tuple[float, tuple[str, ...]]:
        flags: list[str] = []
        length = len(evidence.values)
        confidence = min(1.0, length / max(self.config.engine.min_history, 1))
        if length == 0:
            return 0.0, ("MISSING_INPUT",)
        if length < self.config.engine.min_history:
            flags.append("INSUFFICIENT_HISTORY")
        if evidence.availability_assumed:
            flags.append("ASSUMED_AVAILABILITY_TIME")
            confidence *= 0.90
        if evidence.backfilled_ratio > 0:
            flags.append("BACKFILLED_INPUT")
            confidence *= max(0.6, 1.0 - evidence.backfilled_ratio)
        if evidence.anomaly_ratio > 0:
            flags.append("ANOMALOUS_INPUT")
            confidence *= max(0.5, 1.0 - evidence.anomaly_ratio)
        if evidence.latest_available_at is not None:
            age_hours = max(
                0.0,
                (self.as_of_time - evidence.latest_available_at).total_seconds() / 3600.0,
            )
            if age_hours > self.config.quality.freshness_sla_hours:
                flags.append("STALE_VALUE")
                confidence *= max(
                    0.25,
                    self.config.quality.freshness_sla_hours / max(age_hours, 1.0),
                )
        return float(np.clip(confidence, 0.0, 1.0)), tuple(sorted(set(flags)))

    def source_refs(self, *evidence: SeriesEvidence) -> tuple[str, ...]:
        sources = {source for item in evidence for source in item.sources}
        return tuple(sorted(sources))

    def input_quality_rows(self) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for name in ("series", "holders", "holder_relations", "predictions", "macro_events"):
            frame = getattr(self.bundle, name)
            if frame.empty:
                continue
            selected = frame[["available_at", "source", "is_backfilled", "anomaly_flag"]].copy()
            selected["input_table"] = name
            frames.append(selected)
        if not frames:
            return pd.DataFrame(
                columns=["available_at", "source", "is_backfilled", "anomaly_flag", "input_table"]
            )
        return pd.concat(frames, ignore_index=True)

    def group_quality(
        self, *frames: pd.DataFrame
    ) -> tuple[float, tuple[str, ...], tuple[str, ...]]:
        non_empty = [frame for frame in frames if not frame.empty]
        if not non_empty:
            return 0.0, ("MISSING_INPUT",), ()
        joined = pd.concat(non_empty, ignore_index=True)
        flags: list[str] = []
        confidence = 1.0
        if (
            joined.get("availability_assumed", pd.Series(False, index=joined.index))
            .astype(bool)
            .any()
        ):
            flags.append("ASSUMED_AVAILABILITY_TIME")
            confidence *= 0.90
        backfilled = float(joined["is_backfilled"].astype(bool).mean())
        anomaly = float(joined["anomaly_flag"].astype(bool).mean())
        if backfilled > 0:
            flags.append("BACKFILLED_INPUT")
            confidence *= max(0.6, 1.0 - backfilled)
        if anomaly > 0:
            flags.append("ANOMALOUS_INPUT")
            confidence *= max(0.5, 1.0 - anomaly)
        sources = tuple(sorted(joined["source"].dropna().astype(str).unique()))
        return float(np.clip(confidence, 0.0, 1.0)), tuple(sorted(set(flags))), sources

    def available_input_names(self) -> tuple[str, ...]:
        names: set[str] = set()
        if not self.bundle.series.empty:
            names.update(self.bundle.series["metric"].astype(str).unique())
        if not self.bundle.holders.empty:
            names.add("holders")
        if not self.bundle.holder_relations.empty:
            names.add("holder_relations")
        if not self.bundle.predictions.empty:
            names.add("prediction_markets")
        if not self.bundle.macro_events.empty:
            names.add("macro_events")
        return tuple(sorted(names))

    def latest_data_cutoff(self) -> pd.Timestamp:
        timestamps: list[pd.Timestamp] = []
        for name in ("series", "holders", "holder_relations", "predictions", "macro_events"):
            frame = getattr(self.bundle, name)
            if not frame.empty:
                timestamps.append(frame["available_at"].max())
        return max(timestamps) if timestamps else self.as_of_time


def _empty_evidence() -> SeriesEvidence:
    return SeriesEvidence(
        values=pd.Series(dtype=float),
        sources=(),
        latest_available_at=None,
        availability_assumed=False,
        backfilled_ratio=0.0,
        anomaly_ratio=0.0,
    )


def _utc(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
