from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from .adapters import DataBundle
from .calculators import (
    calculate_cross_asset,
    calculate_derivatives,
    calculate_holders,
    calculate_macro,
    calculate_onchain,
    calculate_prediction,
    calculate_quality,
)
from .config import FeatureConfig, load_config
from .context import CalculationContext
from .models import EnvironmentSnapshot, FeatureObservation, FeatureRecord
from .registry import FEATURE_DEFINITIONS, FEATURE_REGISTRY, STRUCTURED_SCORE_MAP


class StructuredFeatureEngine:
    def __init__(self, config: FeatureConfig | None = None):
        self.config = config or load_config()
        self.config.validate()

    def calculate(
        self,
        bundle: DataBundle,
        as_of_time: str | datetime | pd.Timestamp,
    ) -> EnvironmentSnapshot:
        cutoff = _utc(as_of_time)
        context = CalculationContext(bundle, cutoff, self.config)
        observations: dict[str, FeatureObservation] = {}
        calculators = (
            calculate_derivatives,
            calculate_onchain,
            calculate_holders,
            calculate_prediction,
            calculate_macro,
            calculate_cross_asset,
            calculate_quality,
        )
        for calculator in calculators:
            calculated = calculator(context)
            duplicates = set(observations) & set(calculated)
            if duplicates:
                raise RuntimeError(f"duplicate calculated feature codes: {sorted(duplicates)}")
            observations.update(calculated)
        unknown = set(observations) - set(FEATURE_REGISTRY)
        if unknown:
            raise RuntimeError(f"calculator returned unknown feature codes: {sorted(unknown)}")

        records = tuple(
            self._record(
                definition.code,
                observations.get(
                    definition.code,
                    FeatureObservation(
                        quality_flags=("NOT_IMPLEMENTED",), confidence=0.0, coverage=0.0
                    ),
                ),
                cutoff,
            )
            for definition in FEATURE_DEFINITIONS
        )
        by_code = {record.feature_code: record for record in records}
        structured_scores = {
            name: by_code[code].feature_score for name, code in STRUCTURED_SCORE_MAP.items()
        }
        labels = self._labels(structured_scores)
        data_quality = structured_scores.get("data_quality")
        quality_flags = set(by_code["DQ07"].quality_flags)
        if data_quality is None or data_quality < self.config.quality.minimum_usable_score:
            quality_flags.add("STRUCTURED_DATA_QUALITY_LOW")
        return EnvironmentSnapshot(
            snapshot_id=f"env_structured_{self.config.engine.scope.lower()}_{cutoff:%Y%m%d}",
            as_of_time=cutoff.to_pydatetime(),
            generated_at=datetime.now(UTC),
            scope=self.config.engine.scope,
            structured_scores=structured_scores,
            labels=labels,
            features=records,
            quality_flags=tuple(sorted(quality_flags)),
            data_cutoff=context.latest_data_cutoff().to_pydatetime(),
            calculation_version=self.config.engine.calculation_version,
        )

    def calculate_history(
        self,
        bundle: DataBundle,
        start: str | datetime | pd.Timestamp,
        end: str | datetime | pd.Timestamp,
    ) -> list[EnvironmentSnapshot]:
        start_day = _utc(start).floor("D")
        end_day = _utc(end).floor("D")
        if end_day < start_day:
            raise ValueError("history end must be on or after start")
        hour, minute = (int(part) for part in self.config.engine.daily_cutoff_utc.split(":"))
        return [
            self.calculate(bundle, day + pd.Timedelta(hours=hour, minutes=minute))
            for day in pd.date_range(start_day, end_day, freq="D", tz="UTC")
        ]

    @staticmethod
    def metadata() -> dict[str, Any]:
        return {
            "feature_count": len(FEATURE_DEFINITIONS),
            "structured_score_map": STRUCTURED_SCORE_MAP,
            "features": [
                {
                    "feature_code": item.code,
                    "feature_name": item.name,
                    "feature_group": item.group,
                    "score_type": item.score_type,
                    "unit": item.unit,
                    "priority": item.priority,
                    "dependencies": list(item.dependencies),
                    "window": item.window,
                    "frequency": item.frequency,
                }
                for item in FEATURE_DEFINITIONS
            ],
        }

    def _record(
        self,
        code: str,
        observation: FeatureObservation,
        as_of_time: pd.Timestamp,
    ) -> FeatureRecord:
        definition = FEATURE_REGISTRY[code]
        return FeatureRecord(
            feature_code=definition.code,
            feature_name=definition.name,
            feature_group=definition.group,
            as_of_time=as_of_time.to_pydatetime(),
            scope=self.config.engine.scope,
            raw_value=observation.raw_value,
            transformed_value=observation.transformed_value,
            z_score=_finite(observation.z_score),
            percentile=_finite(observation.percentile),
            feature_score=_finite(observation.feature_score),
            score_type=definition.score_type,
            unit=definition.unit,
            window=definition.window,
            frequency=definition.frequency,
            priority=definition.priority,
            confidence=float(np.clip(observation.confidence, 0.0, 1.0)),
            coverage=float(np.clip(observation.coverage, 0.0, 1.0)),
            quality_flags=tuple(sorted(set(observation.quality_flags))),
            source_refs=tuple(sorted(set(observation.source_refs))),
            components=observation.components,
            calculation_version=self.config.engine.calculation_version,
        )

    def _labels(self, scores: dict[str, float | None]) -> tuple[str, ...]:
        labels: list[str] = []
        direction = self.config.labels.direction_high
        risk = self.config.labels.risk_high
        _direction_label(
            labels,
            scores.get("derivative_crowding"),
            direction,
            "DERIVATIVE_LONG_CROWDING",
            "DERIVATIVE_SHORT_CROWDING",
        )
        _risk_label(labels, scores.get("derivative_fragility"), risk, "DERIVATIVE_FRAGILITY_HIGH")
        _risk_label(
            labels, scores.get("exchange_flow_pressure"), risk, "EXCHANGE_FLOW_PRESSURE_HIGH"
        )
        _risk_label(
            labels, scores.get("holder_concentration_risk"), risk, "HOLDER_CONCENTRATION_HIGH"
        )
        _risk_label(
            labels,
            scores.get("prediction_uncertainty"),
            self.config.labels.prediction_uncertainty_high,
            "PREDICTION_UNCERTAINTY_HIGH",
        )
        _direction_label(
            labels,
            scores.get("macro_inflation"),
            direction,
            "INFLATION_PRESSURE_HIGH",
            "INFLATION_PRESSURE_LOW",
        )
        _direction_label(
            labels,
            scores.get("macro_growth"),
            direction,
            "GROWTH_IMPROVING",
            "GROWTH_WEAKENING",
        )
        _risk_label(labels, scores.get("macro_event_risk"), risk, "MACRO_EVENT_RISK_HIGH")
        _risk_label(labels, scores.get("rate_pressure"), risk, "RATE_PRESSURE_HIGH")
        _risk_label(labels, scores.get("usd_pressure"), risk, "USD_PRESSURE_HIGH")
        _direction_label(
            labels,
            scores.get("external_risk_appetite"),
            direction,
            "EXTERNAL_RISK_ON",
            "EXTERNAL_RISK_OFF",
        )
        data_quality = scores.get("data_quality")
        if data_quality is None or data_quality < self.config.labels.quality_low:
            labels.append("DATA_QUALITY_LOW")
        return tuple(sorted(set(labels)))


def _utc(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _direction_label(
    labels: list[str],
    score: float | None,
    threshold: float,
    positive: str,
    negative: str,
) -> None:
    if score is None:
        return
    if score >= threshold:
        labels.append(positive)
    elif score <= -threshold:
        labels.append(negative)


def _risk_label(
    labels: list[str],
    score: float | None,
    threshold: float,
    label: str,
) -> None:
    if score is not None and score >= threshold:
        labels.append(label)
