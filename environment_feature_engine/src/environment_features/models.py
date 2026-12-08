from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class FeatureDefinition:
    code: str
    name: str
    group: str
    score_type: str
    unit: str
    priority: str
    dependencies: tuple[str, ...]
    window: str = "daily"
    frequency: str = "daily"


@dataclass
class FeatureObservation:
    raw_value: Any = None
    transformed_value: Any = None
    z_score: float | None = None
    percentile: float | None = None
    feature_score: float | None = None
    confidence: float = 0.0
    coverage: float = 0.0
    quality_flags: tuple[str, ...] = ()
    source_refs: tuple[str, ...] = ()
    components: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FeatureRecord:
    feature_code: str
    feature_name: str
    feature_group: str
    as_of_time: datetime
    scope: str
    raw_value: Any
    transformed_value: Any
    z_score: float | None
    percentile: float | None
    feature_score: float | None
    score_type: str
    unit: str
    window: str
    frequency: str
    priority: str
    confidence: float
    coverage: float
    quality_flags: tuple[str, ...]
    source_refs: tuple[str, ...]
    components: dict[str, Any]
    calculation_version: str

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["as_of_time"] = self.as_of_time.isoformat().replace("+00:00", "Z")
        return _jsonable(values)


@dataclass(frozen=True)
class EnvironmentSnapshot:
    snapshot_id: str
    as_of_time: datetime
    generated_at: datetime
    scope: str
    structured_scores: dict[str, float | None]
    labels: tuple[str, ...]
    features: tuple[FeatureRecord, ...]
    quality_flags: tuple[str, ...]
    data_cutoff: datetime
    calculation_version: str

    def to_dict(self, *, include_features: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "snapshot_id": self.snapshot_id,
            "as_of_time": self.as_of_time.isoformat().replace("+00:00", "Z"),
            "generated_at": self.generated_at.isoformat().replace("+00:00", "Z"),
            "scope": self.scope,
            "structured_scores": self.structured_scores,
            "labels": list(self.labels),
            "quality_flags": list(self.quality_flags),
            "data_cutoff": self.data_cutoff.isoformat().replace("+00:00", "Z"),
            "calculation_version": self.calculation_version,
        }
        if include_features:
            payload["features"] = [record.to_dict() for record in self.features]
        return _jsonable(payload)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return round(value, 10) if math.isfinite(value) else None
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return round(number, 10) if math.isfinite(number) else None
