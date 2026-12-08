from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from ..calculation.models import RegimeResult, RegimeState


@dataclass(frozen=True)
class Boundary:
    index: int
    kind: str
    score: float
    pivot_index: int | None = None


@dataclass(frozen=True)
class V4SegmentMetrics:
    net_move: float
    cumulative_return: float
    atr_move: float
    slope: float
    r2: float
    efficiency_ratio: float
    aligned_share: float
    reversal_rate: float
    max_pullback: float
    max_rebound: float
    adverse_ratio: float
    adverse_component: float
    range_pct: float
    realized_volatility: float
    volatility_percentile: float
    range_atr: float
    duration_adjusted_range: float
    range_percentile: float
    width_score: float
    direction_t: float
    direction_score: float
    path_quality: float
    strong_displacement: bool

    def to_dict(self) -> dict[str, float | bool]:
        output: dict[str, float | bool] = {}
        for key, value in asdict(self).items():
            output[key] = value if isinstance(value, bool) else round(float(value), 10)
        return output


@dataclass(frozen=True)
class V4Segment:
    segment_id: int
    start_index: int
    end_index: int
    start_time: datetime
    end_time: datetime
    state: RegimeState
    confidence: float
    metrics: V4SegmentMetrics
    start_boundary_type: str
    end_boundary_type: str
    start_boundary_score: float
    end_boundary_score: float
    reason_codes: tuple[str, ...]
    is_open: bool = False

    @property
    def duration(self) -> int:
        return self.end_index - self.start_index + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "start_time": self.start_time.isoformat().replace("+00:00", "Z"),
            "end_time": self.end_time.isoformat().replace("+00:00", "Z"),
            "duration": self.duration,
            "state": self.state.value,
            "confidence": round(self.confidence, 8),
            "start_boundary_type": self.start_boundary_type,
            "end_boundary_type": self.end_boundary_type,
            "start_boundary_score": round(self.start_boundary_score, 8),
            "end_boundary_score": round(self.end_boundary_score, 8),
            "reason_codes": "|".join(self.reason_codes),
            "is_open": self.is_open,
            **self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class V4HistoryRun:
    bars: pd.DataFrame
    segments: tuple[V4Segment, ...]
    daily_results: tuple[RegimeResult, ...]
    calculation_version: str
    config_digest: str
    input_data_digest: str
    label_start_date: str
    cutoff_date: str

    def daily_frame(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for result in self.daily_results:
            payload = result.to_dict()
            features = payload.pop("features")
            quality = payload.pop("quality")
            payload.update({f"feature_{key}": value for key, value in features.items()})
            payload.update({f"quality_{key}": value for key, value in quality.items()})
            payload["reason_codes"] = "|".join(payload["reason_codes"])
            rows.append(payload)
        return pd.DataFrame(rows)

    def segment_frame(self) -> pd.DataFrame:
        return pd.DataFrame([segment.to_dict() for segment in self.segments])
