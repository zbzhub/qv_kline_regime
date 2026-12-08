from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from ..calculation.models import RegimeResult, RegimeState
from ..historical_v4.models import V4SegmentMetrics


@dataclass(frozen=True)
class V5Boundary:
    index: int
    kind: str
    score: float
    is_hard_anchor: bool = False


@dataclass(frozen=True)
class V5Segment:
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
    start_is_hard_anchor: bool
    macro_state: RegimeState
    source_segment_count: int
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
            "macro_state": self.macro_state.value,
            "source_segment_count": self.source_segment_count,
            "start_boundary_type": self.start_boundary_type,
            "end_boundary_type": self.end_boundary_type,
            "start_boundary_score": round(self.start_boundary_score, 8),
            "end_boundary_score": round(self.end_boundary_score, 8),
            "start_is_hard_anchor": self.start_is_hard_anchor,
            "reason_codes": "|".join(self.reason_codes),
            "is_open": self.is_open,
            **self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class V5HistoryRun:
    bars: pd.DataFrame
    segments: tuple[V5Segment, ...]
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
