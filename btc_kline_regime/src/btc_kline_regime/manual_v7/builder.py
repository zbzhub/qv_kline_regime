from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..manual_v6.builder import (
    ManualV6Run,
)
from ..manual_v6.builder import (
    build_manual_history as _build_manual_history,
)
from ..manual_v6.builder import (
    load_manual_segments as _load_manual_segments,
)

V7_CALCULATION_VERSION = "v7.7.0"
V7_LABEL_START = pd.Timestamp("2016-01-01", tz="UTC")
V7_MIN_SEGMENT_DAYS = 5
ManualV7Run = ManualV6Run


def load_manual_segments(path: str | Path) -> tuple[pd.DataFrame, str]:
    segments, digest = _load_manual_segments(
        path,
        version_label="V7",
        label_start=V7_LABEL_START,
    )
    durations = (segments["end_date"] - segments["start_date"]).dt.days + 1
    too_short = segments.loc[durations < V7_MIN_SEGMENT_DAYS, "segment_id"].tolist()
    if too_short:
        raise ValueError(
            f"V7 manual segments must be at least {V7_MIN_SEGMENT_DAYS} days; "
            f"too short: {too_short}"
        )
    return segments, digest


def build_manual_history(
    bars: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    manifest_digest: str,
) -> ManualV7Run:
    return _build_manual_history(
        bars,
        segments,
        manifest_digest=manifest_digest,
        model_algorithm="v7",
        calculation_version=V7_CALCULATION_VERSION,
        transition_rule="HUMAN_VISUAL_SEGMENT_V7",
        data_validation_version="v7_manual_visual_v7",
        label_source="human_visual_review_v7",
        version_label="V7",
        label_start=V7_LABEL_START,
    )
