from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

import pandas as pd

from .calculation.models import RegimeState

_VALID_STATES = {
    state.value for state in RegimeState if state != RegimeState.DATA_UNAVAILABLE
}


def fetch_annotation_set(
    base_url: str,
    *,
    annotator: str,
    view_algorithm: str = "v7",
    timeout_seconds: int = 30,
) -> dict[str, Any]:
    query = urllib.parse.urlencode(
        {"annotator": annotator, "algorithm_version": view_algorithm}
    )
    url = f"{base_url.rstrip('/')}/api/segment-annotations?{query}"
    with urllib.request.urlopen(url, timeout=timeout_seconds) as response:
        payload = json.load(response)
    annotation_set = payload.get("mine")
    if not isinstance(annotation_set, dict):
        raise ValueError("annotation response does not contain the requested user record")
    return annotation_set


def build_release_manifest(
    annotation_set: Mapping[str, Any],
    *,
    start_date: str | pd.Timestamp,
    expected_revision: int,
    confidence: float = 1.0,
    gap_policy: str = "reject",
    max_gap_days: int = 0,
) -> pd.DataFrame:
    annotator = str(annotation_set.get("annotator") or "").strip()
    if not annotator:
        raise ValueError("annotation set is missing annotator")
    if not bool(annotation_set.get("persisted")):
        raise ValueError(f"annotator {annotator} does not have a saved annotation set")
    revision = int(annotation_set.get("revision") or 0)
    if revision != expected_revision:
        raise ValueError(
            f"annotator {annotator} revision changed: expected {expected_revision}, got {revision}"
        )
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if gap_policy not in {"reject", "extend_previous"}:
        raise ValueError("unsupported annotation gap policy")
    if max_gap_days < 0:
        raise ValueError("max_gap_days must not be negative")

    raw_segments = annotation_set.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError(f"annotator {annotator} has no saved segments")

    frame = pd.DataFrame(raw_segments).copy()
    required = {"start_date", "end_date", "state"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"annotation segments are missing columns: {sorted(missing)}")
    frame["start_date"] = pd.to_datetime(frame["start_date"], utc=True).dt.normalize()
    frame["end_date"] = pd.to_datetime(frame["end_date"], utc=True).dt.normalize()
    frame["state"] = frame["state"].astype(str)
    if "source" not in frame.columns:
        frame["source"] = "UNKNOWN"
    frame["source"] = frame["source"].fillna("UNKNOWN").astype(str)
    frame = frame.sort_values(["start_date", "end_date"]).reset_index(drop=True)

    invalid_states = sorted(set(frame["state"]) - _VALID_STATES)
    if invalid_states:
        raise ValueError(f"annotation segments contain invalid states: {invalid_states}")
    release_start = _utc_day(start_date)
    frame = frame[frame["end_date"] >= release_start].copy()
    if frame.empty:
        raise ValueError("annotation segments do not cover the requested release start date")
    if frame.iloc[0]["start_date"] > release_start:
        raise ValueError("annotation segments have a gap at the requested release start date")
    frame.loc[frame.index[0], "start_date"] = release_start
    frame = frame.reset_index(drop=True)
    frame["release_note"] = ""

    for index in range(1, len(frame)):
        previous_end = frame.at[index - 1, "end_date"]
        current_start = frame.at[index, "start_date"]
        gap_days = int((current_start - previous_end).days - 1)
        if gap_days > 0:
            if gap_policy == "extend_previous" and gap_days <= max_gap_days:
                frame.at[index - 1, "end_date"] = current_start - pd.Timedelta(days=1)
                frame.at[index - 1, "release_note"] = (
                    f"; release_adjustment=EXTEND_PREVIOUS_{gap_days}D_GAP"
                )
            else:
                raise ValueError(
                    "annotation segments are not contiguous at "
                    f"{current_start.date().isoformat()}"
                )
        elif gap_days < 0:
            raise ValueError(
                "annotation segments overlap at "
                f"{current_start.date().isoformat()}"
            )
        if frame.at[index, "state"] == frame.at[index - 1, "state"]:
            raise ValueError("adjacent annotation segments must not have the same state")

    frame["segment_id"] = range(1, len(frame) + 1)
    frame["confidence"] = float(confidence)
    frame["visual_rationale"] = frame.apply(
        lambda row: (
            f"Frozen annotation: annotator={annotator}; revision={revision}; "
            f"source={row['source']}{row['release_note']}"
        ),
        axis=1,
    )
    frame["start_date"] = frame["start_date"].dt.date.astype(str)
    frame["end_date"] = frame["end_date"].dt.date.astype(str)
    return frame[
        [
            "segment_id",
            "start_date",
            "end_date",
            "state",
            "confidence",
            "visual_rationale",
        ]
    ]


def _utc_day(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.normalize()
