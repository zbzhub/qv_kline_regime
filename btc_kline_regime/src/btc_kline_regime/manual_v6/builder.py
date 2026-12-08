from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any

import pandas as pd

from ..calculation.models import (
    DataQuality,
    FeatureSnapshot,
    RegimeResult,
    RegimeState,
)

V6_CALCULATION_VERSION = "v6.0.0"
V6_LABEL_START = pd.Timestamp("2021-01-01", tz="UTC")
_VALID_STATES = {state.value for state in RegimeState if state != RegimeState.DATA_UNAVAILABLE}
_REQUIRED_COLUMNS = (
    "segment_id",
    "start_date",
    "end_date",
    "state",
    "confidence",
    "visual_rationale",
)


@dataclass(frozen=True)
class ManualV6Run:
    bars: pd.DataFrame
    segments: pd.DataFrame
    daily_results: tuple[RegimeResult, ...]
    manifest_digest: str
    input_data_digest: str
    model_algorithm: str = "v6"
    calculation_version: str = V6_CALCULATION_VERSION
    transition_rule: str = "HUMAN_VISUAL_SEGMENT_V6"
    data_validation_version: str = "v6_manual_visual_v1"
    label_source: str = "human_visual_review"

    def daily_frame(self) -> pd.DataFrame:
        segment_lookup: dict[int, dict[str, Any]] = {
            int(row.segment_id): {
                "manual_segment_id": int(row.segment_id),
                "visual_rationale": str(row.visual_rationale),
            }
            for row in self.segments.itertuples(index=False)
        }
        rows: list[dict[str, Any]] = []
        for result in self.daily_results:
            payload = result.to_dict()
            features = payload.pop("features")
            quality = payload.pop("quality")
            segment_id = int(features["segment_id"])
            payload.update({f"feature_{key}": value for key, value in features.items()})
            payload.update({f"quality_{key}": value for key, value in quality.items()})
            payload.update(segment_lookup[segment_id])
            payload["model_algorithm"] = self.model_algorithm
            payload["calculation_mode"] = "offline_historical"
            payload["reason_codes"] = "|".join(payload["reason_codes"])
            rows.append(payload)
        return pd.DataFrame(rows)

    def segment_frame(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for segment in self.segments.itertuples(index=False):
            selected = self.bars[
                (self.bars["timestamp"] >= segment.start_date)
                & (self.bars["timestamp"] <= segment.end_date)
            ]
            start_close = float(selected["close"].iloc[0])
            end_close = float(selected["close"].iloc[-1])
            rows.append(
                {
                    "segment_id": int(segment.segment_id),
                    "start_date": segment.start_date.date().isoformat(),
                    "end_date": segment.end_date.date().isoformat(),
                    "duration_days": len(selected),
                    "state": str(segment.state),
                    "confidence": float(segment.confidence),
                    "visual_rationale": str(segment.visual_rationale),
                    "start_close": start_close,
                    "end_close": end_close,
                    "cumulative_return": end_close / start_close - 1.0,
                    "segment_high": float(selected["high"].max()),
                    "segment_low": float(selected["low"].min()),
                    "calculation_version": self.calculation_version,
                    "model_algorithm": self.model_algorithm,
                    "label_source": self.label_source,
                }
            )
        return pd.DataFrame(rows)


def load_manual_segments(
    path: str | Path,
    *,
    version_label: str = "V6",
    label_start: pd.Timestamp = V6_LABEL_START,
) -> tuple[pd.DataFrame, str]:
    source = Path(path)
    content = source.read_bytes()
    frame = pd.read_csv(source)
    missing = set(_REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{version_label} manual manifest is missing columns: {sorted(missing)}"
        )
    frame = frame[list(_REQUIRED_COLUMNS)].copy()
    frame["start_date"] = pd.to_datetime(frame["start_date"], utc=True)
    frame["end_date"] = pd.to_datetime(frame["end_date"], utc=True)
    frame["segment_id"] = frame["segment_id"].astype(int)
    frame["confidence"] = frame["confidence"].astype(float)
    frame["state"] = frame["state"].astype(str)
    frame["visual_rationale"] = frame["visual_rationale"].astype(str)
    _validate_manifest(frame, version_label=version_label, label_start=label_start)
    return frame, hashlib.sha256(content).hexdigest()


def build_manual_history(
    bars: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    manifest_digest: str,
    model_algorithm: str = "v6",
    calculation_version: str = V6_CALCULATION_VERSION,
    transition_rule: str = "HUMAN_VISUAL_SEGMENT_V6",
    data_validation_version: str = "v6_manual_visual_v1",
    label_source: str = "human_visual_review",
    version_label: str = "V6",
    label_start: pd.Timestamp = V6_LABEL_START,
) -> ManualV6Run:
    prepared = _prepare_bars(
        bars,
        segments,
        version_label=version_label,
        label_start=label_start,
    )
    daily_results: list[RegimeResult] = []
    previous_state: RegimeState | None = None
    perfect_quality = DataQuality(
        score=1.0,
        completeness=1.0,
        continuity=1.0,
        freshness=1.0,
        source_status_score=1.0,
        unrepaired_ratio=1.0,
        confidence_cap=1.0,
        usable_for_transition=True,
        flags=(),
    )
    for segment in segments.itertuples(index=False):
        state = RegimeState(segment.state)
        selected = prepared[
            (prepared["timestamp"] >= segment.start_date)
            & (prepared["timestamp"] <= segment.end_date)
        ]
        duration = len(selected)
        for row_number, candle in enumerate(selected.itertuples(index=False)):
            timestamp = pd.Timestamp(candle.timestamp).to_pydatetime()
            changed = row_number == 0 and previous_state is not None
            daily_results.append(
                RegimeResult(
                    symbol="BTCUSDT",
                    market="spot",
                    interval="1d",
                    as_of_time=timestamp,
                    data_source=f"binance_{label_source}",
                    window=duration,
                    raw_state=state,
                    stable_state=state,
                    previous_stable_state=previous_state,
                    pending_state=None,
                    pending_days=0,
                    state_changed=changed,
                    change_reason="HUMAN_VISUAL_BOUNDARY" if changed else None,
                    confidence=float(segment.confidence),
                    raw_confidence=float(segment.confidence),
                    transition_risk=0.0,
                    transition_rule=transition_rule,
                    features=_manual_feature_snapshot(
                        timestamp,
                        segment_id=int(segment.segment_id),
                        duration=duration,
                    ),
                    reason_codes=(
                        "HUMAN_VISUAL_CLASSIFICATION",
                        "NO_CLASSIFIER_OR_INDICATORS",
                        f"MANUAL_SEGMENT_{int(segment.segment_id)}",
                    ),
                    quality=perfect_quality,
                    calculation_version=calculation_version,
                    config_digest=manifest_digest,
                    data_validation_version=data_validation_version,
                )
            )
        previous_state = state
    input_digest = _bars_digest(prepared)
    return ManualV6Run(
        bars=prepared,
        segments=segments.copy(),
        daily_results=tuple(daily_results),
        manifest_digest=manifest_digest,
        input_data_digest=input_digest,
        model_algorithm=model_algorithm,
        calculation_version=calculation_version,
        transition_rule=transition_rule,
        data_validation_version=data_validation_version,
        label_source=label_source,
    )


def _validate_manifest(
    frame: pd.DataFrame,
    *,
    version_label: str,
    label_start: pd.Timestamp = V6_LABEL_START,
) -> None:
    if frame.empty:
        raise ValueError(f"{version_label} manual manifest is empty")
    expected_ids = list(range(1, len(frame) + 1))
    if frame["segment_id"].tolist() != expected_ids:
        raise ValueError(
            f"{version_label} segment_id values must be consecutive and start at 1"
        )
    invalid_states = sorted(set(frame["state"]) - _VALID_STATES)
    if invalid_states:
        raise ValueError(
            f"{version_label} manual manifest has invalid states: {invalid_states}"
        )
    if not frame["confidence"].between(0.0, 1.0).all():
        raise ValueError(f"{version_label} confidence must be between 0 and 1")
    if (frame["start_date"] > frame["end_date"]).any():
        raise ValueError(
            f"{version_label} segment start_date must not follow end_date"
        )
    if frame["start_date"].iloc[0] != label_start:
        raise ValueError(
            f"{version_label} manual labels must start on "
            f"{label_start.date().isoformat()}"
        )
    for previous, current in zip(
        frame.iloc[:-1].itertuples(index=False),
        frame.iloc[1:].itertuples(index=False),
        strict=True,
    ):
        if current.start_date != previous.end_date + pd.Timedelta(days=1):
            raise ValueError(
                f"{version_label} manual segments are not contiguous at segment "
                f"{current.segment_id}"
            )
        if current.state == previous.state:
            raise ValueError(
                f"adjacent {version_label} segments "
                f"{previous.segment_id}/{current.segment_id} "
                "must not have the same state"
            )


def _prepare_bars(
    bars: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    version_label: str,
    label_start: pd.Timestamp = V6_LABEL_START,
) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"source K-lines are missing columns: {sorted(missing)}")
    frame = bars.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.normalize()
    if "is_closed" in frame.columns:
        frame = frame[frame["is_closed"].astype(bool)]
    end = segments["end_date"].iloc[-1]
    frame = frame[(frame["timestamp"] >= label_start) & (frame["timestamp"] <= end)]
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    if frame["timestamp"].duplicated().any():
        raise ValueError("source K-lines contain duplicate UTC dates")
    expected = pd.date_range(label_start, end, freq="D")
    if not frame["timestamp"].reset_index(drop=True).equals(pd.Series(expected)):
        raise ValueError(
            f"source K-lines do not continuously cover the {version_label} manual manifest"
        )
    latest_closed = pd.to_datetime(bars["timestamp"], utc=True).max().normalize()
    if end != latest_closed:
        raise ValueError(
            f"{version_label} manual manifest must end on the latest closed source K-line "
            f"({latest_closed.date().isoformat()})"
        )
    return frame


def _manual_feature_snapshot(
    timestamp,
    *,
    segment_id: int,
    duration: int,
) -> FeatureSnapshot:
    return FeatureSnapshot(
        as_of_time=timestamp.astimezone(UTC),
        trend_score=0.0,
        ret_z_10=0.0,
        ret_z_20=0.0,
        ret_z_30=0.0,
        slope_30=0.0,
        slope_return_30=0.0,
        r2_30=0.0,
        er_30=0.0,
        atr_14=0.0,
        natr_14=0.0,
        move_atr_30=0.0,
        adx_14=0.0,
        plus_di_14=0.0,
        minus_di_14=0.0,
        majority_direction=0,
        vote_agreement=0.0,
        reversal_count_30=0.0,
        reversal_rate_30=0.0,
        monotonic_score=0.0,
        range_pct_30=0.0,
        rv_30=0.0,
        range_rank=0.0,
        rv_rank=0.0,
        width_score=0.0,
        trend_score_delta=0.0,
        monotonic_score_delta=0.0,
        width_score_delta=0.0,
        adx_delta=0.0,
        segment_id=segment_id,
        segment_duration=duration,
        hindsight_label=True,
    )


def _bars_digest(frame: pd.DataFrame) -> str:
    columns = ["timestamp", "open", "high", "low", "close", "volume"]
    payload = frame[columns].to_csv(index=False, float_format="%.10f").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
