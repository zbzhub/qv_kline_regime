from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
import pandas as pd

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility on the existing GPU host
    import tomli as tomllib

from .constants import REGIME_LABELS


STABLE_QUERY = """
SELECT as_of_date, open_price, high_price, low_price, close_price, volume, regime_state
FROM public.quant_btc_kline_regime_stable
ORDER BY as_of_date
"""


@dataclass(frozen=True)
class DataSummary:
    source: str
    first_date: str
    last_date: str
    rows: int
    labeled_rows: int
    segments: int


@dataclass(frozen=True)
class DelayedSampleMap:
    target_positions: np.ndarray
    observation_positions: np.ndarray
    observation_days: int
    unclassified_tail_rows: int
    purged_cross_split_rows: int


def load_stable_data(
    *,
    database_config: Path | None = None,
    snapshot: Path | None = None,
    api_url: str | None = None,
) -> tuple[pd.DataFrame, DataSummary]:
    """Load the stable table directly, or its read-only service snapshot."""
    selected = sum(value is not None for value in (database_config, snapshot, api_url))
    if selected != 1:
        raise ValueError("select exactly one data source")
    if database_config is not None:
        frame = _load_postgres(database_config)
        source = "PostgreSQL public.quant_btc_kline_regime_stable"
    else:
        payload = _load_json(snapshot=snapshot, api_url=api_url)
        frame = _frame_from_payload(payload)
        source = str(snapshot) if snapshot is not None else str(api_url)
    frame = validate_stable_frame(frame)
    frame = attach_segments(frame)
    summary = DataSummary(
        source=source,
        first_date=frame["date"].iloc[0].date().isoformat(),
        last_date=frame["date"].iloc[-1].date().isoformat(),
        rows=len(frame),
        labeled_rows=int(frame["state"].notna().sum()),
        segments=int(frame["segment_id"].nunique()),
    )
    return frame, summary


def _load_postgres(config_path: Path) -> pd.DataFrame:
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("install psycopg[binary] to read PostgreSQL") from exc
    with config_path.open("rb") as handle:
        section = tomllib.load(handle)["postgres"]
    password_env = str(section.get("password_env", "KLINE_REGIME_DB_PASSWORD"))
    password = os.environ.get(password_env)
    if not password:
        raise RuntimeError(f"database password environment variable is not set: {password_env}")
    connection = psycopg.connect(
        host=section["host"],
        port=int(section["port"]),
        dbname=section["database"],
        user=section["user"],
        password=password,
        connect_timeout=int(section.get("connect_timeout_seconds", 15)),
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(STABLE_QUERY)
            rows = cursor.fetchall()
    finally:
        connection.close()
    return pd.DataFrame(
        rows,
        columns=["date", "open", "high", "low", "close", "volume", "state"],
    )


def _load_json(*, snapshot: Path | None, api_url: str | None) -> dict[str, Any]:
    if snapshot is not None:
        with snapshot.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    assert api_url is not None
    with urlopen(api_url, timeout=30) as response:  # noqa: S310 - explicit trusted runtime URL
        return json.load(response)


def _frame_from_payload(payload: dict[str, Any]) -> pd.DataFrame:
    days = payload.get("days", payload)
    if not isinstance(days, list):
        raise ValueError("stable snapshot must contain a days list")
    frame = pd.DataFrame(days)
    required = ["date", "open", "high", "low", "close", "volume", "state"]
    return frame[required].copy()


def validate_stable_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "open", "high", "low", "close", "volume", "state"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"stable data is missing columns: {sorted(missing)}")
    clean = frame.copy()
    clean["date"] = pd.to_datetime(clean["date"], utc=True, errors="raise")
    clean = clean.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    numeric = ["open", "high", "low", "close", "volume"]
    clean[numeric] = clean[numeric].apply(pd.to_numeric, errors="raise")
    invalid_states = sorted(set(clean["state"].dropna()) - set(REGIME_LABELS))
    if invalid_states:
        raise ValueError(f"stable data contains unsupported states: {invalid_states}")
    if clean[numeric].isna().any().any() or (clean[numeric] < 0).any().any():
        raise ValueError("stable OHLCV data contains missing or negative values")
    if not ((clean["high"] >= clean[["open", "close", "low"]].max(axis=1)).all()):
        raise ValueError("stable data contains invalid daily highs")
    if not ((clean["low"] <= clean[["open", "close", "high"]].min(axis=1)).all()):
        raise ValueError("stable data contains invalid daily lows")
    gaps = clean["date"].diff().dropna().dt.days
    if not (gaps == 1).all():
        raise ValueError("stable BTC daily data must be calendar-day continuous")
    return clean


def attach_segments(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    changes = result["state"].ne(result["state"].shift()) | result["state"].isna()
    result["segment_id"] = changes.cumsum().astype(int) - 1
    segment_size = result.groupby("segment_id")["date"].transform("size")
    segment_position = result.groupby("segment_id").cumcount()
    result["segment_length"] = segment_size.astype(int)
    result["segment_position"] = segment_position.astype(int)
    result["boundary_distance"] = np.minimum(
        segment_position.to_numpy(),
        (segment_size - segment_position - 1).to_numpy(),
    )
    return result


def assign_time_splits(
    frame: pd.DataFrame,
    *,
    validation_start: str,
    test_start: str,
    lookback: int,
) -> pd.DataFrame:
    result = frame.copy()
    validation_ts = pd.Timestamp(validation_start, tz="UTC")
    test_ts = pd.Timestamp(test_start, tz="UTC")
    if validation_ts >= test_ts:
        raise ValueError("validation_start must precede test_start")
    result["split"] = "train"
    result.loc[result["date"] >= validation_ts, "split"] = "validation"
    result.loc[result["date"] >= test_ts, "split"] = "test"
    result.loc[result.index < lookback - 1, "split"] = "warmup"
    for segment_id, group in result.groupby("segment_id"):
        active = group.loc[group["split"] != "warmup", "split"].unique()
        if len(active) > 1:
            raise ValueError(
                f"split boundary cuts segment {segment_id}; choose a segment start date"
            )
    required = {"train", "validation", "test"}
    if set(result["split"]) & required != required:
        raise ValueError("time split must contain train, validation, and test rows")
    return result


def build_delayed_training_map(
    frame: pd.DataFrame,
    *,
    feature_valid: np.ndarray,
    observation_days: int,
) -> DelayedSampleMap:
    """Map target day D to observation day D+n-1 without crossing time splits."""
    if observation_days < 1:
        raise ValueError("observation_days must be at least 1")
    if len(feature_valid) != len(frame):
        raise ValueError("feature_valid length must match the data frame")
    delay = observation_days - 1
    target_positions = np.arange(max(0, len(frame) - delay), dtype=int)
    observation_positions = target_positions + delay
    active_split = frame["split"].isin(["train", "validation", "test"]).to_numpy()
    labeled = frame["state"].notna().to_numpy()
    same_split = (
        frame["split"].to_numpy()[target_positions]
        == frame["split"].to_numpy()[observation_positions]
    )
    otherwise_valid = (
        active_split[target_positions]
        & labeled[target_positions]
        & np.asarray(feature_valid, dtype=bool)[observation_positions]
    )
    keep = otherwise_valid & same_split
    return DelayedSampleMap(
        target_positions=target_positions[keep],
        observation_positions=observation_positions[keep],
        observation_days=observation_days,
        unclassified_tail_rows=delay,
        purged_cross_split_rows=int(np.count_nonzero(otherwise_valid & ~same_split)),
    )


def build_delayed_inference_map(
    *,
    feature_valid: np.ndarray,
    observation_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map all classifiable target days to their available observation days."""
    if observation_days < 1:
        raise ValueError("observation_days must be at least 1")
    feature_valid = np.asarray(feature_valid, dtype=bool)
    delay = observation_days - 1
    targets = np.arange(max(0, len(feature_valid) - delay), dtype=int)
    observations = targets + delay
    keep = feature_valid[observations]
    return targets[keep], observations[keep]
