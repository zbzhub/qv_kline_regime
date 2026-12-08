from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import RegimeConfig
from .models import DataQuality


class DataValidationError(ValueError):
    """Raised when input bars cannot safely produce a regime state."""


COLUMN_ALIASES = {
    "datetime": "timestamp",
    "date": "timestamp",
    "open_time": "timestamp",
    "start_time": "timestamp",
    "confirm": "is_closed",
}

REQUIRED_COLUMNS = ("timestamp", "open", "high", "low", "close")
NUMERIC_COLUMNS = ("open", "high", "low", "close", "volume")


def canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    lower_names = {str(column).lower(): column for column in frame.columns}
    for alias, canonical in COLUMN_ALIASES.items():
        if canonical not in frame.columns and alias in lower_names:
            renamed[lower_names[alias]] = canonical
    for canonical in (*REQUIRED_COLUMNS, "volume", "is_closed"):
        if canonical not in frame.columns and canonical in lower_names:
            renamed[lower_names[canonical]] = canonical
    return frame.rename(columns=renamed).copy()


def prepare_daily_bars(frame: pd.DataFrame, config: RegimeConfig) -> pd.DataFrame:
    bars = canonicalize_columns(frame)
    missing = [column for column in REQUIRED_COLUMNS if column not in bars.columns]
    if missing:
        raise DataValidationError(f"missing required columns: {missing}")

    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
    if bars["timestamp"].isna().any():
        raise DataValidationError("timestamp contains invalid values")

    if "is_closed" not in bars.columns:
        bars["is_closed"] = True
    bars["is_closed"] = bars["is_closed"].map(_as_bool)
    if bars["is_closed"].isna().any():
        raise DataValidationError("is_closed contains unsupported values")
    bars = bars.loc[bars["is_closed"]].copy()
    if bars.empty:
        raise DataValidationError("no closed bars available")

    if "volume" not in bars.columns:
        bars["volume"] = np.nan
    for column in NUMERIC_COLUMNS:
        bars[column] = pd.to_numeric(bars[column], errors="coerce")

    bars = bars.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if bars["timestamp"].duplicated().any():
        duplicates = bars.loc[bars["timestamp"].duplicated(), "timestamp"].astype(str).tolist()
        raise DataValidationError(f"duplicate daily timestamps: {duplicates[:5]}")

    normalized = bars["timestamp"].dt.normalize()
    if not normalized.equals(bars["timestamp"]):
        raise DataValidationError("daily timestamps must be aligned to UTC 00:00")

    required_numeric = ["open", "high", "low", "close"]
    if bars[required_numeric].isna().any().any():
        raise DataValidationError("OHLC contains null or non-numeric values")
    if (bars[required_numeric] <= 0).any().any():
        raise DataValidationError("OHLC values must be positive")
    if (bars["high"] < bars[["open", "close"]].max(axis=1)).any():
        raise DataValidationError("high is below open or close")
    if (bars["low"] > bars[["open", "close"]].min(axis=1)).any():
        raise DataValidationError("low is above open or close")
    if (bars["high"] < bars["low"]).any():
        raise DataValidationError("high is below low")
    if bars["volume"].notna().any() and (bars["volume"].dropna() < 0).any():
        raise DataValidationError("volume must be non-negative")

    bars["repaired"] = _optional_bool_column(bars, "repaired", default=False)
    if "anomaly_flags" not in bars.columns:
        bars["anomaly_flags"] = 0
    if "source_status" not in bars.columns:
        bars["source_status"] = 0
    if "quality_level" not in bars.columns:
        bars["quality_level"] = 0

    if len(bars) < config.data.min_bars:
        raise DataValidationError(
            f"insufficient history: {len(bars)} bars, need at least {config.data.min_bars}"
        )

    missing_last_window = missing_daily_timestamps(bars.tail(config.windows.shape))
    if missing_last_window:
        preview = [item.isoformat() for item in missing_last_window[:5]]
        raise DataValidationError(f"missing dates in the shape window: {preview}")
    return bars


def evaluate_data_quality(
    frame: pd.DataFrame,
    config: RegimeConfig,
    *,
    expected_latest_time: pd.Timestamp | None = None,
) -> DataQuality:
    """Assess the current calculation window without treating stale data as fresh.

    Historical replay has no wall-clock freshness concept, so callers omit
    ``expected_latest_time``. The production sync service supplies the latest
    closed UTC K-line it expects to have received.
    """
    shape = config.windows.shape
    current = frame.tail(shape)
    required = current[["open", "high", "low", "close"]]
    completeness = float(1.0 - required.isna().sum().sum() / required.size)
    missing = missing_daily_timestamps(current)
    continuity = max(0.0, 1.0 - len(missing) / max(shape - 1, 1))
    latest_time = pd.Timestamp(current["timestamp"].iloc[-1]).tz_convert("UTC").normalize()
    expected_time = _normalized_utc_day(expected_latest_time)
    is_stale = expected_time is not None and latest_time < expected_time
    freshness = 0.0 if is_stale else 1.0
    source_status_score = _source_status_score(current["source_status"])
    unrepaired_ratio = float(1.0 - current["repaired"].astype(bool).mean())
    latest_anomaly = _has_anomaly(current["anomaly_flags"].tail(1))
    latest_source_degraded = _source_status_score(current["source_status"].tail(1)) < 1.0
    latest_quality_degraded = _quality_level_is_degraded(current["quality_level"].tail(1))

    flags: list[str] = []
    if missing:
        flags.append("MISSING_DAILY_BAR")
    if unrepaired_ratio < 1.0:
        flags.append("REPAIRED_BAR")
    if _has_anomaly(current["anomaly_flags"]):
        flags.append("ANOMALY_FLAGGED")
    if latest_anomaly:
        flags.append("LATEST_BAR_ANOMALOUS")
    if latest_source_degraded:
        flags.append("LATEST_SOURCE_DEGRADED")
    if latest_quality_degraded:
        flags.append("LATEST_QUALITY_DEGRADED")
    if is_stale:
        flags.append("STALE_LATEST_BAR")
    if len(frame) < config.quality.full_history_bars:
        flags.append("SHORT_HISTORY")
    if source_status_score < 1.0:
        flags.append("SOURCE_DEGRADED")

    effective_completeness = completeness * continuity
    score = (
        0.35 * effective_completeness
        + 0.25 * freshness
        + 0.20 * source_status_score
        + 0.20 * unrepaired_ratio
    )
    cap = 1.0
    if unrepaired_ratio < 1.0:
        cap = min(cap, config.quality.repaired_confidence_cap)
    if len(frame) < config.quality.full_history_bars:
        cap = min(cap, config.quality.short_history_confidence_cap)
    if latest_anomaly:
        cap = min(cap, config.quality.anomaly_confidence_cap)
    if latest_source_degraded or latest_quality_degraded:
        cap = min(cap, config.quality.degraded_source_confidence_cap)
    if is_stale:
        cap = min(cap, config.quality.stale_confidence_cap)
    blocked = (
        bool(missing)
        or is_stale
        or (latest_anomaly and config.quality.block_on_latest_anomaly)
        or (latest_source_degraded and config.quality.block_on_latest_source_degraded)
    )
    usable = score >= config.state_machine.min_quality_for_transition and not blocked
    return DataQuality(
        score=float(np.clip(score, 0.0, 1.0)),
        completeness=completeness,
        continuity=continuity,
        freshness=freshness,
        source_status_score=source_status_score,
        unrepaired_ratio=unrepaired_ratio,
        confidence_cap=cap,
        usable_for_transition=usable,
        flags=tuple(flags),
        latest_anomaly=latest_anomaly,
        latest_source_degraded=latest_source_degraded,
        latest_quality_degraded=latest_quality_degraded,
        is_stale=is_stale,
    )


def missing_daily_timestamps(frame: pd.DataFrame) -> list[pd.Timestamp]:
    if len(frame) < 2:
        return []
    start = frame["timestamp"].iloc[0]
    end = frame["timestamp"].iloc[-1]
    expected = pd.date_range(start, end, freq="D", tz="UTC")
    actual = pd.DatetimeIndex(frame["timestamp"])
    return list(expected.difference(actual))


def _optional_bool_column(frame: pd.DataFrame, name: str, default: bool) -> pd.Series:
    if name not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=bool)
    values = frame[name].map(_as_bool)
    return values.fillna(default).astype(bool)


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and math_is_nan(value)):
        return None
    if isinstance(value, (int, np.integer)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "closed"}:
        return True
    if normalized in {"false", "0", "no", "n", "open"}:
        return False
    return None


def _source_status_score(series: pd.Series) -> float:
    if series.empty:
        return 1.0
    bad = series.astype(str).str.strip().str.lower().isin(_BAD_SOURCE_STATUS)
    return float(1.0 - bad.mean())


_BAD_SOURCE_STATUS = frozenset({"bad", "error", "failed", "unavailable", "degraded"})


def _quality_level_is_degraded(series: pd.Series) -> bool:
    """Recognize explicit degraded quality levels while keeping unknown values visible only."""
    values = series.astype(str).str.strip().str.lower()
    return bool(values.isin(_BAD_SOURCE_STATUS).any())


def _normalized_utc_day(value: pd.Timestamp | None) -> pd.Timestamp | None:
    if value is None:
        return None
    timestamp = pd.Timestamp(value)
    timestamp = (
        timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    )
    return timestamp.normalize()


def _has_anomaly(series: pd.Series) -> bool:
    for value in series:
        if value is None:
            continue
        if isinstance(value, (int, float, np.number)):
            if not math_is_nan(value) and float(value) != 0.0:
                return True
        elif str(value).strip().lower() not in {"", "0", "none", "[]"}:
            return True
    return False


def math_is_nan(value: Any) -> bool:
    try:
        return bool(np.isnan(value))
    except TypeError:
        return False
