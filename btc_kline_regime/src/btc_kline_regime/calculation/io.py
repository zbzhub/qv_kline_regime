from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from .validation import DataValidationError, canonicalize_columns

FILTER_COLUMN_CANDIDATES = {
    "symbol": ("symbol", "ticker"),
    "exchange": ("exchange",),
    "business_type": ("businessType", "business_type", "market"),
}


def load_daily_bars(
    path: str | Path,
    *,
    symbol: str | None = None,
    exchange: str | None = None,
    business_type: str | None = None,
    input_frequency: str = "auto",
) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.suffix.lower() in {".parquet", ".pq"}:
        frame = _read_parquet(source, symbol=symbol, exchange=exchange, business_type=business_type)
    elif source.suffix.lower() in {".csv", ".txt"}:
        # The persisted incremental cache must round-trip OHLC floats exactly; otherwise
        # a harmless CSV reload looks like a historical data revision to the state digest.
        frame = pd.read_csv(source, float_precision="round_trip")
        frame = _filter_pandas(frame, symbol=symbol, exchange=exchange, business_type=business_type)
    else:
        raise ValueError(f"unsupported input format: {source.suffix}")
    if frame.empty:
        raise DataValidationError("input filters returned no rows")

    frame = canonicalize_columns(frame)
    if "timestamp" not in frame.columns:
        raise DataValidationError("cannot identify timestamp column")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")

    frequency = input_frequency.lower()
    if frequency == "auto":
        frequency = infer_frequency(frame["timestamp"])
    if frequency in {"1h", "hour", "hourly"}:
        return aggregate_hourly_to_daily(frame)
    if frequency in {"1d", "day", "daily"}:
        return frame.reset_index(drop=True)
    raise ValueError(f"unsupported input frequency: {input_frequency}")


def infer_frequency(timestamps: pd.Series) -> str:
    ordered = pd.Series(pd.DatetimeIndex(timestamps).sort_values().unique())
    if len(ordered) < 2:
        raise DataValidationError("cannot infer frequency from fewer than two timestamps")
    median_seconds = ordered.diff().dropna().dt.total_seconds().median()
    if median_seconds <= 2 * 3600:
        return "1h"
    if 20 * 3600 <= median_seconds <= 28 * 3600:
        return "1d"
    raise DataValidationError(f"unsupported inferred frequency: {median_seconds} seconds")


def aggregate_hourly_to_daily(frame: pd.DataFrame) -> pd.DataFrame:
    hourly = canonicalize_columns(frame)
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(hourly.columns)
    if missing:
        raise DataValidationError(f"hourly input is missing columns: {sorted(missing)}")
    if "is_closed" not in hourly.columns:
        hourly["is_closed"] = True
    if "volume" not in hourly.columns:
        hourly["volume"] = np.nan
    if "repaired" not in hourly.columns:
        hourly["repaired"] = False
    if "anomaly_flags" not in hourly.columns:
        hourly["anomaly_flags"] = 0
    if "source_status" not in hourly.columns:
        hourly["source_status"] = 0
    if "quality_level" not in hourly.columns:
        hourly["quality_level"] = 0

    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], utc=True, errors="coerce")
    hourly = hourly.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    if hourly["timestamp"].duplicated().any():
        raise DataValidationError("hourly input contains duplicate timestamps")
    hourly["day"] = hourly["timestamp"].dt.floor("D")

    grouped = hourly.groupby("day", sort=True)
    counts = grouped.size()
    complete_days = counts[counts == 24].index
    if len(complete_days) == 0:
        raise DataValidationError("no complete 24-hour UTC day is available")
    hourly = hourly.loc[hourly["day"].isin(complete_days)].copy()

    def aggregate_flags(values: pd.Series) -> int:
        result = 0
        for value in values:
            try:
                result |= int(value)
            except (TypeError, ValueError):
                if str(value).strip().lower() not in {"", "0", "none", "[]"}:
                    result |= 1
        return result

    aggregation = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": lambda values: values.sum(min_count=1),
        "is_closed": "all",
        "repaired": "any",
        "anomaly_flags": aggregate_flags,
        "source_status": "last",
        "quality_level": "max",
    }
    daily = hourly.groupby("day", sort=True).agg(aggregation).reset_index()
    daily = daily.rename(columns={"day": "timestamp"})
    return daily.reset_index(drop=True)


def _read_parquet(
    path: Path,
    *,
    symbol: str | None,
    exchange: str | None,
    business_type: str | None,
) -> pd.DataFrame:
    try:
        import polars as pl
    except ImportError:
        frame = pd.read_parquet(path)
        return _filter_pandas(frame, symbol=symbol, exchange=exchange, business_type=business_type)

    lazy = pl.scan_parquet(path)
    schema = lazy.collect_schema()
    names = set(schema.names())
    filters = {
        "symbol": symbol,
        "exchange": exchange,
        "business_type": business_type,
    }
    for filter_name, value in filters.items():
        if value is None:
            continue
        column = _find_column(names, FILTER_COLUMN_CANDIDATES[filter_name])
        if column is None:
            raise DataValidationError(f"cannot apply {filter_name} filter; column missing")
        lazy = lazy.filter(pl.col(column).cast(pl.String) == str(value))

    wanted = {
        "timestamp",
        "datetime",
        "date",
        "open_time",
        "start_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "is_closed",
        "confirm",
        "repaired",
        "anomaly_flags",
        "source_status",
        "quality_level",
        "validation_version",
    }
    selected = [name for name in schema.names() if name in wanted]
    if not selected:
        raise DataValidationError("parquet has none of the supported K-line columns")
    return lazy.select(selected).collect(engine="streaming").to_pandas()


def _filter_pandas(
    frame: pd.DataFrame,
    *,
    symbol: str | None,
    exchange: str | None,
    business_type: str | None,
) -> pd.DataFrame:
    filtered = frame
    values = {
        "symbol": symbol,
        "exchange": exchange,
        "business_type": business_type,
    }
    names = set(str(column) for column in filtered.columns)
    for key, value in values.items():
        if value is None:
            continue
        column = _find_column(names, FILTER_COLUMN_CANDIDATES[key])
        if column is None:
            raise DataValidationError(f"cannot apply {key} filter; column missing")
        filtered = filtered.loc[filtered[column].astype(str) == str(value)]
    return filtered.copy()


def _find_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    mapping = {str(column).lower(): str(column) for column in columns}
    for candidate in candidates:
        match = mapping.get(candidate.lower())
        if match:
            return match
    return None
