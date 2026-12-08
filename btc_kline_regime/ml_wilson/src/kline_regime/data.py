from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]

OUTPUT_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
]


def _utc_ms(value: str | pd.Timestamp) -> int:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return int(timestamp.timestamp() * 1000)


def _request_json(url: str, retries: int = 5) -> object:
    error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "kline-regime-predict/1.0"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if isinstance(payload, dict) and "code" in payload:
                raise RuntimeError(f"Binance error {payload}")
            return payload
        except Exception as exc:  # network failures are retried with a short backoff
            error = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Unable to download Binance data after {retries} attempts") from error


def download_binance_klines(
    symbol: str,
    interval: str,
    start_date: str,
    end_date: str,
    base_url: str = "https://data-api.binance.vision",
) -> pd.DataFrame:
    """Download public Binance klines using the official unauthenticated REST mirror."""

    start_ms = _utc_ms(start_date)
    end_ms = _utc_ms(pd.Timestamp(end_date) + pd.Timedelta(days=1)) - 1
    cursor = start_ms
    rows: list[list[object]] = []

    while cursor <= end_ms:
        query = urllib.parse.urlencode(
            {
                "symbol": symbol.upper(),
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            }
        )
        payload = _request_json(f"{base_url}/api/v3/klines?{query}")
        if not isinstance(payload, list) or not payload:
            break
        rows.extend(payload)
        last_open_time = int(payload[-1][0])
        next_cursor = last_open_time + 1
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        cursor = next_cursor
        if len(payload) < 1000:
            break
        time.sleep(0.05)

    if not rows:
        raise RuntimeError(f"No Binance klines returned for {symbol} {interval}")

    frame = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    frame["date"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trades",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    ]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    frame = frame[OUTPUT_COLUMNS].drop_duplicates("date").sort_values("date").reset_index(drop=True)
    requested_start = pd.Timestamp(start_date)
    requested_end = pd.Timestamp(end_date)
    frame = frame.loc[frame["date"].between(requested_start, requested_end)].copy()
    validate_ohlcv(frame, interval)
    return frame


def _pandas_frequency(interval: str) -> str:
    unit = interval[-1]
    value = interval[:-1]
    mapping = {"m": "min", "h": "h", "d": "D", "w": "W"}
    if unit not in mapping or not value.isdigit():
        raise ValueError(f"Unsupported interval for continuity validation: {interval}")
    return f"{value}{mapping[unit]}"


def validate_ohlcv(frame: pd.DataFrame, interval: str = "1d") -> None:
    missing = set(OUTPUT_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"OHLCV missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("OHLCV is empty")
    if frame["date"].duplicated().any():
        raise ValueError("OHLCV contains duplicate dates")
    expected = pd.date_range(
        frame["date"].min(),
        frame["date"].max(),
        freq=_pandas_frequency(interval),
    )
    missing_dates = expected.difference(pd.DatetimeIndex(frame["date"]))
    if len(missing_dates) and interval == "1d":
        raise ValueError(f"OHLCV has {len(missing_dates)} missing UTC dates")
    if frame[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("OHLC contains null values")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC contains non-positive values")
    if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("OHLC high is inconsistent")
    if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("OHLC low is inconsistent")


def load_or_download_ohlcv(
    cache_path: str | Path,
    symbol: str,
    interval: str,
    start_date: str,
    end_date: str,
    force: bool = False,
) -> pd.DataFrame:
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        frame = pd.read_csv(cache_path, parse_dates=["date"])
        validate_ohlcv(frame, interval)
        if frame["date"].max() >= pd.Timestamp(end_date):
            return frame.loc[frame["date"].between(start_date, end_date)].reset_index(drop=True)

    frame = download_binance_klines(symbol, interval, start_date, end_date)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    date_format = "%Y-%m-%d" if interval == "1d" else "%Y-%m-%d %H:%M:%S"
    frame.to_csv(cache_path, index=False, date_format=date_format)
    return frame


def load_labels(path: str | Path) -> pd.DataFrame:
    labels = pd.read_csv(path, encoding="utf-8-sig")
    required = {"as_of_date_utc", "regime_code", "segment_id", "calculation_version"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"Labels missing columns: {sorted(missing)}")
    labels["date"] = pd.to_datetime(labels["as_of_date_utc"], errors="raise")
    labels = labels.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return labels
