from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

SPOT_MARKET_DATA_URL = "https://data-api.binance.vision/api/v3/klines"
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
INTERVAL_MS = {"1h": HOUR_MS, "1d": DAY_MS}


class BinanceDownloadError(RuntimeError):
    pass


def download_spot_daily_klines(
    *,
    symbol: str = "BTCUSDT",
    start: str | datetime = "2020-01-01",
    end: str | datetime | None = None,
    base_url: str = SPOT_MARKET_DATA_URL,
    timeout: float = 20.0,
    max_retries: int = 5,
) -> pd.DataFrame:
    return download_spot_klines(
        symbol=symbol,
        interval="1d",
        start=start,
        end=end,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    )


def download_spot_hourly_klines(
    *,
    symbol: str = "BTCUSDT",
    start: str | datetime = "2020-01-01",
    end: str | datetime | None = None,
    base_url: str = SPOT_MARKET_DATA_URL,
    timeout: float = 20.0,
    max_retries: int = 5,
) -> pd.DataFrame:
    return download_spot_klines(
        symbol=symbol,
        interval="1h",
        start=start,
        end=end,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    )


def download_spot_klines(
    *,
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    start: str | datetime = "2020-01-01",
    end: str | datetime | None = None,
    base_url: str = SPOT_MARKET_DATA_URL,
    timeout: float = 20.0,
    max_retries: int = 5,
) -> pd.DataFrame:
    if interval not in INTERVAL_MS:
        raise ValueError(f"unsupported Binance interval: {interval}")
    start_ms = _to_milliseconds(start)
    end_ms = _to_milliseconds(end or datetime.now(UTC))
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    rows: list[list[object]] = []
    cursor = start_ms

    while cursor <= end_ms:
        params = urllib.parse.urlencode(
            {
                "symbol": symbol.upper(),
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            }
        )
        payload = _request_json(f"{base_url}?{params}", timeout=timeout, max_retries=max_retries)
        if not isinstance(payload, list):
            raise BinanceDownloadError(f"unexpected Binance response: {payload!r}")
        if not payload:
            break
        rows.extend(payload)
        last_open = int(payload[-1][0])
        next_cursor = last_open + INTERVAL_MS[interval]
        if next_cursor <= cursor:
            raise BinanceDownloadError("Binance pagination did not advance")
        cursor = next_cursor
        if len(payload) < 1000:
            break

    columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trade_count",
        "taker_buy_volume",
        "taker_buy_quote_volume",
        "ignore",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        raise BinanceDownloadError("Binance returned no K-lines")
    frame = frame.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time")
    frame["timestamp"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    frame["is_closed"] = frame["close_time"].astype("int64") < now_ms
    frame = frame.loc[frame["is_closed"]].copy()
    for column in (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_volume",
        "taker_buy_quote_volume",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["quality_level"] = 0
    frame["anomaly_flags"] = 0
    frame["repaired"] = False
    frame["source_status"] = 0
    frame["validation_version"] = f"binance_spot_{interval}_download_v1"
    return frame[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trade_count",
            "is_closed",
            "quality_level",
            "anomaly_flags",
            "repaired",
            "source_status",
            "validation_version",
        ]
    ].reset_index(drop=True)


def save_binance_csv(frame: pd.DataFrame, output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    return path


def _request_json(url: str, *, timeout: float, max_retries: int) -> object:
    headers = {"User-Agent": "btc-kline-regime/0.1"}
    for attempt in range(max_retries + 1):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            retryable = exc.code in {418, 429, 500, 502, 503, 504}
            if not retryable or attempt >= max_retries:
                body = exc.read().decode("utf-8", errors="replace")
                raise BinanceDownloadError(f"Binance HTTP {exc.code}: {body}") from exc
            retry_after = exc.headers.get("Retry-After")
            wait_seconds = float(retry_after) if retry_after else min(2**attempt, 30)
            time.sleep(wait_seconds)
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt >= max_retries:
                raise BinanceDownloadError(f"Binance request failed: {exc}") from exc
            time.sleep(min(2**attempt, 30))
    raise BinanceDownloadError("Binance request failed after retries")


def _to_milliseconds(value: str | datetime) -> int:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return int(timestamp.timestamp() * 1000)
