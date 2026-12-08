from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/{product}/candles"
DAY = timedelta(days=1)


def download_coinbase_daily_klines(
    *,
    product: str = "BTC-USD",
    start: str = "2015-07-20",
    end: str,
    chunk_days: int = 250,
    retries: int = 4,
) -> pd.DataFrame:
    """Download continuous UTC daily Coinbase candles in API-sized chunks."""
    start_time = _utc_day(start)
    end_time = _utc_day(end)
    if start_time >= end_time:
        raise ValueError("Coinbase start must be earlier than end")
    if not 1 <= chunk_days <= 299:
        raise ValueError("chunk_days must be between 1 and 299")

    rows: dict[pd.Timestamp, list[float]] = {}
    cursor = start_time
    while cursor <= end_time:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_time)
        query = urlencode(
            {
                "granularity": 86_400,
                "start": cursor.isoformat().replace("+00:00", "Z"),
                "end": (chunk_end + DAY).isoformat().replace("+00:00", "Z"),
            }
        )
        url = f"{COINBASE_CANDLES_URL.format(product=product)}?{query}"
        payload = _read_json(url, retries=retries)
        if not isinstance(payload, list):
            raise ValueError(f"unexpected Coinbase response for {cursor.date()}: {payload!r}")
        for candle in payload:
            if not isinstance(candle, list) or len(candle) < 6:
                raise ValueError(f"invalid Coinbase candle: {candle!r}")
            timestamp = pd.to_datetime(int(candle[0]), unit="s", utc=True)
            if start_time <= timestamp <= end_time:
                rows[timestamp] = [float(value) for value in candle[1:6]]
        cursor = chunk_end + DAY
        time.sleep(0.12)

    if not rows:
        raise ValueError("Coinbase returned no daily candles")
    frame = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["low", "high", "open", "close", "volume"],
    )
    frame.index.name = "timestamp"
    frame = frame.reset_index().sort_values("timestamp", kind="stable").reset_index(drop=True)
    expected = pd.date_range(start_time, end_time, freq="D", tz="UTC")
    missing = expected.difference(frame["timestamp"])
    if len(missing):
        preview = ", ".join(item.date().isoformat() for item in missing[:5])
        raise ValueError(f"Coinbase daily history has missing dates: {preview}")
    frame["quote_volume"] = frame["volume"] * (frame[["open", "high", "low", "close"]].mean(axis=1))
    frame["trade_count"] = np.nan
    frame["is_closed"] = True
    frame["source_name"] = "coinbase_exchange_btc_usd"
    return frame


def build_coinbase_binance_composite(
    coinbase: pd.DataFrame,
    binance: pd.DataFrame,
    *,
    switch_date: str = "2020-01-01",
    overlap_days: int = 30,
) -> tuple[pd.DataFrame, dict[str, float | str | int]]:
    """Join Coinbase BTC-USD history to Binance BTCUSDT with an overlap scale check."""
    switch_time = _utc_day(switch_date)
    early = _prepare_source(coinbase, "coinbase_exchange_btc_usd")
    late = _prepare_source(binance, "binance_spot_btcusdt")
    overlap_end = switch_time + timedelta(days=overlap_days - 1)
    left_overlap = early.loc[early["timestamp"].between(switch_time, overlap_end)].set_index(
        "timestamp"
    )
    right_overlap = late.loc[late["timestamp"].between(switch_time, overlap_end)].set_index(
        "timestamp"
    )
    joined = left_overlap[["close"]].join(
        right_overlap[["close"]], how="inner", lsuffix="_coinbase", rsuffix="_binance"
    )
    if len(joined) < min(7, overlap_days):
        raise ValueError("not enough Coinbase/Binance overlap to validate the composite join")
    close_ratio = joined["close_binance"].div(joined["close_coinbase"])
    scale = float(close_ratio.median())
    ratio_dispersion = float((close_ratio / scale - 1.0).abs().median())
    for column in ("open", "high", "low", "close", "quote_volume"):
        early[column] = early[column] * scale

    combined = pd.concat(
        [early.loc[early["timestamp"] < switch_time], late.loc[late["timestamp"] >= switch_time]],
        ignore_index=True,
    ).sort_values("timestamp", kind="stable")
    combined = combined.drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    expected = pd.date_range(
        combined["timestamp"].iloc[0], combined["timestamp"].iloc[-1], freq="D", tz="UTC"
    )
    missing = expected.difference(combined["timestamp"])
    if len(missing):
        preview = ", ".join(item.date().isoformat() for item in missing[:5])
        raise ValueError(f"composite daily history has missing dates: {preview}")
    join_gap = float(
        combined.loc[combined["timestamp"].eq(switch_time), "open"].iloc[0]
        / combined.loc[combined["timestamp"].eq(switch_time - DAY), "close"].iloc[0]
        - 1.0
    )
    metadata: dict[str, float | str | int] = {
        "switch_date": switch_time.date().isoformat(),
        "coinbase_scale_to_binance": scale,
        "overlap_rows": len(joined),
        "overlap_median_absolute_relative_difference": ratio_dispersion,
        "join_overnight_gap": join_gap,
        "first_date": combined["timestamp"].iloc[0].date().isoformat(),
        "last_date": combined["timestamp"].iloc[-1].date().isoformat(),
        "rows": len(combined),
    }
    return combined, metadata


def _read_json(url: str, *, retries: int) -> object:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "btc-kline-regime/0.2 (+historical-research)",
        },
    )
    for attempt in range(retries):
        try:
            with urlopen(request, timeout=30) as response:  # noqa: S310
                return json.loads(response.read().decode("utf-8"))
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(0.8 * (2**attempt))
    raise RuntimeError("unreachable")


def _prepare_source(frame: pd.DataFrame, default_source: str) -> pd.DataFrame:
    output = frame.copy()
    output["timestamp"] = pd.to_datetime(output["timestamp"], utc=True, errors="raise")
    for column in ("open", "high", "low", "close", "volume"):
        output[column] = pd.to_numeric(output[column], errors="raise").astype(float)
    if "quote_volume" not in output:
        output["quote_volume"] = output["volume"] * output[["open", "high", "low", "close"]].mean(
            axis=1
        )
    if "trade_count" not in output:
        output["trade_count"] = np.nan
    if "is_closed" not in output:
        output["is_closed"] = True
    if "source_name" not in output:
        output["source_name"] = default_source
    columns = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
        "is_closed",
        "source_name",
    ]
    return output[columns].sort_values("timestamp", kind="stable").reset_index(drop=True)


def _utc_day(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(UTC)
    else:
        timestamp = timestamp.tz_convert(UTC)
    return timestamp.normalize()
