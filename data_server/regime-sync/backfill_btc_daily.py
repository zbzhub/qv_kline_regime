#!/usr/bin/env python3
"""Backfill closed BTCUSDT spot daily K-lines into the local stable-regime table."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import psycopg

TABLE = "public.quant_btc_kline_regime_stable"
DEFAULT_START = date(2021, 1, 1)
CANONICAL_RELATIVE_ROOT = Path("kline/binance/spot/1d/BTCUSDT")


def required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def requested_end_date() -> date:
    configured = os.environ.get("BTC_KLINE_BACKFILL_END")
    if configured:
        return date.fromisoformat(configured)
    return datetime.now(UTC).date() - timedelta(days=1)


def daily_path(canonical_root: Path, as_of_date: date) -> Path:
    return (
        canonical_root
        / CANONICAL_RELATIVE_ROOT
        / f"{as_of_date:%Y}"
        / f"{as_of_date:%m}"
        / f"BTCUSDT-1d-{as_of_date:%Y-%m-%d}.parquet"
    )


def date_range(start: date, end: date) -> list[date]:
    if end < start:
        return []
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def read_daily_bar(path: Path, expected_date: date) -> tuple[Any, ...]:
    frame = pl.read_parquet(path).filter(
        (pl.col("exchange") == "binance")
        & (pl.col("market") == "spot")
        & (pl.col("symbol") == "BTCUSDT")
        & (pl.col("interval") == "1d")
        & pl.col("is_closed")
    )
    if frame.height != 1:
        raise ValueError(f"Expected one closed BTCUSDT spot 1d row in {path}, got {frame.height}")
    row = frame.row(0, named=True)
    observed_date = datetime.fromtimestamp(int(row["open_time"]) / 1000, UTC).date()
    if observed_date != expected_date:
        raise ValueError(
            f"K-line date mismatch for {path}: expected {expected_date}, got {observed_date}"
        )
    prices = [float(row[name]) for name in ("open", "high", "low", "close")]
    if min(prices) <= 0 or prices[2] > min(prices[0], prices[1], prices[3]):
        raise ValueError(f"Invalid OHLC values in {path}")
    if prices[1] < max(prices[0], prices[2], prices[3]):
        raise ValueError(f"Invalid OHLC values in {path}")
    return (
        expected_date,
        int(row["open_time"]),
        int(row["close_time"]),
        *prices,
        float(row["volume"]),
        float(row["quote_volume"]),
        int(row["trade_count"]),
        float(row["taker_buy_volume"]),
        float(row["taker_buy_quote_volume"]),
    )


def missing_dates(connection: psycopg.Connection, end: date) -> list[date]:
    minimum = connection.execute(
        f"SELECT min(as_of_date) FROM {TABLE}"
    ).fetchone()[0]
    configured_start = date.fromisoformat(
        os.environ.get("BTC_KLINE_BACKFILL_START", DEFAULT_START.isoformat())
    )
    start = max(minimum or configured_start, configured_start)
    complete = {
        row[0]
        for row in connection.execute(
            f"""
            SELECT as_of_date
            FROM {TABLE}
            WHERE as_of_date BETWEEN %s AND %s
              AND open IS NOT NULL
              AND high IS NOT NULL
              AND low IS NOT NULL
              AND close IS NOT NULL
              AND is_closed
            """,
            (start, end),
        ).fetchall()
    }
    return [value for value in date_range(start, end) if value not in complete]


def upsert_bars(connection: psycopg.Connection, rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    with connection.cursor() as cursor:
        cursor.executemany(
            f"""
            INSERT INTO {TABLE} (
              as_of_date, symbol, market, interval, open_time, close_time,
              open, high, low, close, volume, quote_volume, trade_count,
              taker_buy_volume, taker_buy_quote_volume, is_closed,
              regime_state, regime_source, updated_at
            ) VALUES (
              %s, 'BTCUSDT', 'spot', '1d', %s, %s,
              %s, %s, %s, %s, %s, %s, %s, %s, %s, true,
              NULL, 'unassigned', now()
            )
            ON CONFLICT (as_of_date) DO UPDATE SET
              symbol = EXCLUDED.symbol,
              market = EXCLUDED.market,
              interval = EXCLUDED.interval,
              open_time = EXCLUDED.open_time,
              close_time = EXCLUDED.close_time,
              open = EXCLUDED.open,
              high = EXCLUDED.high,
              low = EXCLUDED.low,
              close = EXCLUDED.close,
              volume = EXCLUDED.volume,
              quote_volume = EXCLUDED.quote_volume,
              trade_count = EXCLUDED.trade_count,
              taker_buy_volume = EXCLUDED.taker_buy_volume,
              taker_buy_quote_volume = EXCLUDED.taker_buy_quote_volume,
              is_closed = EXCLUDED.is_closed,
              updated_at = now()
            """,
            rows,
        )


def write_status(payload: dict[str, Any]) -> None:
    path = Path(os.environ.get("BTC_KLINE_BACKFILL_STATUS_PATH", "/state/btc-kline-backfill-status.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> int:
    started_at = datetime.now(UTC)
    canonical_root = Path(required_env("CANONICAL_ROOT"))
    end = requested_end_date()
    with psycopg.connect(required_env("TARGET_REGIME_PG_DSN"), connect_timeout=15) as connection:
        wanted = missing_dates(connection, end)
        available: list[tuple[Any, ...]] = []
        absent: list[str] = []
        for as_of_date in wanted:
            path = daily_path(canonical_root, as_of_date)
            if not path.is_file():
                absent.append(str(path))
                continue
            available.append(read_daily_bar(path, as_of_date))
        upsert_bars(connection, available)
        row_count, kline_count, unlabeled_count, maximum = connection.execute(
            f"""
            SELECT
              count(*),
              count(*) FILTER (WHERE open IS NOT NULL AND close IS NOT NULL),
              count(*) FILTER (WHERE regime_state IS NULL),
              max(as_of_date)
            FROM {TABLE}
            """
        ).fetchone()
    payload = {
        "schema_version": "1.0",
        "status": "partial" if absent else "success",
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "target_table": TABLE,
        "canonical_root": str(canonical_root / CANONICAL_RELATIVE_ROOT),
        "requested_end": end,
        "missing_before": len(wanted),
        "inserted_or_filled": len(available),
        "missing_file_count": len(absent),
        "missing_files_sample": absent[:20],
        "row_count": row_count,
        "kline_count": kline_count,
        "unlabeled_count": unlabeled_count,
        "max_date": maximum,
    }
    write_status(payload)
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str))
    return 1 if absent else 0


if __name__ == "__main__":
    raise SystemExit(main())
