"""Mirror the authoritative BTC K-line regime table into the research database."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import psycopg

STATES = (
    "CHOPPY_DOWN",
    "CHOPPY_UP",
    "NARROW_RANGE",
    "UNILATERAL_DOWN",
    "UNILATERAL_UP",
    "WIDE_RANGE",
)
SOURCE_TABLE = "public.quant_btc_kline_regime_stable"
TARGET_TABLE = "public.quant_btc_kline_regime_stable"
LOCK_ID = 717_871_763


@dataclass(frozen=True, slots=True)
class SourceRegimeSnapshot:
    rows: list[tuple[date, str]]
    source_updated_at: datetime | None
    kline_rows: list[tuple[date, float, float, float, float, float]] | None = None
    label_rows: list[
        tuple[date, str | None, str | None, str | None, str | None]
    ] | None = None


def required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def normalize(rows: list[tuple[date, str]]) -> list[tuple[date, str]]:
    if not rows:
        raise ValueError("Source regime table returned no rows")
    normalized: list[tuple[date, str]] = []
    seen: set[date] = set()
    for as_of_date, raw_state in rows:
        state = str(raw_state).strip().upper()
        if as_of_date is None or not state:
            raise ValueError("Source regime table contains null values")
        if as_of_date in seen:
            raise ValueError(
                f"Source regime table contains duplicate date: {as_of_date}"
            )
        if state not in STATES:
            raise ValueError(f"Source regime table contains unknown state: {state}")
        seen.add(as_of_date)
        normalized.append((as_of_date, state))
    return sorted(normalized)


def normalize_optional_state(raw_state: object) -> str | None:
    if raw_state is None:
        return None
    state = str(raw_state).strip().upper()
    if not state or state == "NONE":
        return None
    if state not in STATES:
        raise ValueError(f"Source regime table contains unknown state: {state}")
    return state


def digest(rows: list[tuple[date, str]]) -> str:
    payload = json.dumps(
        [(value.isoformat(), state) for value, state in rows],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def status_payload(
    *,
    status: str,
    started_at: datetime,
    snapshot: SourceRegimeSnapshot | None = None,
    error: Exception | None = None,
) -> dict[str, Any]:
    completed_at = datetime.now(UTC)
    payload: dict[str, Any] = {
        "schema_version": "1.4",
        "status": status,
        "source_table": SOURCE_TABLE,
        "source_primary_key": ["as_of_date"],
        "source_state_column": "regime_state",
        "source_effective_state_expression": (
            "COALESCE(regime_state, regime_algorithm_1, regime_ml, "
            "regime_algorithm_2)"
        ),
        "source_label_columns": [
            "regime_state",
            "regime_ml",
            "regime_algorithm_1",
            "regime_algorithm_2",
        ],
        "source_filters": {
            "symbol": "BTCUSDT",
            "market": "spot",
            "interval": "1d",
            "is_closed": True,
        },
        "target_table": TARGET_TABLE,
        "target_state_column": "regime_state",
        "target_label_columns": [
            "regime_state",
            "regime_ml",
            "regime_algorithm_1",
            "regime_algorithm_2",
        ],
        "manual_labels_preserved": True,
        "local_kline_only_dates_preserved": True,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "duration_seconds": round((completed_at - started_at).total_seconds(), 3),
    }
    if snapshot is not None:
        rows = snapshot.rows
        counts = Counter(state for _, state in rows)
        payload.update(
            {
                "source_updated_at": (
                    snapshot.source_updated_at.isoformat()
                    if snapshot.source_updated_at is not None
                    else None
                ),
                "row_count": len(rows),
                "min_date": rows[0][0].isoformat(),
                "max_date": rows[-1][0].isoformat(),
                "state_counts": {state: counts.get(state, 0) for state in STATES},
                "content_hash": digest(rows),
            }
        )
    if error is not None:
        payload["error_type"] = type(error).__name__
        payload["error"] = str(error)[:500]
    return payload


def write_status(payload: dict[str, Any]) -> None:
    path = Path(
        os.environ.get("REGIME_SYNC_STATUS_PATH", "/state/regime-sync-status.json")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        temp_path = Path(stream.name)
    temp_path.replace(path)


def fetch_source(dsn: str) -> SourceRegimeSnapshot:
    with psycopg.connect(dsn, connect_timeout=15) as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        source_rows = connection.execute(
            """
            SELECT
              as_of_date, regime_state, regime_ml,
              regime_algorithm_1, regime_algorithm_2, updated_at,
              open_price, high_price, low_price, close_price, volume
            FROM public.quant_btc_kline_regime_stable
            WHERE symbol = 'BTCUSDT'
              AND market = 'spot'
              AND interval = '1d'
              AND is_closed
            ORDER BY as_of_date
            """
        ).fetchall()
    labels: list[tuple[date, str | None, str | None, str | None, str | None]] = []
    effective_rows: list[tuple[date, str]] = []
    kline_rows: list[tuple[date, float, float, float, float, float]] = []
    for row in source_rows:
        regime_state = normalize_optional_state(row[1])
        regime_ml = normalize_optional_state(row[2])
        regime_algorithm_1 = normalize_optional_state(row[3])
        regime_algorithm_2 = normalize_optional_state(row[4])
        effective_state = (
            regime_state or regime_algorithm_1 or regime_ml or regime_algorithm_2
        )
        if effective_state is None:
            continue
        effective_rows.append((row[0], effective_state))
        labels.append(
            (
                row[0],
                regime_state,
                regime_ml,
                regime_algorithm_1,
                regime_algorithm_2,
            )
        )
        kline_rows.append(
            (
                row[0],
                float(row[6]),
                float(row[7]),
                float(row[8]),
                float(row[9]),
                float(row[10]),
            )
        )
    rows = normalize(effective_rows)
    return SourceRegimeSnapshot(
        rows=rows,
        source_updated_at=max(
            (row[5] for row in source_rows if row[5] is not None),
            default=None,
        ),
        kline_rows=kline_rows,
        label_rows=labels,
    )


def replace_target(dsn: str, snapshot: SourceRegimeSnapshot) -> None:
    rows = snapshot.rows
    kline_by_date = {row[0]: row[1:] for row in (snapshot.kline_rows or [])}
    label_by_date = {row[0]: row[1:] for row in (snapshot.label_rows or [])}
    staged_rows = [
        (
            as_of_date,
            state,
            *label_by_date.get(as_of_date, (None,) * 4),
            *kline_by_date.get(as_of_date, (None,) * 5),
        )
        for as_of_date, state in rows
    ]
    with psycopg.connect(dsn, connect_timeout=15) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
        connection.execute(
            """
            CREATE TEMP TABLE regime_stage (
                as_of_date date PRIMARY KEY,
                stable_state text NOT NULL,
                regime_state text,
                regime_ml text,
                regime_algorithm_1 text,
                regime_algorithm_2 text,
                open double precision,
                high double precision,
                low double precision,
                close double precision,
                volume double precision
            ) ON COMMIT DROP
            """
        )
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO regime_stage (
                  as_of_date, stable_state,
                  regime_state, regime_ml, regime_algorithm_1, regime_algorithm_2,
                  open, high, low, close, volume
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                staged_rows,
            )
        connection.execute(
            """
            INSERT INTO public.quant_btc_kline_regime_stable (
              as_of_date, symbol, market, interval,
              open, high, low, close, volume, is_closed,
              regime_state, regime_ml, regime_algorithm_1, regime_algorithm_2,
              regime_source
            )
            SELECT
              as_of_date, 'BTCUSDT', 'spot', '1d',
              open, high, low, close, volume, true,
              stable_state, regime_ml, regime_algorithm_1, regime_algorithm_2,
              'remote'
            FROM regime_stage
            ON CONFLICT (as_of_date) DO UPDATE
            SET
              symbol = EXCLUDED.symbol,
              market = EXCLUDED.market,
              interval = EXCLUDED.interval,
              open = COALESCE(EXCLUDED.open, quant_btc_kline_regime_stable.open),
              high = COALESCE(EXCLUDED.high, quant_btc_kline_regime_stable.high),
              low = COALESCE(EXCLUDED.low, quant_btc_kline_regime_stable.low),
              close = COALESCE(EXCLUDED.close, quant_btc_kline_regime_stable.close),
              volume = COALESCE(EXCLUDED.volume, quant_btc_kline_regime_stable.volume),
              is_closed = true,
              regime_state = CASE
                WHEN quant_btc_kline_regime_stable.regime_source = 'manual'
                  THEN quant_btc_kline_regime_stable.regime_state
                ELSE EXCLUDED.regime_state
              END,
              regime_ml = EXCLUDED.regime_ml,
              regime_algorithm_1 = EXCLUDED.regime_algorithm_1,
              regime_algorithm_2 = EXCLUDED.regime_algorithm_2,
              regime_source = CASE
                WHEN quant_btc_kline_regime_stable.regime_source = 'manual'
                  THEN 'manual'
                ELSE 'remote'
              END,
              annotated_by = CASE
                WHEN quant_btc_kline_regime_stable.regime_source = 'manual'
                  THEN quant_btc_kline_regime_stable.annotated_by
                ELSE NULL
              END,
              annotated_at = CASE
                WHEN quant_btc_kline_regime_stable.regime_source = 'manual'
                  THEN quant_btc_kline_regime_stable.annotated_at
                ELSE NULL
              END,
              updated_at = now()
            """
        )
        invalid_count = connection.execute(
            """
            SELECT count(*)
            FROM regime_stage AS stage
            LEFT JOIN public.quant_btc_kline_regime_stable AS target
              USING (as_of_date)
            WHERE target.as_of_date IS NULL
               OR (
                 target.regime_source <> 'manual'
                 AND target.regime_state IS DISTINCT FROM stage.stable_state
               )
               OR target.regime_ml IS DISTINCT FROM stage.regime_ml
               OR target.regime_algorithm_1 IS DISTINCT FROM stage.regime_algorithm_1
               OR target.regime_algorithm_2 IS DISTINCT FROM stage.regime_algorithm_2
               OR target.open IS NULL
               OR target.high IS NULL
               OR target.low IS NULL
               OR target.close IS NULL
               OR target.volume IS NULL
            """
        ).fetchone()[0]
        if invalid_count:
            raise RuntimeError(
                "Target verification did not preserve manual labels or match remote states"
            )


def main() -> int:
    started_at = datetime.now(UTC)
    snapshot: SourceRegimeSnapshot | None = None
    try:
        snapshot = fetch_source(required_env("SOURCE_REGIME_PG_DSN"))
        replace_target(required_env("TARGET_REGIME_PG_DSN"), snapshot)
        payload = status_payload(
            status="success",
            started_at=started_at,
            snapshot=snapshot,
        )
        write_status(payload)
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as exc:  # noqa: BLE001 - persist every operational failure to status
        payload = status_payload(
            status="failed",
            started_at=started_at,
            snapshot=snapshot,
            error=exc,
        )
        with suppress(Exception):
            write_status(payload)
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
