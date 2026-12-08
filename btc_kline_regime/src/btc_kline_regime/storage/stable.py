from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import pandas as pd

from ..calculation.models import RegimeState

STABLE_SCHEMA_MIGRATION = """
CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_stable (
    as_of_date date NOT NULL PRIMARY KEY,
    symbol varchar(16) NOT NULL DEFAULT 'BTCUSDT',
    market varchar(16) NOT NULL DEFAULT 'spot',
    interval varchar(8) NOT NULL DEFAULT '1d',
    open_price numeric(28, 10) NOT NULL,
    high_price numeric(28, 10) NOT NULL,
    low_price numeric(28, 10) NOT NULL,
    close_price numeric(28, 10) NOT NULL,
    volume numeric(30, 10) NOT NULL,
    is_closed boolean NOT NULL DEFAULT true,
    regime_state varchar(32),
    regime_ml varchar(32),
    regime_algorithm_1 varchar(32),
    regime_algorithm_2 varchar(32),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_btc_regime_stable_scope CHECK (
        symbol = 'BTCUSDT' AND market = 'spot' AND interval = '1d'
    ),
    CONSTRAINT ck_btc_regime_stable_closed CHECK (is_closed),
    CONSTRAINT ck_btc_regime_stable_ohlc CHECK (
        high_price >= low_price
        AND high_price >= open_price
        AND high_price >= close_price
        AND low_price <= open_price
        AND low_price <= close_price
    ),
    CONSTRAINT ck_btc_regime_stable_state CHECK (
        regime_state IS NULL OR regime_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_regime_stable_ml CHECK (
        regime_ml IS NULL OR regime_ml IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_regime_stable_algorithm_1 CHECK (
        regime_algorithm_1 IS NULL OR regime_algorithm_1 IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_regime_stable_algorithm_2 CHECK (
        regime_algorithm_2 IS NULL OR regime_algorithm_2 IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    )
);

ALTER TABLE public.quant_btc_kline_regime_stable
    ALTER COLUMN regime_state DROP NOT NULL;

ALTER TABLE public.quant_btc_kline_regime_stable
    ADD COLUMN IF NOT EXISTS regime_ml varchar(32),
    ADD COLUMN IF NOT EXISTS regime_algorithm_1 varchar(32),
    ADD COLUMN IF NOT EXISTS regime_algorithm_2 varchar(32);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_btc_regime_stable_ml'
          AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_stable
            ADD CONSTRAINT ck_btc_regime_stable_ml CHECK (
                regime_ml IS NULL OR regime_ml IN (
                    'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
                    'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
                )
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_btc_regime_stable_algorithm_1'
          AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_stable
            ADD CONSTRAINT ck_btc_regime_stable_algorithm_1 CHECK (
                regime_algorithm_1 IS NULL OR regime_algorithm_1 IN (
                    'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
                    'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
                )
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_btc_regime_stable_algorithm_2'
          AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_stable
            ADD CONSTRAINT ck_btc_regime_stable_algorithm_2 CHECK (
                regime_algorithm_2 IS NULL OR regime_algorithm_2 IN (
                    'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
                    'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
                )
            );
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS idx_btc_regime_stable_state_date
    ON public.quant_btc_kline_regime_stable (regime_state, as_of_date DESC);
"""

_INSERT_STABLE_BARS_SQL = """
INSERT INTO public.quant_btc_kline_regime_stable (
    as_of_date, symbol, market, interval,
    open_price, high_price, low_price, close_price, volume,
    is_closed, regime_state
) VALUES (
    %(as_of_date)s, 'BTCUSDT', 'spot', '1d',
    %(open_price)s, %(high_price)s, %(low_price)s, %(close_price)s, %(volume)s,
    true, NULL
)
ON CONFLICT (as_of_date) DO NOTHING
"""

_VALID_STATES = {state.value for state in RegimeState if state != RegimeState.DATA_UNAVAILABLE}
_ALGORITHM_COLUMNS = {"regime_algorithm_1", "regime_algorithm_2"}


def apply_stable_schema_migration(connection: Any) -> None:
    with connection.cursor() as cursor:
        cursor.execute(STABLE_SCHEMA_MIGRATION)


def stable_sync_start_date(connection: Any, *, default_start: date) -> date:
    """Return the earliest gap from the canonical start, else the next new date."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT MAX(as_of_date)
            FROM public.quant_btc_kline_regime_stable
            """
        )
        last_date = cursor.fetchone()[0]
        if last_date is None or last_date < default_start:
            return default_start
        cursor.execute(
            """
            SELECT MIN(candidate.day)::date
            FROM generate_series(%s::date, %s::date, INTERVAL '1 day') AS candidate(day)
            LEFT JOIN public.quant_btc_kline_regime_stable AS stable
              ON stable.as_of_date = candidate.day::date
            WHERE stable.as_of_date IS NULL
            """,
            (default_start, last_date),
        )
        missing_date = cursor.fetchone()[0]
    return missing_date or (last_date + timedelta(days=1))


def insert_missing_stable_bars(connection: Any, bars: pd.DataFrame) -> int:
    records = build_stable_bar_records(bars)
    if not records:
        return 0
    with connection.cursor() as cursor:
        cursor.executemany(_INSERT_STABLE_BARS_SQL, records)
        rowcount = getattr(cursor, "rowcount", -1)
    return int(rowcount) if rowcount is not None and rowcount >= 0 else len(records)


def build_stable_bar_records(bars: pd.DataFrame) -> list[dict[str, Any]]:
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"stable K-line input is missing columns: {sorted(missing)}")
    frame = bars.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    if "is_closed" in frame.columns and not frame["is_closed"].astype(bool).all():
        raise ValueError("stable K-line input contains an open daily candle")
    if frame[["open", "high", "low", "close", "volume"]].isna().any().any():
        raise ValueError("stable K-line input contains incomplete OHLCV values")
    records: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        records.append(
            {
                "as_of_date": pd.Timestamp(row.timestamp).date(),
                "open_price": _decimal(row.open),
                "high_price": _decimal(row.high),
                "low_price": _decimal(row.low),
                "close_price": _decimal(row.close),
                "volume": _decimal(row.volume),
            }
        )
    return records


def fetch_stable_days(connection: Any) -> list[dict[str, Any]]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT as_of_date, symbol, market, interval,
                   open_price, high_price, low_price, close_price, volume,
                   is_closed, regime_state, updated_at
            FROM public.quant_btc_kline_regime_stable
            ORDER BY as_of_date
            """
        )
        rows = cursor.fetchall()
    return [
        {
            "date": row[0].isoformat(),
            "symbol": row[1],
            "market": row[2],
            "interval": row[3],
            "open": float(row[4]),
            "high": float(row[5]),
            "low": float(row[6]),
            "close": float(row[7]),
            "volume": float(row[8]),
            "is_closed": bool(row[9]),
            "state": row[10],
            "updated_at": row[11].isoformat(),
        }
        for row in rows
    ]


def fetch_stable_annotation_days(connection: Any) -> list[dict[str, Any]]:
    """Read human and automated labels for the stable annotation page."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT as_of_date, symbol, market, interval,
                   open_price, high_price, low_price, close_price, volume,
                   is_closed, regime_state, regime_ml, regime_algorithm_1, updated_at
            FROM public.quant_btc_kline_regime_stable
            ORDER BY as_of_date
            """
        )
        rows = cursor.fetchall()
    return [
        {
            "date": row[0].isoformat(),
            "symbol": row[1],
            "market": row[2],
            "interval": row[3],
            "open": float(row[4]),
            "high": float(row[5]),
            "low": float(row[6]),
            "close": float(row[7]),
            "volume": float(row[8]),
            "is_closed": bool(row[9]),
            "state": row[10],
            "ml_state": row[11],
            "algorithm_1_state": row[12],
            "updated_at": row[13].isoformat(),
        }
        for row in rows
    ]


def fetch_stable_bars_frame(connection: Any, *, through_date: date) -> pd.DataFrame:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT as_of_date, open_price, high_price, low_price, close_price, volume,
                   is_closed
            FROM public.quant_btc_kline_regime_stable
            WHERE as_of_date <= %s
            ORDER BY as_of_date
            """,
            (through_date,),
        )
        rows = cursor.fetchall()
    if not rows:
        raise ValueError("stable table does not contain BTC daily K-lines through target date")
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime([row[0] for row in rows], utc=True),
            "open": [float(row[1]) for row in rows],
            "high": [float(row[2]) for row in rows],
            "low": [float(row[3]) for row in rows],
            "close": [float(row[4]) for row in rows],
            "volume": [float(row[5]) for row in rows],
            "is_closed": [bool(row[6]) for row in rows],
        }
    )


def insert_stable_algorithm_label(
    connection: Any,
    *,
    as_of_date: date,
    state: RegimeState | str,
    column: str,
) -> bool:
    if column not in _ALGORITHM_COLUMNS:
        raise ValueError(f"unsupported stable algorithm column: {column}")
    state_text = state.value if isinstance(state, RegimeState) else str(state)
    if state_text not in _VALID_STATES:
        raise ValueError(f"unsupported stable regime state: {state_text}")
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            UPDATE public.quant_btc_kline_regime_stable
            SET {column} = %s, updated_at = now()
            WHERE as_of_date = %s AND {column} IS NULL
            """,
            (state_text, as_of_date),
        )
        updated = int(cursor.rowcount)
    if updated > 1:
        raise RuntimeError("stable algorithm update changed more than one row")
    return updated == 1


def fetch_stable_algorithm_label(
    connection: Any,
    *,
    as_of_date: date,
    column: str,
) -> str | None:
    if column not in _ALGORITHM_COLUMNS:
        raise ValueError(f"unsupported stable algorithm column: {column}")
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            SELECT {column}
            FROM public.quant_btc_kline_regime_stable
            WHERE as_of_date = %s
            """,
            (as_of_date,),
        )
        row = cursor.fetchone()
    if row is None:
        raise ValueError(f"stable table does not contain target date: {as_of_date.isoformat()}")
    return None if row[0] is None else str(row[0])


def update_stable_labels(connection: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    start_date = _date_value(payload.get("start_date"), field="start_date")
    end_date = _date_value(payload.get("end_date"), field="end_date")
    if start_date > end_date:
        raise ValueError("start_date must not follow end_date")
    raw_state = payload.get("state")
    state = None if raw_state is None or raw_state == "" else str(raw_state).strip().upper()
    if state is not None and state not in _VALID_STATES:
        raise ValueError(f"unsupported stable regime state: {state}")
    expected_rows = (end_date - start_date).days + 1
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM public.quant_btc_kline_regime_stable
            WHERE as_of_date BETWEEN %s AND %s
            """,
            (start_date, end_date),
        )
        available_rows = int(cursor.fetchone()[0])
        if available_rows != expected_rows:
            raise ValueError("selected stable date range is incomplete or unavailable")
        cursor.execute(
            """
            UPDATE public.quant_btc_kline_regime_stable
            SET regime_state = %s, updated_at = now()
            WHERE as_of_date BETWEEN %s AND %s
            """,
            (state, start_date, end_date),
        )
        updated_rows = int(cursor.rowcount)
    return {
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "state": state,
        "updated_rows": updated_rows,
    }


def stable_payload(days: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    items = [dict(item) for item in days]
    if not items:
        raise ValueError("stable table does not contain BTC daily K-lines")
    sources = {
        "human": "state",
        "ml": "ml_state",
        "algorithm_1": "algorithm_1_state",
    }
    source_summary = {
        source: {
            "labeled_rows": sum(item.get(field) is not None for item in items),
            "unlabeled_rows": sum(item.get(field) is None for item in items),
        }
        for source, field in sources.items()
        if any(field in item for item in items)
    }
    return {
        "first_date": items[0]["date"],
        "last_date": items[-1]["date"],
        "rows": len(items),
        "unlabeled_rows": sum(item.get("state") is None for item in items),
        "source_summary": source_summary,
        "days": items,
    }


def _date_value(value: Any, *, field: str) -> date:
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must use YYYY-MM-DD") from exc


def _decimal(value: Any) -> Decimal:
    return Decimal(str(value))
