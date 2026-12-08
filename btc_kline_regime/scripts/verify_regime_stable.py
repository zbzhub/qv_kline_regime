from __future__ import annotations

import argparse
import json
from pathlib import Path

from btc_kline_regime.storage.config import load_postgres_settings
from btc_kline_regime.storage.postgres import connect_postgres

EXPECTED_COLUMNS = (
    "as_of_date",
    "symbol",
    "market",
    "interval",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "volume",
    "is_closed",
    "regime_state",
    "regime_ml",
    "regime_algorithm_1",
    "regime_algorithm_2",
    "created_at",
    "updated_at",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the canonical BTC regime table")
    parser.add_argument("--database-config", type=Path, required=True)
    args = parser.parse_args()

    connection = connect_postgres(load_postgres_settings(args.database_config))
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'quant_btc_kline_regime_stable'
                ORDER BY ordinal_position
                """
            )
            columns = tuple(row[0] for row in cursor.fetchall())
            cursor.execute(
                """
                SELECT COUNT(*), MIN(as_of_date), MAX(as_of_date),
                       COUNT(DISTINCT regime_state),
                       COUNT(*) FILTER (
                           WHERE open_price IS NULL OR high_price IS NULL
                              OR low_price IS NULL OR close_price IS NULL
                              OR volume IS NULL OR NOT is_closed
                       )
                FROM public.quant_btc_kline_regime_stable
                """
            )
            rows, first_date, last_date, state_count, invalid_kline_rows = (
                cursor.fetchone()
            )
            cursor.execute(
                """
                SELECT regime_state, COUNT(*)
                FROM public.quant_btc_kline_regime_stable
                GROUP BY regime_state
                ORDER BY regime_state
                """
            )
            state_counts = dict(cursor.fetchall())

        if set(columns) != set(EXPECTED_COLUMNS):
            raise ValueError(f"unexpected stable table columns: {columns}")
        expected_days = (last_date - first_date).days + 1
        if int(rows) != expected_days:
            raise ValueError(
                f"stable table is not continuous: rows={rows}, expected_days={expected_days}"
            )
        if int(state_count) != 6:
            raise ValueError("stable table does not contain all six states")
        if int(invalid_kline_rows):
            raise ValueError("stable table contains incomplete or open K-lines")
    finally:
        connection.close()

    print(
        json.dumps(
            {
                "table": "public.quant_btc_kline_regime_stable",
                "columns": columns,
                "rows": int(rows),
                "first_date": first_date,
                "last_date": last_date,
                "continuous_days": expected_days,
                "state_counts": state_counts,
                "invalid_kline_rows": int(invalid_kline_rows),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
