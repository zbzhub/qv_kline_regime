from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from btc_kline_regime.storage.config import load_postgres_settings
from btc_kline_regime.storage.postgres import connect_postgres

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIGRATION = ROOT / "sql" / "009_add_stable_regime_source_columns.sql"
SOURCE_COLUMNS = ("regime_ml", "regime_algorithm_1", "regime_algorithm_2")
SOURCE_CONSTRAINTS = (
    "ck_btc_regime_stable_ml",
    "ck_btc_regime_stable_algorithm_1",
    "ck_btc_regime_stable_algorithm_2",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Add nullable ML and algorithm labels to the stable BTC regime table"
    )
    parser.add_argument("--database-config", type=Path, required=True)
    parser.add_argument("--migration", type=Path, default=DEFAULT_MIGRATION)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    migration_sql = args.migration.read_text(encoding="utf-8")
    connection = connect_postgres(load_postgres_settings(args.database_config))
    try:
        with connection.cursor() as cursor:
            before = _stable_snapshot(cursor)
            cursor.execute(migration_sql)
            after = _stable_snapshot(cursor)
            columns = _source_column_metadata(cursor)
            constraints = _source_constraints(cursor)
            non_null_counts = _source_non_null_counts(cursor)

        if before != after:
            raise ValueError("additive migration changed existing stable rows or human labels")
        if set(columns) != set(SOURCE_COLUMNS):
            raise ValueError(f"source columns are incomplete: {columns}")
        for column, metadata in columns.items():
            if metadata != {"data_type": "character varying", "is_nullable": "YES"}:
                raise ValueError(f"unexpected definition for {column}: {metadata}")
        if set(constraints) != set(SOURCE_CONSTRAINTS):
            raise ValueError(f"source constraints are incomplete: {constraints}")
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    print(
        json.dumps(
            {
                "table": "public.quant_btc_kline_regime_stable",
                "existing_data_unchanged": True,
                "snapshot": after,
                "columns": columns,
                "constraints": constraints,
                "non_null_counts": non_null_counts,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    return 0


def _stable_snapshot(cursor: Any) -> dict[str, Any]:
    cursor.execute(
        """
        SELECT COUNT(*), MIN(as_of_date), MAX(as_of_date),
               COUNT(regime_state), COUNT(DISTINCT regime_state)
        FROM public.quant_btc_kline_regime_stable
        """
    )
    rows, first_date, last_date, labeled_rows, distinct_states = cursor.fetchone()
    return {
        "rows": int(rows),
        "first_date": first_date,
        "last_date": last_date,
        "human_labeled_rows": int(labeled_rows),
        "human_distinct_states": int(distinct_states),
    }


def _source_column_metadata(cursor: Any) -> dict[str, dict[str, str]]:
    cursor.execute(
        """
        SELECT column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'quant_btc_kline_regime_stable'
          AND column_name = ANY(%s)
        """,
        (list(SOURCE_COLUMNS),),
    )
    return {
        row[0]: {"data_type": row[1], "is_nullable": row[2]}
        for row in cursor.fetchall()
    }


def _source_constraints(cursor: Any) -> dict[str, str]:
    cursor.execute(
        """
        SELECT conname, pg_get_constraintdef(oid)
        FROM pg_constraint
        WHERE conrelid = 'public.quant_btc_kline_regime_stable'::regclass
          AND conname = ANY(%s)
        """,
        (list(SOURCE_CONSTRAINTS),),
    )
    return dict(cursor.fetchall())


def _source_non_null_counts(cursor: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for column in SOURCE_COLUMNS:
        cursor.execute(
            f"""
            SELECT COUNT(*)
            FROM public.quant_btc_kline_regime_stable
            WHERE {column} IS NOT NULL
            """
        )
        counts[column] = int(cursor.fetchone()[0])
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
