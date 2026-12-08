from __future__ import annotations

import argparse
import json
from pathlib import Path

from btc_kline_regime.storage.config import load_postgres_settings
from btc_kline_regime.storage.postgres import connect_postgres

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA = ROOT / "sql" / "007_create_quant_btc_kline_regime_stable.sql"
DEFAULT_NULLABLE_MIGRATION = ROOT / "sql" / "008_allow_null_stable_regime_state.sql"
DEFAULT_SOURCE_COLUMNS_MIGRATION = ROOT / "sql" / "009_add_stable_regime_source_columns.sql"

_INSERT_STABLE_SQL = """
INSERT INTO public.quant_btc_kline_regime_stable (
    as_of_date, symbol, market, interval,
    open_price, high_price, low_price, close_price, volume,
    is_closed, regime_state
)
SELECT
    as_of_date, symbol, market, interval,
    open_price, high_price, low_price, close_price, volume,
    is_closed, stable_state
FROM public.quant_btc_kline_regime
WHERE model_algorithm = %s
ORDER BY as_of_date
"""

_DIFFERENCE_COUNT_SQL = """
WITH source AS (
    SELECT
        as_of_date, symbol, market, interval,
        open_price, high_price, low_price, close_price, volume,
        is_closed, stable_state AS regime_state
    FROM public.quant_btc_kline_regime
    WHERE model_algorithm = %s
)
SELECT COUNT(*)
FROM source
FULL OUTER JOIN public.quant_btc_kline_regime_stable AS target
    USING (as_of_date)
WHERE source.as_of_date IS NULL
   OR target.as_of_date IS NULL
   OR source.symbol IS DISTINCT FROM target.symbol
   OR source.market IS DISTINCT FROM target.market
   OR source.interval IS DISTINCT FROM target.interval
   OR source.open_price IS DISTINCT FROM target.open_price
   OR source.high_price IS DISTINCT FROM target.high_price
   OR source.low_price IS DISTINCT FROM target.low_price
   OR source.close_price IS DISTINCT FROM target.close_price
   OR source.volume IS DISTINCT FROM target.volume
   OR source.is_closed IS DISTINCT FROM target.is_closed
   OR source.regime_state IS DISTINCT FROM target.regime_state
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replace the canonical BTC regime table from one frozen source version"
    )
    parser.add_argument("--database-config", type=Path, required=True)
    parser.add_argument("--source-algorithm", required=True)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument(
        "--nullable-migration", type=Path, default=DEFAULT_NULLABLE_MIGRATION
    )
    parser.add_argument(
        "--source-columns-migration",
        type=Path,
        default=DEFAULT_SOURCE_COLUMNS_MIGRATION,
    )
    parser.add_argument("--confirm-replace", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.confirm_replace:
        raise ValueError("stable table replacement requires --confirm-replace")
    algorithm = args.source_algorithm.lower()
    if not algorithm.startswith("v") or not algorithm[1:].isdigit():
        raise ValueError("source algorithm must use a major version such as v8")

    settings = load_postgres_settings(args.database_config)
    connection = connect_postgres(settings)
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*), MIN(as_of_date), MAX(as_of_date),
                       COUNT(DISTINCT calculation_version), MAX(calculation_version),
                       COUNT(*) FILTER (WHERE volume IS NULL)
                FROM public.quant_btc_kline_regime
                WHERE model_algorithm = %s
                """,
                (algorithm,),
            )
            (
                source_rows,
                source_first,
                source_last,
                calculation_versions,
                calculation_version,
                missing_volume,
            ) = cursor.fetchone()
        source_rows = int(source_rows)
        if source_rows == 0:
            raise ValueError(f"source algorithm {algorithm} has no database rows")
        expected_days = (source_last - source_first).days + 1
        if source_rows != expected_days:
            raise ValueError(
                f"source algorithm {algorithm} is not continuous: "
                f"rows={source_rows}, expected_days={expected_days}"
            )
        if int(calculation_versions) != 1:
            raise ValueError(f"source algorithm {algorithm} has mixed calculation versions")
        if int(missing_volume) != 0:
            raise ValueError(f"source algorithm {algorithm} contains missing volume")

        schema_sql = args.schema.read_text(encoding="utf-8")
        nullable_migration_sql = args.nullable_migration.read_text(encoding="utf-8")
        source_columns_migration_sql = args.source_columns_migration.read_text(
            encoding="utf-8"
        )
        with connection.cursor() as cursor:
            cursor.execute(schema_sql)
            cursor.execute(nullable_migration_sql)
            cursor.execute(source_columns_migration_sql)
            cursor.execute(
                "SELECT COUNT(*) FROM public.quant_btc_kline_regime_stable"
            )
            replaced_rows = int(cursor.fetchone()[0])
            cursor.execute("DELETE FROM public.quant_btc_kline_regime_stable")
            cursor.execute(_INSERT_STABLE_SQL, (algorithm,))
            written_rows = int(cursor.rowcount)
            cursor.execute(
                """
                SELECT COUNT(*), MIN(as_of_date), MAX(as_of_date),
                       COUNT(DISTINCT regime_state)
                FROM public.quant_btc_kline_regime_stable
                """
            )
            target_rows, target_first, target_last, state_count = cursor.fetchone()
            cursor.execute(_DIFFERENCE_COUNT_SQL, (algorithm,))
            difference_rows = int(cursor.fetchone()[0])

        if int(target_rows) != source_rows or written_rows != source_rows:
            raise ValueError("stable table row count does not match the source release")
        if target_first != source_first or target_last != source_last:
            raise ValueError("stable table date range does not match the source release")
        if int(state_count) != 6:
            raise ValueError("stable table does not contain all six regime states")
        if difference_rows:
            raise ValueError(
                f"stable table differs from the source release in {difference_rows} rows"
            )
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
                "source_algorithm": algorithm,
                "source_calculation_version": calculation_version,
                "replaced_rows": replaced_rows,
                "written_rows": written_rows,
                "first_date": source_first,
                "last_date": source_last,
                "distinct_states": int(state_count),
                "difference_rows": difference_rows,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
