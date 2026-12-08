from __future__ import annotations

import argparse
from pathlib import Path

from btc_kline_regime.storage.config import load_postgres_settings
from btc_kline_regime.storage.postgres import connect_postgres


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize persisted regime history by version")
    parser.add_argument("--database-config", type=Path, required=True)
    args = parser.parse_args()
    settings = load_postgres_settings(args.database_config)
    connection = connect_postgres(settings)
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT model_algorithm, COUNT(*), MIN(as_of_time), MAX(as_of_time),
                       MAX(calculation_version)
                FROM quant_btc_kline_regime
                GROUP BY model_algorithm
                ORDER BY model_algorithm
                """
            )
            for version, rows, first_date, last_date, calculation_version in cursor.fetchall():
                print(
                    f"{version}: rows={rows}, first={first_date}, last={last_date}, "
                    f"calculation={calculation_version}"
                )
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
