from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.preview_sync import (
    LarkAlgorithmNotifier,
    PreviewRegimeSyncRunner,
    load_lark_notification_settings,
    run_preview_sync_scheduler,
)
from btc_kline_regime.storage.config import load_postgres_settings
from btc_kline_regime.sync_service.runner import load_sync_schedule


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the scheduled closed-daily BTC regime sync")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--database-config", type=Path, required=True)
    parser.add_argument("--schedule-config", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--algorithm-column", default="regime_algorithm_1")
    parser.add_argument("--lark-config", type=Path)
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--target-date",
        type=date.fromisoformat,
        help="Controlled single-run UTC target date; only valid with --once",
    )
    args = parser.parse_args()
    if args.target_date and not args.once:
        parser.error("--target-date requires --once")
    logging.basicConfig(level=logging.INFO)
    notifier = (
        LarkAlgorithmNotifier(load_lark_notification_settings(args.lark_config))
        if args.lark_config
        else None
    )
    runner = PreviewRegimeSyncRunner(
        runtime_dir=args.runtime_dir,
        config=load_config(args.config),
        database=load_postgres_settings(args.database_config),
        algorithm_column=args.algorithm_column,
        notifier=notifier,
    )
    if args.once:
        print(
            json.dumps(
                runner.sync_once(target_date=args.target_date),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    run_preview_sync_scheduler(runner, load_sync_schedule(args.schedule_config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
