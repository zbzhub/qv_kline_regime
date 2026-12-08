from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .adapters import load_data_bundle
from .config import FeatureConfig, load_config
from .demo import write_demo_data
from .engine import StructuredFeatureEngine
from .scheduler import calculate_once, run_scheduler
from .storage import write_snapshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="environment-features",
        description="Daily point-in-time structured environment feature engine",
    )
    parser.add_argument("--config", help="TOML config path")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo-data", help="write deterministic canonical sample inputs")
    demo.add_argument("--output-dir", required=True)
    demo.add_argument("--days", type=int, default=800)
    demo.add_argument("--end")
    demo.add_argument("--seed", type=int, default=17)

    validate = commands.add_parser("validate", help="validate and summarize canonical inputs")
    validate.add_argument("--input-dir", required=True)

    calculate = commands.add_parser("calculate", help="calculate one daily snapshot")
    _add_io_arguments(calculate)
    calculate.add_argument("--as-of", help="UTC date or timestamp; defaults to current time")
    calculate.add_argument("--force", action="store_true")

    history = commands.add_parser("history", help="point-in-time daily replay")
    _add_io_arguments(history)
    history.add_argument("--start", required=True)
    history.add_argument("--end", required=True)
    history.add_argument("--force", action="store_true")

    schedule = commands.add_parser("schedule", help="run the calculation once every day")
    _add_io_arguments(schedule)
    schedule.add_argument("--time", help="HH:MM override")
    schedule.add_argument("--timezone", help="IANA timezone override")
    schedule.add_argument("--run-now", action="store_true")

    metadata = commands.add_parser("metadata", help="write or print feature metadata")
    metadata.add_argument("--output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "demo-data":
            bundle = write_demo_data(
                args.output_dir,
                days=args.days,
                end=args.end,
                seed=args.seed,
            )
            print(json.dumps(bundle.validation_summary(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "validate":
            bundle = load_data_bundle(args.input_dir)
            print(json.dumps(bundle.validation_summary(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "metadata":
            payload = json.dumps(StructuredFeatureEngine.metadata(), ensure_ascii=False, indent=2)
            if args.output:
                _write_text(Path(args.output), payload + "\n")
            else:
                print(payload)
            return 0

        if args.command == "calculate":
            cutoff = _parse_as_of(args.as_of, config)
            result = calculate_once(
                config,
                args.input_dir,
                args.output_dir,
                as_of_time=cutoff.to_pydatetime(),
                force=args.force,
            )
            latest = json.loads(result.snapshot_path.read_text(encoding="utf-8"))
            print(
                json.dumps(
                    {
                        "snapshot": str(result.snapshot_path),
                        "features": str(result.features_path),
                        "skipped": result.skipped,
                        "as_of_time": latest["as_of_time"],
                        "structured_scores": latest["structured_scores"],
                        "labels": latest["labels"],
                        "quality_flags": latest["quality_flags"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "history":
            bundle = load_data_bundle(args.input_dir)
            engine = StructuredFeatureEngine(config)
            snapshots = engine.calculate_history(bundle, args.start, args.end)
            written = [
                write_snapshot(snapshot, args.output_dir, force=args.force)
                for snapshot in snapshots
            ]
            print(
                json.dumps(
                    {
                        "days": len(written),
                        "written": sum(not item.skipped for item in written),
                        "skipped": sum(item.skipped for item in written),
                        "first": str(written[0].snapshot_path) if written else None,
                        "last": str(written[-1].snapshot_path) if written else None,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        run_scheduler(
            config,
            args.input_dir,
            args.output_dir,
            time_override=args.time,
            timezone_override=args.timezone,
            run_now=args.run_now,
        )
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # CLI boundary: failures become machine-visible exit codes.
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _add_io_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)


def _parse_as_of(value: str | None, config: FeatureConfig) -> pd.Timestamp:
    if not value:
        return pd.Timestamp(datetime.now(UTC))
    timestamp = pd.Timestamp(value)
    if len(value.strip()) == 10:
        hour, minute = (int(part) for part in config.engine.daily_cutoff_utc.split(":"))
        timestamp += pd.Timedelta(hours=hour, minutes=minute)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
