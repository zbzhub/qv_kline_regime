from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.calculation.io import load_daily_bars
from btc_kline_regime.manual_release import (
    build_release_manifest,
    fetch_annotation_set,
)
from btc_kline_regime.manual_v6.builder import (
    build_manual_history,
    load_manual_segments,
)
from btc_kline_regime.storage.config import load_postgres_settings
from btc_kline_regime.storage.postgres import (
    apply_regime_versioning_schema_migration,
    build_regime_records,
    connect_postgres,
    upsert_regime_records,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze one user's saved block annotations as a versioned release"
    )
    parser.add_argument("--annotation-base-url", required=True)
    parser.add_argument("--annotator", required=True)
    parser.add_argument("--source-view-version", default="v7")
    parser.add_argument("--expected-revision", type=int, required=True)
    parser.add_argument("--target-algorithm", required=True)
    parser.add_argument("--calculation-version", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument(
        "--gap-policy", choices=("reject", "extend_previous"), default="reject"
    )
    parser.add_argument("--max-gap-days", type=int, default=0)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--snapshot-output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--daily-output", type=Path, required=True)
    parser.add_argument("--segments-output", type=Path, required=True)
    parser.add_argument("--database-config", type=Path)
    parser.add_argument("--confirm-history-rewrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    algorithm = args.target_algorithm.lower()
    if not algorithm.startswith("v") or not algorithm[1:].isdigit():
        raise ValueError("target algorithm must use a major version such as v8")
    expected_calculation_prefix = f"{algorithm}."
    if not args.calculation_version.lower().startswith(expected_calculation_prefix):
        raise ValueError(
            "calculation version must belong to the requested target algorithm"
        )

    annotation_set = fetch_annotation_set(
        args.annotation_base_url,
        annotator=args.annotator,
        view_algorithm=args.source_view_version,
    )
    manifest = build_release_manifest(
        annotation_set,
        start_date=args.start_date,
        expected_revision=args.expected_revision,
        gap_policy=args.gap_policy,
        max_gap_days=args.max_gap_days,
    )
    _write_json(
        args.snapshot_output,
        {
            "release": {
                "target_algorithm": algorithm,
                "calculation_version": args.calculation_version,
                "start_date": args.start_date,
                "source_view_version": args.source_view_version,
                "gap_policy": args.gap_policy,
                "max_gap_days": args.max_gap_days,
            },
            "annotation_set": annotation_set,
        },
    )
    _write_csv(manifest, args.manifest_output)
    manifest_digest = hashlib.sha256(args.manifest_output.read_bytes()).hexdigest()

    bars = load_daily_bars(args.input, input_frequency="1d")
    loaded_manifest, loaded_digest = load_manual_segments(
        args.manifest_output,
        version_label=algorithm.upper(),
        label_start=_utc_day(args.start_date),
    )
    if loaded_digest != manifest_digest:
        raise ValueError("manifest changed while preparing the release")
    revision = int(annotation_set["revision"])
    label_source = f"human_annotation_{args.annotator}_{algorithm}"
    run = build_manual_history(
        bars,
        loaded_manifest,
        manifest_digest=manifest_digest,
        model_algorithm=algorithm,
        calculation_version=args.calculation_version,
        transition_rule=f"HUMAN_ANNOTATION_{args.annotator.upper()}_{algorithm.upper()}",
        data_validation_version=f"{algorithm}_{args.annotator}_revision_{revision}",
        label_source=label_source,
        version_label=algorithm.upper(),
        label_start=_utc_day(args.start_date),
    )
    daily_frame = run.daily_frame()
    segment_frame = run.segment_frame()
    _write_csv(daily_frame, args.daily_output)
    _write_csv(segment_frame, args.segments_output)

    database_summary = None
    if args.database_config:
        if not args.confirm_history_rewrite:
            raise ValueError("database write requires --confirm-history-rewrite")
        database_summary = _publish_database(args, algorithm, run)

    summary = {
        "algorithm": algorithm,
        "calculation_version": args.calculation_version,
        "annotator": args.annotator,
        "source_revision": revision,
        "source_updated_at": annotation_set.get("updated_at"),
        "first_date": daily_frame["as_of_time"].iloc[0],
        "last_date": daily_frame["as_of_time"].iloc[-1],
        "daily_rows": len(daily_frame),
        "segments": len(segment_frame),
        "state_counts": daily_frame["stable_state"].value_counts().sort_index().to_dict(),
        "manifest_digest": manifest_digest,
        "snapshot_output": str(args.snapshot_output),
        "manifest_output": str(args.manifest_output),
        "daily_output": str(args.daily_output),
        "segments_output": str(args.segments_output),
        "database": database_summary,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


def _publish_database(args, algorithm: str, run) -> dict:
    records = build_regime_records(
        run.bars,
        run.daily_results,
        load_config(),
        calculation_mode="offline_historical",
        model_algorithm=algorithm,
    )
    settings = load_postgres_settings(args.database_config)
    connection = connect_postgres(settings)
    try:
        apply_regime_versioning_schema_migration(connection)
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) FROM public.quant_btc_kline_regime "
                "WHERE model_algorithm = %s",
                (algorithm,),
            )
            replaced_rows = int(cursor.fetchone()[0])
            cursor.execute(
                "DELETE FROM public.quant_btc_kline_regime WHERE model_algorithm = %s",
                (algorithm,),
            )
        written_rows = upsert_regime_records(connection, records)
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*), MIN(as_of_date), MAX(as_of_date),
                       COUNT(DISTINCT calculation_version), MAX(calculation_version)
                FROM public.quant_btc_kline_regime
                WHERE model_algorithm = %s
                """,
                (algorithm,),
            )
            count, first_date, last_date, version_count, calculation_version = (
                cursor.fetchone()
            )
        expected_first = run.bars["timestamp"].iloc[0].date()
        expected_last = run.bars["timestamp"].iloc[-1].date()
        if int(count) != len(records):
            raise ValueError("database row count does not match the prepared release")
        if first_date != expected_first or last_date != expected_last:
            raise ValueError("database date coverage does not match the prepared release")
        if int(version_count) != 1 or calculation_version != run.calculation_version:
            raise ValueError("database calculation version does not match the release")
        connection.commit()
        return {
            "replaced_rows": replaced_rows,
            "written_rows": written_rows,
            "first_date": first_date,
            "last_date": last_date,
            "calculation_version": calculation_version,
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _write_csv(frame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _utc_day(value: str):
    import pandas as pd

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.normalize()


if __name__ == "__main__":
    raise SystemExit(main())
