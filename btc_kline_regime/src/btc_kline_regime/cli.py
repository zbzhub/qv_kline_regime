from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .annotation_system.store import AnnotationStore
from .calculation.binance import download_spot_daily_klines, save_binance_csv
from .calculation.config import load_config
from .calculation.demo import generate_demo_bars
from .calculation.engine import IncrementalUpdateError, KlineRegimeEngine
from .calculation.io import load_daily_bars
from .calculation.models import IncrementalState
from .calculation.validation import prepare_daily_bars
from .historical_v3 import V3HistoricalRegimeEngine, load_v3_config
from .historical_v3.storage import (
    apply_v3_schema_migration,
    build_v3_segment_records,
    replace_v3_segments,
)
from .historical_v4 import V4HistoricalRegimeEngine, load_v4_config
from .historical_v4.storage import (
    apply_v4_schema_migration,
    build_v4_segment_records,
    replace_v4_segments,
)
from .historical_v5 import V5HistoricalRegimeEngine, load_v5_config
from .historical_v5.storage import (
    apply_v5_schema_migration,
    build_v5_segment_records,
    replace_v5_segments,
)
from .manual_v6 import (
    build_manual_history as build_v6_manual_history,
)
from .manual_v6 import (
    load_manual_segments as load_v6_manual_segments,
)
from .manual_v7 import (
    V7_CALCULATION_VERSION,
    audit_v7_segments,
    flagged_segments,
)
from .manual_v7 import (
    build_manual_history as build_v7_manual_history,
)
from .manual_v7 import (
    load_manual_segments as load_v7_manual_segments,
)
from .stable_sync import StableKlineSyncRunner, run_stable_sync_scheduler
from .storage.config import load_postgres_settings
from .storage.postgres import (
    apply_regime_versioning_schema_migration,
    apply_v2_3_schema_migration,
    build_regime_records,
    connect_postgres,
    upsert_regime_records,
)
from .sync_service.runner import RegimeSyncRunner, load_sync_schedule, run_sync_scheduler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="btc-kline-regime",
        description="Point-in-time BTC daily K-line six-state regime classifier",
    )
    parser.add_argument("--config", help="TOML config path")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download-binance", help="download Binance Spot daily K-lines")
    download.add_argument("--symbol", default="BTCUSDT")
    download.add_argument("--start", default="2020-01-01")
    download.add_argument("--end")
    download.add_argument("--output", required=True)

    v3_history = subparsers.add_parser(
        "v3-history",
        help="offline full-history V3 segmentation with hindsight confirmation",
    )
    v3_history.add_argument("--input", help="optional cached daily CSV or Parquet")
    v3_history.add_argument("--input-frequency", default="1d", choices=["auto", "1d"])
    v3_history.add_argument("--download-start", help="Binance start date when input is omitted")
    v3_history.add_argument("--label-start", help="first UTC date written as a V3 label")
    v3_history.add_argument("--end", help="inclusive UTC data cutoff")
    v3_history.add_argument("--output", required=True, help="daily V3 label CSV")
    v3_history.add_argument("--segments-output", required=True, help="V3 segment CSV")
    v3_history.add_argument("--bars-output", help="optional downloaded Binance daily CSV cache")
    v3_history.add_argument("--database-config", help="optional PostgreSQL config")
    v3_history.add_argument("--confirm-history-rewrite", action="store_true")

    v4_history = subparsers.add_parser(
        "v4-history",
        help="offline full-history V4 D/Q/W segmentation with hindsight confirmation",
    )
    v4_history.add_argument("--input", help="optional cached daily CSV or Parquet")
    v4_history.add_argument("--input-frequency", default="1d", choices=["auto", "1d"])
    v4_history.add_argument("--download-start", help="Binance start date when input is omitted")
    v4_history.add_argument("--label-start", help="first UTC date written as a V4 label")
    v4_history.add_argument("--end", help="inclusive UTC data cutoff")
    v4_history.add_argument("--output", required=True, help="daily V4 label CSV")
    v4_history.add_argument("--segments-output", required=True, help="V4 segment CSV")
    v4_history.add_argument("--bars-output", help="optional downloaded Binance daily CSV cache")
    v4_history.add_argument("--database-config", help="optional PostgreSQL config")
    v4_history.add_argument("--confirm-history-rewrite", action="store_true")

    v5_history = subparsers.add_parser(
        "v5-history",
        help="offline V3-anchor and V4-D/Q/W hierarchical fusion",
    )
    v5_history.add_argument("--input", help="optional cached daily CSV or Parquet")
    v5_history.add_argument("--input-frequency", default="1d", choices=["auto", "1d"])
    v5_history.add_argument("--download-start", help="Binance start date when input is omitted")
    v5_history.add_argument("--label-start", help="first UTC date written as a V5 label")
    v5_history.add_argument("--end", help="inclusive UTC data cutoff")
    v5_history.add_argument("--output", required=True, help="daily V5 label CSV")
    v5_history.add_argument("--segments-output", required=True, help="V5 segment CSV")
    v5_history.add_argument("--bars-output", help="optional downloaded Binance daily CSV cache")
    v5_history.add_argument("--database-config", help="optional PostgreSQL config")
    v5_history.add_argument("--confirm-history-rewrite", action="store_true")

    v6_manual = subparsers.add_parser(
        "v6-manual",
        help="materialize human-authored V6 visual labels without a classifier",
    )
    v6_manual.add_argument("--input", required=True, help="closed BTCUSDT daily CSV")
    v6_manual.add_argument(
        "--segments",
        default="manual_labels/v6_manual_segments_2021.csv",
        help="human-authored contiguous segment manifest",
    )
    v6_manual.add_argument("--output", required=True, help="daily V6 label CSV")
    v6_manual.add_argument("--segments-output", required=True, help="V6 segment CSV")
    v6_manual.add_argument("--database-config", help="optional PostgreSQL config")
    v6_manual.add_argument("--confirm-history-rewrite", action="store_true")

    v7_manual = subparsers.add_parser(
        "v7-manual",
        help="materialize consistency-reviewed human visual V7 labels",
    )
    v7_manual.add_argument("--input", required=True, help="closed BTCUSDT daily CSV")
    v7_manual.add_argument(
        "--segments",
        default="manual_labels/v7_manual_segments_2016.csv",
        help="human-authored contiguous V7 segment manifest",
    )
    v7_manual.add_argument("--output", required=True, help="daily V7 label CSV")
    v7_manual.add_argument("--segments-output", required=True, help="V7 segment CSV")
    v7_manual.add_argument("--database-config", help="optional PostgreSQL config")
    v7_manual.add_argument("--confirm-history-rewrite", action="store_true")

    v7_audit = subparsers.add_parser(
        "v7-audit",
        help="audit all V7 segments for human visual consistency review",
    )
    v7_audit.add_argument("--input", required=True, help="closed BTCUSDT daily CSV")
    v7_audit.add_argument(
        "--segments",
        default="manual_labels/v7_manual_segments_2016.csv",
        help="human-authored contiguous V7 segment manifest",
    )
    v7_audit.add_argument("--output", required=True, help="V7 segment audit CSV")

    for command in ("classify", "history", "validate", "chart"):
        child = subparsers.add_parser(command)
        _add_input_arguments(child)
        if command in {"classify", "history"}:
            _add_range_arguments(child)
        if command == "classify":
            child.add_argument("--output", help="JSON output path; stdout when omitted")
        elif command == "history":
            child.add_argument("--output", required=True, help="CSV output path")
        elif command == "chart":
            child.add_argument("--output", required=True, help="standalone HTML output path")
            child.add_argument("--title", help="report title")
            child.add_argument("--view-days", type=int, default=365)
            child.add_argument("--table-days", type=int, default=30)
            child.add_argument("--plotly-js", choices=["inline", "cdn"], default="inline")

    incremental = subparsers.add_parser(
        "incremental", help="classify only the newest closed daily bar using persisted state"
    )
    _add_input_arguments(incremental)
    incremental.add_argument(
        "--state-file", required=True, help="persistent incremental state JSON"
    )
    incremental.add_argument("--output", help="latest result JSON; stdout when omitted")

    demo = subparsers.add_parser("demo", help="run the classifier on deterministic synthetic data")
    demo.add_argument("--bars", type=int, default=900)
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--output", help="optional history CSV output")

    serve_annotation = subparsers.add_parser(
        "serve-annotation", help="serve the PostgreSQL-backed human annotation UI"
    )
    serve_annotation.add_argument("--runtime-dir", default="runtime/annotation")
    serve_annotation.add_argument("--database-config", required=True)
    serve_annotation.add_argument("--host", default="127.0.0.1")
    serve_annotation.add_argument("--port", type=int, default=9666)
    serve_annotation.add_argument("--visible-days", type=int, default=90)
    serve_annotation.add_argument("--refresh-seconds", type=int, default=300)

    sync_once = subparsers.add_parser(
        "sync-regime", help="run one independent BTC V2 calculation and PostgreSQL sync"
    )
    _add_sync_arguments(sync_once)

    recompute = subparsers.add_parser(
        "recompute-regime", help="approved V2 history recompute that replaces existing records"
    )
    _add_sync_arguments(recompute)
    recompute.add_argument("--confirm-history-rewrite", action="store_true")

    serve_sync = subparsers.add_parser(
        "serve-regime-sync", help="run the configured Beijing-time BTC V2 sync scheduler"
    )
    _add_sync_arguments(serve_sync)
    serve_sync.add_argument("--schedule-config", required=True)

    stable_sync_once = subparsers.add_parser(
        "sync-stable-kline", help="insert missing closed BTC daily K-lines without labels"
    )
    _add_sync_arguments(stable_sync_once)

    serve_stable_sync = subparsers.add_parser(
        "serve-stable-sync", help="run the Beijing-time stable BTC K-line scheduler"
    )
    _add_sync_arguments(serve_stable_sync)
    serve_stable_sync.add_argument("--schedule-config", required=True)

    annotation_export = subparsers.add_parser(
        "annotation-export", help="export labels for the V2.3.3 calibration workflow"
    )
    annotation_export.add_argument("--db", required=True)
    annotation_export.add_argument("--output", required=True)

    annotation_evaluate = subparsers.add_parser(
        "annotation-evaluate", help="evaluate V2 against completed consensus labels"
    )
    annotation_evaluate.add_argument("--db", required=True)
    annotation_evaluate.add_argument("--output", help="optional JSON output path")

    migrate_schema = subparsers.add_parser(
        "migrate-regime-schema", help="apply current regime metadata and versioning migrations"
    )
    migrate_schema.add_argument("--database-config", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "download-binance":
            frame = download_spot_daily_klines(symbol=args.symbol, start=args.start, end=args.end)
            path = save_binance_csv(frame, args.output)
            print(
                json.dumps(
                    {
                        "output": str(path),
                        "rows": len(frame),
                        "first": frame["timestamp"].iloc[0].isoformat(),
                        "last": frame["timestamp"].iloc[-1].isoformat(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "v3-history":
            return _run_v3_history(args)

        if args.command == "v4-history":
            return _run_v4_history(args)

        if args.command == "v5-history":
            return _run_v5_history(args)

        if args.command == "v6-manual":
            return _run_v6_manual(args)

        if args.command == "v7-manual":
            return _run_v7_manual(args)

        if args.command == "v7-audit":
            return _run_v7_audit(args)

        if args.command in {"annotation-export", "annotation-evaluate"}:
            store = AnnotationStore(args.db)
            if args.command == "annotation-export":
                frame = store.export_frame()
                _write_csv(frame, args.output)
                print(json.dumps({"output": args.output, "rows": len(frame)}, ensure_ascii=False))
                return 0
            payload = store.evaluate()
            content = json.dumps(payload, ensure_ascii=False, indent=2)
            if args.output:
                _write_text(content + "\n", args.output)
            print(content)
            return 0

        if args.command == "migrate-regime-schema":
            connection = connect_postgres(load_postgres_settings(args.database_config))
            try:
                apply_v2_3_schema_migration(connection)
                apply_regime_versioning_schema_migration(connection)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "migrations": ["v2.3_metadata", "versioned_regime_results"],
                    }
                )
            )
            return 0

        if args.command == "serve-annotation":
            try:
                import uvicorn
            except ImportError as exc:
                raise RuntimeError(
                    "annotation serving requires fastapi and uvicorn; install .[annotation,visual]"
                ) from exc
            from .annotation_system.app import RegimeAnnotationRuntime, create_web_app

            runtime = RegimeAnnotationRuntime(
                runtime_dir=args.runtime_dir,
                database=load_postgres_settings(args.database_config),
                visible_days=args.visible_days,
                refresh_seconds=args.refresh_seconds,
            )
            print(
                json.dumps(
                    {
                        "url": f"http://{args.host}:{args.port}",
                        "runtime_dir": args.runtime_dir,
                        "data_mode": "postgres_read_only",
                    },
                    ensure_ascii=False,
                )
            )
            uvicorn.run(create_web_app(runtime), host=args.host, port=args.port)
            return 0

        if args.command in {"sync-stable-kline", "serve-stable-sync"}:
            runner = StableKlineSyncRunner(
                runtime_dir=args.runtime_dir,
                database=load_postgres_settings(args.database_config),
            )
            if args.command == "sync-stable-kline":
                print(json.dumps(runner.sync_once(), ensure_ascii=False, indent=2))
                return 0
            schedule = load_sync_schedule(args.schedule_config)
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
            print(
                json.dumps(
                    {
                        "runtime_dir": args.runtime_dir,
                        "timezone": schedule.timezone,
                        "daily_time": schedule.daily_time,
                        "run_on_start": schedule.run_on_start,
                    },
                    ensure_ascii=False,
                )
            )
            run_stable_sync_scheduler(runner, schedule)
            return 0

        config = load_config(args.config)
        if args.command in {"sync-regime", "recompute-regime", "serve-regime-sync"}:
            if args.command == "recompute-regime" and not args.confirm_history_rewrite:
                raise ValueError("recompute-regime requires --confirm-history-rewrite")
            runner = _build_sync_runner(args, config)
            if args.command == "sync-regime":
                print(json.dumps(runner.sync_once(), ensure_ascii=False, indent=2))
                return 0
            if args.command == "recompute-regime":
                print(json.dumps(runner.recompute_history(), ensure_ascii=False, indent=2))
                return 0
            schedule = load_sync_schedule(args.schedule_config)
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
            print(
                json.dumps(
                    {
                        "runtime_dir": args.runtime_dir,
                        "timezone": schedule.timezone,
                        "daily_time": schedule.daily_time,
                        "run_on_start": schedule.run_on_start,
                    },
                    ensure_ascii=False,
                )
            )
            run_sync_scheduler(runner, schedule)
            return 0

        engine = KlineRegimeEngine(config)

        if args.command == "demo":
            bars = generate_demo_bars(args.bars, args.seed)
            results = engine.classify_history(bars)
            if args.output:
                _write_csv(engine.results_frame(results), args.output)
            print(json.dumps(results[-1].to_dict(), ensure_ascii=False, indent=2))
            return 0

        bars = load_daily_bars(
            args.input,
            symbol=args.symbol_filter,
            exchange=args.exchange,
            business_type=args.business_type,
            input_frequency=args.input_frequency,
        )
        output_symbol = args.output_symbol or args.symbol_filter or config.data.symbol
        market = args.market or config.data.market
        source = args.source or config.data.source

        if args.command == "validate":
            prepared = prepare_daily_bars(bars, config)
            print(
                json.dumps(
                    {
                        "rows": len(prepared),
                        "first": prepared["timestamp"].iloc[0].isoformat(),
                        "last": prepared["timestamp"].iloc[-1].isoformat(),
                        "symbol": output_symbol,
                        "market": market,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "incremental":
            result, mode = _run_incremental(
                engine,
                bars,
                state_file=args.state_file,
                symbol=output_symbol,
                market=market,
                source=source,
            )
            payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
            if args.output:
                _write_text(payload + "\n", args.output)
            else:
                print(payload)
            print(json.dumps({"incremental_mode": mode}, ensure_ascii=False), file=sys.stderr)
            return 0

        if args.command == "classify":
            results = engine.classify_range(
                bars,
                start=args.start or config.data.default_start_date,
                end=args.end,
                symbol=output_symbol,
                market=market,
                source=source,
            )
            if not results:
                raise ValueError("no computable regime result in the requested date range")
            result = results[-1]
            payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
            if args.output:
                _write_text(payload + "\n", args.output)
            else:
                print(payload)
            return 0

        if args.command == "history":
            results = engine.classify_range(
                bars,
                start=args.start or config.data.default_start_date,
                end=args.end,
                symbol=output_symbol,
                market=market,
                source=source,
            )
        else:
            results = engine.classify_history(
                bars, symbol=output_symbol, market=market, source=source
            )
        if args.command == "chart":
            from .calculation.visualization import render_regime_report

            path = render_regime_report(
                bars,
                results,
                args.output,
                config=config,
                title=args.title,
                view_days=args.view_days,
                table_days=args.table_days,
                plotly_js=args.plotly_js,
            )
            print(
                json.dumps(
                    {
                        "output": str(path),
                        "rows": len(results),
                        "latest_state": results[-1].stable_state.value,
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        _write_csv(engine.results_frame(results), args.output)
        print(json.dumps({"output": args.output, "rows": len(results)}, ensure_ascii=False))
        return 0
    except Exception as exc:  # CLI boundary: errors become non-zero exit codes.
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="CSV or Parquet input")
    parser.add_argument("--input-frequency", default="auto", choices=["auto", "1d", "1h"])
    parser.add_argument("--symbol-filter", help="input symbol/ticker filter")
    parser.add_argument("--exchange", help="input exchange filter")
    parser.add_argument("--business-type", help="input market/businessType filter")
    parser.add_argument("--output-symbol", help="symbol written to output")
    parser.add_argument("--market", help="market written to output")
    parser.add_argument("--source", help="data source written to output")


def _run_v3_history(args: argparse.Namespace) -> int:
    config = load_v3_config(args.config)
    if args.input:
        bars = load_daily_bars(args.input, input_frequency=args.input_frequency)
        input_mode = "file"
    else:
        download_start = args.download_start or config.data.history_start_date
        bars = download_spot_daily_klines(
            symbol=config.data.symbol,
            start=download_start,
            end=args.end,
        )
        input_mode = "binance_download"
        if args.bars_output:
            save_binance_csv(bars, args.bars_output)
    engine = V3HistoricalRegimeEngine(config)
    run = engine.classify_history(
        bars,
        label_start=args.label_start,
        end=args.end,
        symbol=config.data.symbol,
        market=config.data.market,
        source=config.data.source,
    )
    _write_csv(run.daily_frame(), args.output)
    _write_csv(run.segment_frame(), args.segments_output)

    database_rows = 0
    database_segments = 0
    if args.database_config:
        if not args.confirm_history_rewrite:
            raise ValueError("V3 database write requires --confirm-history-rewrite")
        settings = load_postgres_settings(args.database_config)
        connection = connect_postgres(settings)
        try:
            apply_v3_schema_migration(connection)
            storage_config = load_config()
            records = build_regime_records(
                run.bars,
                run.daily_results,
                storage_config,
                calculation_mode="offline_historical",
                model_algorithm="v3",
            )
            database_rows = upsert_regime_records(connection, records)
            segment_records = build_v3_segment_records(run, data_source=config.data.source)
            database_segments = replace_v3_segments(
                connection,
                segment_records,
                calculation_version=run.calculation_version,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    state_counts = run.daily_frame()["stable_state"].value_counts().sort_index().to_dict()
    print(
        json.dumps(
            {
                "algorithm": "v3",
                "calculation_version": run.calculation_version,
                "input_mode": input_mode,
                "input_rows": len(run.bars),
                "input_first": run.bars["timestamp"].iloc[0].isoformat(),
                "cutoff_date": run.cutoff_date,
                "label_start_date": run.label_start_date,
                "daily_rows": len(run.daily_results),
                "segments": len(run.segments),
                "state_counts": state_counts,
                "output": args.output,
                "segments_output": args.segments_output,
                "database_rows": database_rows,
                "database_segments": database_segments,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_v4_history(args: argparse.Namespace) -> int:
    config = load_v4_config(args.config)
    if args.input:
        bars = load_daily_bars(args.input, input_frequency=args.input_frequency)
        input_mode = "file"
    else:
        download_start = args.download_start or config.data.history_start_date
        bars = download_spot_daily_klines(
            symbol=config.data.symbol,
            start=download_start,
            end=args.end,
        )
        input_mode = "binance_download"
        if args.bars_output:
            save_binance_csv(bars, args.bars_output)
    engine = V4HistoricalRegimeEngine(config)
    run = engine.classify_history(
        bars,
        label_start=args.label_start,
        end=args.end,
        symbol=config.data.symbol,
        market=config.data.market,
        source=config.data.source,
    )
    _write_csv(run.daily_frame(), args.output)
    _write_csv(run.segment_frame(), args.segments_output)

    database_rows = 0
    database_segments = 0
    if args.database_config:
        if not args.confirm_history_rewrite:
            raise ValueError("V4 database write requires --confirm-history-rewrite")
        settings = load_postgres_settings(args.database_config)
        connection = connect_postgres(settings)
        try:
            apply_regime_versioning_schema_migration(connection)
            apply_v4_schema_migration(connection)
            storage_config = load_config()
            records = build_regime_records(
                run.bars,
                run.daily_results,
                storage_config,
                calculation_mode="offline_historical",
                model_algorithm="v4",
            )
            database_rows = upsert_regime_records(connection, records)
            segment_records = build_v4_segment_records(run, data_source=config.data.source)
            database_segments = replace_v4_segments(
                connection,
                segment_records,
                calculation_version=run.calculation_version,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    state_counts = run.daily_frame()["stable_state"].value_counts().sort_index().to_dict()
    print(
        json.dumps(
            {
                "algorithm": "v4",
                "calculation_version": run.calculation_version,
                "input_mode": input_mode,
                "input_rows": len(run.bars),
                "input_first": run.bars["timestamp"].iloc[0].isoformat(),
                "cutoff_date": run.cutoff_date,
                "label_start_date": run.label_start_date,
                "daily_rows": len(run.daily_results),
                "segments": len(run.segments),
                "state_counts": state_counts,
                "output": args.output,
                "segments_output": args.segments_output,
                "database_rows": database_rows,
                "database_segments": database_segments,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_v5_history(args: argparse.Namespace) -> int:
    config = load_v5_config(args.config)
    if args.input:
        bars = load_daily_bars(args.input, input_frequency=args.input_frequency)
        input_mode = "file"
    else:
        download_start = args.download_start or config.data.history_start_date
        bars = download_spot_daily_klines(
            symbol=config.data.symbol,
            start=download_start,
            end=args.end,
        )
        input_mode = "binance_download"
        if args.bars_output:
            save_binance_csv(bars, args.bars_output)
    engine = V5HistoricalRegimeEngine(config)
    run = engine.classify_history(
        bars,
        label_start=args.label_start,
        end=args.end,
        symbol=config.data.symbol,
        market=config.data.market,
        source=config.data.source,
    )
    _write_csv(run.daily_frame(), args.output)
    _write_csv(run.segment_frame(), args.segments_output)

    database_rows = 0
    database_segments = 0
    if args.database_config:
        if not args.confirm_history_rewrite:
            raise ValueError("V5 database write requires --confirm-history-rewrite")
        settings = load_postgres_settings(args.database_config)
        connection = connect_postgres(settings)
        try:
            apply_regime_versioning_schema_migration(connection)
            apply_v5_schema_migration(connection)
            storage_config = load_config()
            records = build_regime_records(
                run.bars,
                run.daily_results,
                storage_config,
                calculation_mode="offline_historical",
                model_algorithm="v5",
            )
            database_rows = upsert_regime_records(connection, records)
            segment_records = build_v5_segment_records(run, data_source=config.data.source)
            database_segments = replace_v5_segments(
                connection,
                segment_records,
                calculation_version=run.calculation_version,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    frame = run.daily_frame()
    state_counts = frame["stable_state"].value_counts().sort_index().to_dict()
    print(
        json.dumps(
            {
                "algorithm": "v5",
                "calculation_version": run.calculation_version,
                "input_mode": input_mode,
                "input_rows": len(run.bars),
                "input_first": run.bars["timestamp"].iloc[0].isoformat(),
                "cutoff_date": run.cutoff_date,
                "label_start_date": run.label_start_date,
                "daily_rows": len(run.daily_results),
                "segments": len(run.segments),
                "state_counts": state_counts,
                "output": args.output,
                "segments_output": args.segments_output,
                "database_rows": database_rows,
                "database_segments": database_segments,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_v7_audit(args: argparse.Namespace) -> int:
    bars = load_daily_bars(args.input, input_frequency="1d")
    segments, _ = load_v7_manual_segments(args.segments)
    audit = audit_v7_segments(bars, segments)
    flagged = flagged_segments(audit)
    _write_csv(audit, args.output)
    flag_counts: dict[str, int] = {}
    for value in flagged["review_flags"]:
        for flag in str(value).split("|"):
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
    print(
        json.dumps(
            {
                "segments": len(audit),
                "flagged_segments": len(flagged),
                "flag_counts": dict(sorted(flag_counts.items())),
                "top_candidates": flagged[
                    [
                        "segment_id",
                        "start_date",
                        "end_date",
                        "state",
                        "review_score",
                        "review_flags",
                    ]
                ]
                .head(15)
                .to_dict(orient="records"),
                "output": args.output,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_v6_manual(args: argparse.Namespace) -> int:
    return _run_manual_visual_history(
        args,
        algorithm="v6",
        calculation_version="v6.0.0",
        label_source="human_visual_review",
        load_segments=load_v6_manual_segments,
        build_history=build_v6_manual_history,
    )


def _run_v7_manual(args: argparse.Namespace) -> int:
    return _run_manual_visual_history(
        args,
        algorithm="v7",
        calculation_version=V7_CALCULATION_VERSION,
        label_source="human_visual_review_v7",
        load_segments=load_v7_manual_segments,
        build_history=build_v7_manual_history,
    )


def _run_manual_visual_history(
    args: argparse.Namespace,
    *,
    algorithm: str,
    calculation_version: str,
    label_source: str,
    load_segments,
    build_history,
) -> int:
    bars = load_daily_bars(args.input, input_frequency="1d")
    segments, manifest_digest = load_segments(args.segments)
    run = build_history(bars, segments, manifest_digest=manifest_digest)
    daily_frame = run.daily_frame()
    segment_frame = run.segment_frame()
    _write_csv(daily_frame, args.output)
    _write_csv(segment_frame, args.segments_output)

    database_rows = 0
    if args.database_config:
        if not args.confirm_history_rewrite:
            raise ValueError(
                f"{algorithm.upper()} database write requires --confirm-history-rewrite"
            )
        settings = load_postgres_settings(args.database_config)
        connection = connect_postgres(settings)
        try:
            apply_regime_versioning_schema_migration(connection)
            records = build_regime_records(
                run.bars,
                run.daily_results,
                load_config(),
                calculation_mode="offline_historical",
                model_algorithm=algorithm,
            )
            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM public.quant_btc_kline_regime WHERE model_algorithm = %s",
                    (algorithm,),
                )
            database_rows = upsert_regime_records(connection, records)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    state_counts = daily_frame["stable_state"].value_counts().sort_index().to_dict()
    print(
        json.dumps(
            {
                "algorithm": algorithm,
                "calculation_version": calculation_version,
                "label_source": label_source,
                "classifier_used": False,
                "input_rows": len(run.bars),
                "input_first": run.bars["timestamp"].iloc[0].isoformat(),
                "input_last": run.bars["timestamp"].iloc[-1].isoformat(),
                "daily_rows": len(run.daily_results),
                "segments": len(run.segments),
                "state_counts": state_counts,
                "manifest_digest": run.manifest_digest,
                "input_data_digest": run.input_data_digest,
                "output": args.output,
                "segments_output": args.segments_output,
                "database_rows": database_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _add_range_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--start",
        help="inclusive UTC calculation date; defaults to data.default_start_date (2020-01-01)",
    )
    parser.add_argument("--end", help="inclusive UTC calculation date")


def _add_sync_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runtime-dir", default="runtime/regime-sync")
    parser.add_argument("--database-config", required=True)


def _build_sync_runner(args, config) -> RegimeSyncRunner:
    return RegimeSyncRunner(
        runtime_dir=args.runtime_dir,
        config=config,
        database=load_postgres_settings(args.database_config),
    )


def _run_incremental(
    engine: KlineRegimeEngine,
    bars,
    *,
    state_file: str | Path,
    symbol: str,
    market: str,
    source: str,
):
    path = Path(state_file)
    if not path.exists():
        _, state = engine.bootstrap_incremental(bars, symbol=symbol, market=market, source=source)
        _write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n", path)
        return state.latest_result, "bootstrap"

    state = IncrementalState.from_dict(json.loads(path.read_text(encoding="utf-8")))
    try:
        update = engine.classify_incremental(
            bars,
            state,
            symbol=symbol,
            market=market,
            source=source,
        )
    except IncrementalUpdateError:
        _, rebuilt = engine.bootstrap_incremental(bars, symbol=symbol, market=market, source=source)
        _write_text(json.dumps(rebuilt.to_dict(), ensure_ascii=False, indent=2) + "\n", path)
        return rebuilt.latest_result, "rebuild"

    _write_text(json.dumps(update.state.to_dict(), ensure_ascii=False, indent=2) + "\n", path)
    return update.result, "incremental" if update.processed_new_bar else "unchanged"


def _write_text(content: str, output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_csv(frame, output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    raise SystemExit(main())
