from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from btc_kline_regime.historical_v3 import (
    V3HistoricalRegimeEngine,
    build_coinbase_binance_composite,
    build_v3_segmentation_report,
    download_coinbase_daily_klines,
    load_v3_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build V3.4 hierarchical labels from 2016")
    parser.add_argument("--binance", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/v3.default.toml"))
    parser.add_argument("--coinbase-cache", type=Path)
    parser.add_argument("--bars-output", type=Path, required=True)
    parser.add_argument("--daily-output", type=Path, required=True)
    parser.add_argument("--segments-output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path)
    parser.add_argument("--switch-date", default="2020-01-01")
    parser.add_argument("--label-start", default="2016-01-01")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    binance = pd.read_csv(args.binance)
    binance["timestamp"] = pd.to_datetime(binance["timestamp"], utc=True, errors="raise")
    switch = pd.Timestamp(args.switch_date, tz="UTC")
    coinbase_end = (switch + pd.Timedelta(days=29)).date().isoformat()
    if args.coinbase_cache and args.coinbase_cache.exists():
        coinbase = pd.read_csv(args.coinbase_cache)
    else:
        coinbase = download_coinbase_daily_klines(
            start="2015-07-20",
            end=coinbase_end,
        )
        if args.coinbase_cache:
            _write_csv(coinbase, args.coinbase_cache)

    composite, join_metadata = build_coinbase_binance_composite(
        coinbase,
        binance,
        switch_date=args.switch_date,
        overlap_days=30,
    )
    _write_csv(composite, args.bars_output)

    config = load_v3_config(args.config)
    run = V3HistoricalRegimeEngine(config).classify_history(
        composite,
        label_start=args.label_start,
        source=config.data.source,
    )
    daily = run.daily_frame()
    segments = run.segment_frame()
    _write_csv(daily, args.daily_output)
    _write_csv(segments, args.segments_output)

    durations = segments["duration"].astype(int)
    families = segments["state"].map(_family)
    metadata = {
        "calculation_version": run.calculation_version,
        "config_digest": run.config_digest,
        "input_data_digest": run.input_data_digest,
        "label_start_date": run.label_start_date,
        "cutoff_date": run.cutoff_date,
        "input_rows": len(run.bars),
        "daily_rows": len(daily),
        "segments": len(segments),
        "macro_runs": int((families != families.shift()).sum()),
        "median_segment_days": float(durations.median()),
        "minimum_segment_days": int(durations.min()),
        "segments_under_14_days": int(durations.lt(14).sum()),
        "switches_per_year": float((len(segments) - 1) / (len(daily) / 365.25)),
        "state_days": daily["stable_state"].value_counts().sort_index().to_dict(),
        "state_segments": segments["state"].value_counts().sort_index().to_dict(),
        "join": join_metadata,
        "outputs": {
            "bars": str(args.bars_output.resolve()),
            "daily": str(args.daily_output.resolve()),
            "segments": str(args.segments_output.resolve()),
        },
    }
    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_output.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.report_output:
        build_v3_segmentation_report(
            composite,
            daily,
            segments,
            metadata,
            args.report_output,
        )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _family(state: str) -> str:
    if state in {"UNILATERAL_UP", "CHOPPY_UP"}:
        return "UP"
    if state in {"UNILATERAL_DOWN", "CHOPPY_DOWN"}:
        return "DOWN"
    return "RANGE"


if __name__ == "__main__":
    raise SystemExit(main())
