from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import validate_ohlcv
from .features import build_features


def build_matrix(args: argparse.Namespace) -> pd.DataFrame:
    daily = pd.read_csv(args.daily_ohlcv, parse_dates=["date"])
    validate_ohlcv(daily, "1d")
    intraday = None
    if args.intraday_ohlcv:
        intraday = pd.read_csv(args.intraday_ohlcv, parse_dates=["date"])
        validate_ohlcv(intraday, "4h")

    bundle = build_features(daily, intraday)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    bundle.frame.to_csv(output, index=False, date_format="%Y-%m-%d")

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "prediction_timing": "after UTC daily candle close",
        "strictly_causal": True,
        "daily_source": str(Path(args.daily_ohlcv).resolve()),
        "intraday_source": (
            str(Path(args.intraday_ohlcv).resolve()) if args.intraday_ohlcv else None
        ),
        "rows": len(bundle.frame),
        "columns": len(bundle.frame.columns) - 1,
        "groups": bundle.groups,
        "group_counts": {name: len(columns) for name, columns in bundle.groups.items()},
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(bundle.frame)} rows and {len(bundle.frame.columns) - 1} features to {output.resolve()}")
    print(f"Wrote feature manifest to {manifest_path.resolve()}")
    return bundle.frame


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Rebuild causal BTCUSDT feature matrices")
    parser.add_argument(
        "--daily-ohlcv",
        default=str(root / "artifacts/latest/data/BTCUSDT_1d_ohlcv.csv"),
    )
    parser.add_argument(
        "--intraday-ohlcv",
        default=None,
        help="Optional Binance 4h CSV; omitted for the production daily-only matrix",
    )
    parser.add_argument(
        "--output",
        default=str(root / "artifacts/rebuilt/features_daily.csv.gz"),
    )
    parser.add_argument(
        "--manifest",
        default=str(root / "artifacts/rebuilt/feature_manifest.json"),
    )
    return parser


def main() -> None:
    build_matrix(build_parser().parse_args())


if __name__ == "__main__":
    main()
