"""Export the V7 historical labels as a compact, analysis-ready daily CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

STATE_NAMES = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}


def export_v7_regimes(input_path: Path, output_path: Path) -> pd.DataFrame:
    source = pd.read_csv(input_path)
    required = {
        "as_of_time",
        "symbol",
        "market",
        "interval",
        "stable_state",
        "manual_segment_id",
        "confidence",
        "visual_rationale",
        "calculation_version",
        "model_algorithm",
        "calculation_mode",
        "data_source",
        "feature_hindsight_label",
    }
    missing = sorted(required.difference(source.columns))
    if missing:
        raise ValueError(f"V7 source file is missing columns: {', '.join(missing)}")

    source["as_of_time"] = pd.to_datetime(source["as_of_time"], utc=True)
    source = source.sort_values("as_of_time").reset_index(drop=True)
    segment_dates = source.groupby("manual_segment_id", dropna=False)["as_of_time"].agg(
        segment_start_date="min",
        segment_end_date="max",
        segment_duration_days="count",
    )
    segments = source.join(segment_dates, on="manual_segment_id")
    result = pd.DataFrame(
        {
            "as_of_date_utc": segments["as_of_time"].dt.strftime("%Y-%m-%d"),
            "symbol": segments["symbol"],
            "market": segments["market"],
            "interval": segments["interval"],
            "regime_code": segments["stable_state"],
            "regime_name_cn": segments["stable_state"].map(STATE_NAMES),
            "segment_id": segments["manual_segment_id"],
            "segment_start_date": segments["segment_start_date"].dt.strftime("%Y-%m-%d"),
            "segment_end_date": segments["segment_end_date"].dt.strftime("%Y-%m-%d"),
            "segment_duration_days": segments["segment_duration_days"],
            "confidence": segments["confidence"],
            "visual_rationale": segments["visual_rationale"],
            "calculation_version": segments["calculation_version"],
            "model_algorithm": segments["model_algorithm"],
            "calculation_mode": segments["calculation_mode"],
            "data_source": segments["data_source"],
            "hindsight_label": segments["feature_hindsight_label"].astype(bool),
        }
    )

    if result["regime_name_cn"].isna().any():
        unknown = sorted(result.loc[result["regime_name_cn"].isna(), "regime_code"].unique())
        raise ValueError(f"unknown V7 regime codes: {', '.join(unknown)}")
    if result["as_of_date_utc"].duplicated().any():
        raise ValueError("V7 export contains duplicate daily labels")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/v7_daily_2016_latest.csv"),
        help="full V7 historical snapshot CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/BTCUSDT_V7_KLINE_REGIME_2016_20260807.csv"),
        help="compact daily V7 label CSV",
    )
    args = parser.parse_args()
    result = export_v7_regimes(args.input, args.output)
    print(
        {
            "output": str(args.output),
            "rows": len(result),
            "first_date": result["as_of_date_utc"].iloc[0],
            "last_date": result["as_of_date_utc"].iloc[-1],
            "segments": int(result["segment_id"].nunique()),
        }
    )


if __name__ == "__main__":
    main()
