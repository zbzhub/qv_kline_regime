from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

STATES = {
    "UNILATERAL_UP",
    "CHOPPY_UP",
    "NARROW_RANGE",
    "WIDE_RANGE",
    "CHOPPY_DOWN",
    "UNILATERAL_DOWN",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the V3.4 segmentation and ML release")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--segmentation-metadata", type=Path, required=True)
    parser.add_argument("--segmentation-report", type=Path, required=True)
    parser.add_argument("--ml-run-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bars = pd.read_csv(args.bars)
    daily = pd.read_csv(args.daily)
    segments = pd.read_csv(args.segments)
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="raise")
    daily_time = "as_of_time" if "as_of_time" in daily else "timestamp"
    daily[daily_time] = pd.to_datetime(daily[daily_time], utc=True, errors="raise")
    segments["start_time"] = pd.to_datetime(segments["start_time"], utc=True, errors="raise")
    segments["end_time"] = pd.to_datetime(segments["end_time"], utc=True, errors="raise")
    segmentation = json.loads(args.segmentation_metadata.read_text(encoding="utf-8"))
    ml_metadata = json.loads((args.ml_run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    summary = ml_metadata["summary"]
    run_meta = ml_metadata["run_meta"]

    _assert_daily_continuity(bars["timestamp"], "bars")
    _assert_daily_continuity(daily[daily_time], "labels")
    assert bars["timestamp"].iloc[0].date().isoformat() == "2015-07-20"
    assert daily[daily_time].iloc[0].date().isoformat() == "2016-01-01"
    assert daily[daily_time].iloc[-1] == bars["timestamp"].iloc[-1]
    assert set(daily["stable_state"]) == STATES
    assert set(segments["state"]) == STATES
    assert not segments["state"].eq(segments["state"].shift()).iloc[1:].any()
    assert segments["duration"].astype(int).min() >= 10

    label_start = daily[daily_time].iloc[0]
    covered_days = sum(
        max(
            0,
            (segment.end_time - max(segment.start_time, label_start)).days + 1,
        )
        for segment in segments.itertuples(index=False)
        if segment.end_time >= label_start
    )
    assert covered_days == len(daily)
    assert segmentation["input_rows"] == len(bars)
    assert segmentation["daily_rows"] == len(daily)
    assert segmentation["segments"] == len(segments)
    assert segmentation["calculation_version"] == "v3.4.0"
    assert segmentation["join"]["overlap_rows"] == 30

    segmentation_html = args.segmentation_report.read_text(encoding="utf-8")
    for phrase in (
        "BTC V3.4分层全历史形态报告",
        "两层判断流程",
        "2016-01-01",
        "Coinbase",
        "Binance",
    ):
        assert phrase in segmentation_html

    assert summary["sample_rows"] == len(daily)
    assert summary["train_rows"] + summary["test_rows"] == len(daily)
    assert summary["train_end"] < summary["test_start"]
    assert not summary["test_absent_classes"]
    assert summary["predicted_runs"] < 100
    assert summary["validation_run_ratio"] <= 2.0
    assert summary["test_accuracy"] > summary["baseline_accuracy"]
    assert set(run_meta["gpu_models_completed"]) == {"XGBoost GPU", "CatBoost GPU"}
    assert run_meta["feature_policy_name"] == "price-only"
    assert (args.ml_run_dir / "v3_4_regime_classifier.joblib").stat().st_size > 1_000_000

    ml_report = args.ml_run_dir / "V3_4_HIERARCHICAL_BTC_KLINE_REGIME_ML_REPORT.html"
    ml_html = ml_report.read_text(encoding="utf-8")
    for phrase in (
        "BTC V3.4分层全历史标签 K线形态六分类训练报告",
        "0.50至2.00",
        "CatBoost GPU",
        f"{summary['predicted_runs']} / {summary['true_runs']}",
    ):
        assert phrase in ml_html

    result = {
        "status": "PASS",
        "bars": len(bars),
        "labels": len(daily),
        "segments": len(segments),
        "label_period": [
            daily[daily_time].iloc[0].date().isoformat(),
            daily[daily_time].iloc[-1].date().isoformat(),
        ],
        "ml_winner": summary["best_display_name"],
        "test_accuracy": summary["test_accuracy"],
        "baseline_accuracy": summary["baseline_accuracy"],
        "test_macro_f1": summary["test_macro_f1"],
        "predicted_vs_true_runs": [summary["predicted_runs"], summary["true_runs"]],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _assert_daily_continuity(values: pd.Series, label: str) -> None:
    assert values.is_monotonic_increasing, f"{label} are not sorted"
    assert values.is_unique, f"{label} contain duplicate dates"
    assert values.diff().dropna().eq(pd.Timedelta(days=1)).all(), f"{label} contain gaps"


if __name__ == "__main__":
    raise SystemExit(main())
