"""Offline ablation of the closed-daily model; never writes to PostgreSQL or Lark."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.calculation.engine import KlineRegimeEngine


def direction(state: str) -> str:
    return "UP" if state.endswith("_UP") else "DOWN" if state.endswith("_DOWN") else "RANGE"


def main() -> None:
    bars = pd.read_csv("outputs/BTCUSDT_1d_binance_spot_latest.csv")
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    labels = pd.read_csv(
        "outputs/BTCUSDT_V8_BUZHAN_2021_20260807.csv", usecols=["as_of_time", "stable_state"]
    )
    labels["date"] = pd.to_datetime(labels.as_of_time, utc=True).dt.strftime("%Y-%m-%d")
    report = {"start": "2021-01-01", "end": str(bars.timestamp.max().date()), "models": {}}
    new = load_config("configs/v2.5.closed_daily.toml")
    configs = {
        "closed_daily_original_width": replace(
            new, range=replace(new.range, absolute_enabled=False)
        ),
        "closed_daily_7d_5pct": new,
    }
    daily = labels[["date", "stable_state"]].rename(columns={"stable_state": "v8"})
    old = pd.read_csv("outputs/v25_vs_v8_accuracy_report/V25_VS_V8_DAILY_COMPARISON.csv")
    daily = daily.merge(old[["date", "v25_state"]], on="date", how="inner")
    for name, config in configs.items():
        print(f"calculating {name}", flush=True)
        results = KlineRegimeEngine(config).classify_history(bars)
        frame = pd.DataFrame({
            "date": [str(r.as_of_time.date()) for r in results],
            name: [r.stable_state.value for r in results],
        })
        daily = daily.merge(frame, on="date", how="inner")
    report["sample_count"] = len(daily)
    for name in ["v25_state", *configs]:
        predicted, actual = daily[name], daily.v8
        predicted_direction, actual_direction = predicted.map(direction), actual.map(direction)
        report["models"][name] = {
            "six_class_agreement_v8": float((predicted == actual).mean()),
            "direction_agreement_v8": float((predicted_direction == actual_direction).mean()),
            "direction_switches": int(
                predicted_direction.ne(predicted_direction.shift()).sum() - 1
            ),
            "state_switches": int(predicted.ne(predicted.shift()).sum() - 1),
            "state_counts": {str(k): int(v) for k, v in predicted.value_counts().items()},
        }
    report["width_change_direction_differences"] = int((
        daily.closed_daily_original_width.map(direction)
        != daily.closed_daily_7d_5pct.map(direction)
    ).sum())
    report["width_change_six_state_differences"] = int((
        daily.closed_daily_original_width != daily.closed_daily_7d_5pct
    ).sum())
    report["note"] = (
        "V8 is a hindsight manual reference. These are historical agreement figures, not forward "
        "accuracy. v25_state is from the previously generated preview11h comparison CSV."
    )
    output = Path("outputs/closed_daily_20261017")
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    daily.to_csv(output / "comparison.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
