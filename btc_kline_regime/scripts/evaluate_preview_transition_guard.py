from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from btc_kline_regime.experiments.v2_direction_study import (
    STATE_DIRECTION,
    direction_metrics,
)


def confirm_with_preview_guard(
    raw: np.ndarray,
    preview_score: np.ndarray,
    preview_move: np.ndarray,
    *,
    confirmation_days: int,
    fast_score: float,
    veto_score: float,
    min_move: float,
) -> np.ndarray:
    stable = None
    pending = None
    pending_days = 0
    output = []
    for value, score, move in zip(raw.astype(str), preview_score, preview_move, strict=True):
        if stable is None:
            stable = value
        elif value == stable:
            pending = None
            pending_days = 0
        else:
            preview_direction = "UP" if score > 0.0 else "DOWN"
            strong_veto = abs(score) >= veto_score and abs(move) >= min_move
            target_directional = value in {"UP", "DOWN"}
            veto = (
                strong_veto
                and (
                    (target_directional and preview_direction != value)
                    or (value == "RANGE" and stable == preview_direction)
                )
            )
            if veto:
                pending = None
                pending_days = 0
                output.append(stable)
                continue
            required = confirmation_days
            if (
                target_directional
                and preview_direction == value
                and abs(score) >= fast_score
                and abs(move) >= min_move
            ):
                required = 1
            if pending == value:
                pending_days += 1
            else:
                pending = value
                pending_days = 1
            if pending_days >= required:
                stable = value
                pending = None
                pending_days = 0
        output.append(stable)
    return np.asarray(output, dtype=object)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.daily)
    frame["base_raw_direction"] = frame["raw_state"].map(STATE_DIRECTION)
    train = pd.to_datetime(frame["date"]) <= pd.Timestamp("2024-12-31")
    validation = ~train
    train_years = pd.to_datetime(frame.loc[train, "date"]).dt.year.to_numpy()
    rows = []
    for fast_score in (50.0, 70.0, 101.0):
        for veto_score in (30.0, 50.0, 70.0, 101.0):
            for min_move in (0.20, 0.40, 0.60):
                predicted = confirm_with_preview_guard(
                    frame["base_raw_direction"].to_numpy(),
                    frame["preview_direction_score"].to_numpy(dtype=float),
                    frame["preview_move_atr"].to_numpy(dtype=float),
                    confirmation_days=2,
                    fast_score=fast_score,
                    veto_score=veto_score,
                    min_move=min_move,
                )
                train_metrics = direction_metrics(
                    frame.loc[train, "reference_direction"].to_numpy(), predicted[train]
                )
                validation_metrics = direction_metrics(
                    frame.loc[validation, "reference_direction"].to_numpy(), predicted[validation]
                )
                yearly_scores = []
                train_reference = frame.loc[train, "reference_direction"].to_numpy()
                train_prediction = predicted[train]
                for year in sorted(set(train_years)):
                    year_mask = train_years == year
                    yearly_scores.append(
                        direction_metrics(
                            train_reference[year_mask], train_prediction[year_mask]
                        )["predictive_score"]
                    )
                robust_objective = (
                    0.60 * train_metrics["objective"]
                    + 0.25 * float(np.mean(yearly_scores))
                    + 0.15 * float(np.min(yearly_scores))
                    - 0.05 * float(np.std(yearly_scores))
                )
                rows.append(
                    {
                        "fast_score": fast_score,
                        "veto_score": veto_score,
                        "min_move": min_move,
                        "train_robust_objective": robust_objective,
                        **{f"train_{key}": value for key, value in train_metrics.items()},
                        **{f"validation_{key}": value for key, value in validation_metrics.items()},
                    }
                )
    result = pd.DataFrame(rows).sort_values(
        ["train_robust_objective", "train_objective"], ascending=False
    )
    print(result.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
