from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_features
from .train import smooth_probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a fitted V7 six-class regime model")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-date", default=None)
    return parser.parse_args()


def main() -> int:
    from joblib import load

    args = parse_args()
    artifact = load(args.model.resolve())
    bars = pd.read_csv(args.bars.resolve())
    bundle = build_features(bars)
    input_features = list(artifact["input_features"])
    missing = sorted(set(input_features) - set(bundle.frame.columns))
    if missing:
        raise ValueError(f"input bars cannot produce required model features: {missing}")
    matrix = bundle.frame[input_features].to_numpy(dtype=float)
    probabilities = artifact["pipeline"].predict_proba(matrix)
    transition = artifact.get("transition_matrix")
    if transition is not None:
        transition = np.asarray(transition, dtype=float)
    predictions, filtered = smooth_probabilities(
        probabilities,
        alpha=float(artifact["ema_alpha"]),
        confirmation_days=int(artifact["confirmation_days"]),
        transition=transition if artifact.get("decoder") == "markov" else None,
        transition_weight=float(artifact.get("transition_weight", 0.0)),
    )
    classes = list(artifact["classes"])
    output = bundle.frame[["timestamp"]].copy()
    output["predicted_state"] = [classes[index] for index in predictions]
    output["confidence"] = filtered[np.arange(len(predictions)), predictions]
    for index, state in enumerate(classes):
        output[f"probability_{state.lower()}"] = filtered[:, index]
    if args.start_date:
        start = pd.Timestamp(args.start_date, tz="UTC")
        output = output.loc[output["timestamp"] >= start]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"wrote {len(output)} predictions to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
