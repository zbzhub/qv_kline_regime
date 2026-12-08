from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from kline_regime.stable_delay import run_stable_delay_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retrain and evaluate the Wilson model on Stable labels with delayed observation"
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--observation-days", type=int, required=True)
    parser.add_argument("--validation-start", default="2025-04-08")
    parser.add_argument("--test-start", default="2025-11-22")
    parser.add_argument("--n-estimators", type=int, default=900)
    parser.add_argument("--random-state", type=int, default=20260811)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_stable_delay_experiment(
        snapshot=args.snapshot,
        output_dir=args.output_dir,
        observation_days=args.observation_days,
        validation_start=args.validation_start,
        test_start=args.test_start,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )
    metrics = result["test_decoded_metrics"]
    print(
        json.dumps(
            {
                "observation_days": args.observation_days,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "decoder": result["decoder_params"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
