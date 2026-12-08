from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from .constants import REGIME_LABELS
from .data import build_delayed_inference_map, load_stable_data
from .features import build_causal_features
from .kronos_features import extract_kronos_embeddings
from .modeling import decode_probabilities


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Classify the latest completed BTC daily candle")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--database-config", type=Path)
    source.add_argument("--snapshot", type=Path)
    source.add_argument("--api-url")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    bundle = joblib.load(args.bundle)
    frame, summary = load_stable_data(
        database_config=args.database_config,
        snapshot=args.snapshot,
        api_url=args.api_url,
    )
    compact = build_causal_features(frame)
    observation_days = int(bundle.get("observation_days", 1))
    target_positions, observation_positions = build_delayed_inference_map(
        feature_valid=compact.notna().all(axis=1).to_numpy(),
        observation_days=observation_days,
    )
    embeddings, _ = extract_kronos_embeddings(
        frame,
        observation_positions,
        lookback=int(bundle["lookback"]),
        batch_size=args.batch_size,
        device=args.device,
        cache_path=args.cache,
        model_source=args.model_path if args.model_path is not None else "NeoQuasar/Kronos-small",
        tokenizer_source=(
            args.tokenizer_path
            if args.tokenizer_path is not None
            else "NeoQuasar/Kronos-Tokenizer-base"
        ),
    )
    compact_values = compact.iloc[observation_positions].to_numpy(dtype=np.float32)
    feature_sets = {
        "传统因果特征": compact_values,
        "Kronos冻结表示": embeddings,
        "Kronos+因果特征": np.column_stack([embeddings, compact_values]),
    }
    results = {}
    for name, classifier in bundle["classifiers"].items():
        probabilities = classifier.predict_proba(feature_sets[name])
        decoded, smoothed = decode_probabilities(probabilities, **bundle["decoders"][name])
        results[name] = {
            "state": REGIME_LABELS[int(decoded[-1])],
            "score": float(smoothed[-1].max()),
            "raw_state": REGIME_LABELS[int(probabilities[-1].argmax())],
        }
    latest_target = frame.iloc[int(target_positions[-1])]
    latest_observation = frame.iloc[int(observation_positions[-1])]
    payload = {
        "date": latest_target["date"].date().isoformat(),
        "observation_date": latest_observation["date"].date().isoformat(),
        "observation_days": observation_days,
        "classification_delay_days": observation_days - 1,
        "source_last_date": summary.last_date,
        "actual_state_if_available": latest_target["state"],
        "selected_model": bundle["selected_model"],
        "selected_prediction": results[bundle["selected_model"]],
        "all_predictions": results,
        "score_warning": "relative classifier score; not a calibrated trading probability",
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
