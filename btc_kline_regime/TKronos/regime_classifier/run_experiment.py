from __future__ import annotations

import argparse
import json
import platform
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .constants import (
    DEFAULT_LOOKBACK,
    DEFAULT_TEST_START,
    DEFAULT_VALIDATION_START,
    REGIME_LABELS,
)
from .data import assign_time_splits, build_delayed_training_map, load_stable_data
from .features import build_causal_features
from .kronos_features import extract_kronos_embeddings
from .modeling import (
    boundary_tolerant_accuracy,
    decode_probabilities,
    evaluate_predictions,
    fit_candidates,
    sample_weights,
    tune_causal_decoder,
)
from .report import write_html_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and test a causal Kronos regime classifier")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--database-config", type=Path)
    source.add_argument("--snapshot", type=Path)
    source.add_argument("--api-url")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    parser.add_argument(
        "--observation-days",
        type=int,
        default=1,
        help="number of daily candles observed from target day D through D+n-1",
    )
    parser.add_argument("--validation-start", default=DEFAULT_VALIDATION_START)
    parser.add_argument("--test-start", default=DEFAULT_TEST_START)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-source-label")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    _set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame, data_summary = load_stable_data(
        database_config=args.database_config,
        snapshot=args.snapshot,
        api_url=args.api_url,
    )
    frame = assign_time_splits(
        frame,
        validation_start=args.validation_start,
        test_start=args.test_start,
        lookback=args.lookback,
    )
    compact = build_causal_features(frame)
    delayed_map = build_delayed_training_map(
        frame,
        feature_valid=compact.notna().all(axis=1).to_numpy(),
        observation_days=args.observation_days,
    )
    target_positions = delayed_map.target_positions
    observation_positions = delayed_map.observation_positions
    sample_rows = frame.iloc[target_positions].reset_index(drop=True)
    observation_rows = frame.iloc[observation_positions].reset_index(drop=True)
    compact_values = compact.iloc[observation_positions].to_numpy(dtype=np.float32)
    embeddings, kronos_metadata = extract_kronos_embeddings(
        frame,
        observation_positions,
        lookback=args.lookback,
        batch_size=args.batch_size,
        device=args.device,
        cache_path=args.output_dir / f"kronos_embeddings_{args.observation_days}d.npz",
        model_source=args.model_path if args.model_path is not None else "NeoQuasar/Kronos-small",
        tokenizer_source=(
            args.tokenizer_path
            if args.tokenizer_path is not None
            else "NeoQuasar/Kronos-Tokenizer-base"
        ),
    )
    labels = np.array([REGIME_LABELS.index(value) for value in sample_rows["state"]], dtype=int)
    split_masks = {
        name: sample_rows["split"].eq(name).to_numpy()
        for name in ("train", "validation", "test")
    }
    feature_sets = {
        "传统因果特征": (compact_values, False, None),
        "Kronos冻结表示": (embeddings, True, None),
        "Kronos+因果特征": (
            np.column_stack([embeddings, compact_values]),
            False,
            embeddings.shape[1],
        ),
    }
    train_rows = sample_rows.loc[split_masks["train"]].reset_index(drop=True)
    train_weight = sample_weights(train_rows)
    model_results: dict[str, dict] = {}
    fitted_models = {}
    prediction_store: dict[str, dict[str, np.ndarray]] = {}
    for name, (features, use_pca, hybrid_split_index) in feature_sets.items():
        fitted, trials = fit_candidates(
            name,
            features[split_masks["train"]],
            labels[split_masks["train"]],
            train_weight,
            features[split_masks["validation"]],
            labels[split_masks["validation"]],
            use_pca=use_pca,
            hybrid_split_index=hybrid_split_index,
        )
        validation_probabilities = fitted.predict_proba(features[split_masks["validation"]])
        decoder, decoder_trials = tune_causal_decoder(
            validation_probabilities,
            labels[split_masks["validation"]],
        )
        validation_raw = validation_probabilities.argmax(axis=1)
        validation_decoded, _ = decode_probabilities(validation_probabilities, **decoder)
        test_probabilities = fitted.predict_proba(features[split_masks["test"]])
        test_raw = test_probabilities.argmax(axis=1)
        test_decoded, smoothed_probabilities = decode_probabilities(test_probabilities, **decoder)
        validation_metrics = evaluate_predictions(
            labels[split_masks["validation"]], validation_decoded
        )
        test_raw_metrics = evaluate_predictions(labels[split_masks["test"]], test_raw)
        test_decoded_metrics = evaluate_predictions(labels[split_masks["test"]], test_decoded)
        model_results[name] = {
            "input_dimension": fitted.input_dimension,
            "projected_dimension": fitted.projected_dimension,
            "selected_c": fitted.c_value,
            "decoder": decoder,
            "validation_trials": trials,
            "decoder_trials": decoder_trials,
            "validation_decoded": validation_metrics,
            "test_raw": test_raw_metrics,
            "test_decoded": test_decoded_metrics,
            "boundary_tolerant_accuracy": boundary_tolerant_accuracy(
                labels[split_masks["test"]], test_decoded, days=3
            ),
        }
        fitted_models[name] = fitted
        prediction_store[name] = {
            "raw": test_raw,
            "decoded": test_decoded,
            "probabilities": test_probabilities,
            "smoothed_probabilities": smoothed_probabilities,
        }
    validation_leader = max(
        model_results,
        key=lambda name: model_results[name]["validation_decoded"]["macro_f1_fixed_six"],
    )
    baseline_name = "传统因果特征"
    baseline_score = model_results[baseline_name]["validation_decoded"]["macro_f1_fixed_six"]
    leader_score = model_results[validation_leader]["validation_decoded"]["macro_f1_fixed_six"]
    selected_name = validation_leader if leader_score >= baseline_score + 0.03 else baseline_name
    selected_predictions = prediction_store[selected_name]
    test_rows = sample_rows.loc[split_masks["test"]].reset_index(drop=True)
    y_test = labels[split_masks["test"]]
    predictions = pd.DataFrame(
        {
            "date": test_rows["date"].dt.date.astype(str),
            "observation_date": observation_rows.loc[
                split_masks["test"], "date"
            ].dt.date.astype(str).reset_index(drop=True),
            "actual_state": [REGIME_LABELS[value] for value in y_test],
            "raw_predicted_state": [REGIME_LABELS[value] for value in selected_predictions["raw"]],
            "predicted_state": [REGIME_LABELS[value] for value in selected_predictions["decoded"]],
            "confidence": selected_predictions["smoothed_probabilities"].max(axis=1),
            "segment_id": test_rows["segment_id"].to_numpy(),
            "boundary_distance": test_rows["boundary_distance"].to_numpy(),
        }
    )
    for index, label in enumerate(REGIME_LABELS):
        predictions[f"prob_{label.lower()}"] = selected_predictions["smoothed_probabilities"][:, index]
    prediction_slugs = {
        "传统因果特征": "causal",
        "Kronos冻结表示": "kronos",
        "Kronos+因果特征": "hybrid",
    }
    latest_predictions = {}
    for name, values in prediction_store.items():
        slug = prediction_slugs[name]
        predictions[f"pred_{slug}"] = [REGIME_LABELS[value] for value in values["decoded"]]
        predictions[f"confidence_{slug}"] = values["smoothed_probabilities"].max(axis=1)
        latest_predictions[name] = {
            "state": REGIME_LABELS[int(values["decoded"][-1])],
            "confidence": float(values["smoothed_probabilities"][-1].max()),
        }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment = {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": args.data_source_label or data_summary.source,
        "first_date": data_summary.first_date,
        "last_date": data_summary.last_date,
        "rows": data_summary.rows,
        "segments": data_summary.segments,
        "lookback": args.lookback,
        "observation_days": args.observation_days,
        "classification_delay_days": args.observation_days - 1,
        "unclassified_tail_rows": delayed_map.unclassified_tail_rows,
        "purged_cross_split_rows": delayed_map.purged_cross_split_rows,
        "seed": args.seed,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "kronos": asdict(kronos_metadata),
        "splits": _split_summary(sample_rows),
        "test_class_counts": {
            label: int((test_rows["state"] == label).sum()) for label in REGIME_LABELS
        },
        "all_class_counts": {
            label: int((frame["state"] == label).sum()) for label in REGIME_LABELS
        },
        "selected_model": selected_name,
        "validation_leader": validation_leader,
        "selection_guard_macro_f1": 0.03,
        "latest_predictions": latest_predictions,
        "models": model_results,
    }
    predictions.to_csv(args.output_dir / "locked_test_predictions.csv", index=False)
    (args.output_dir / "experiment.json").write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    joblib.dump(
        {
            "classifiers": fitted_models,
            "classifier": fitted_models[selected_name],
            "selected_model": selected_name,
            "decoder": model_results[selected_name]["decoder"],
            "decoders": {name: values["decoder"] for name, values in model_results.items()},
            "lookback": args.lookback,
            "observation_days": args.observation_days,
            "compact_feature_names": compact.columns.to_list(),
            "kronos": asdict(kronos_metadata),
            "labels": REGIME_LABELS,
            "evaluation_test_start": args.test_start,
        },
        args.output_dir / "evaluation_model.joblib",
    )
    write_html_report(
        args.output_dir / "KRONOS_REGIME_TEST_REPORT.html",
        frame=frame,
        predictions=predictions,
        experiment=experiment,
    )
    print(json.dumps({
        "selected_model": selected_name,
        "observation_days": args.observation_days,
        "test_accuracy": model_results[selected_name]["test_decoded"]["accuracy"],
        "test_macro_f1": model_results[selected_name]["test_decoded"]["macro_f1_fixed_six"],
        "output_dir": str(args.output_dir.resolve()),
    }, ensure_ascii=False))


def _split_summary(rows: pd.DataFrame) -> dict[str, dict[str, int | str]]:
    summary = {}
    for name in ("train", "validation", "test"):
        group = rows.loc[rows["split"] == name]
        summary[name] = {
            "start": group["date"].iloc[0].date().isoformat(),
            "end": group["date"].iloc[-1].date().isoformat(),
            "rows": len(group),
            "segments": int(group["segment_id"].nunique()),
        }
    return summary


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    main()
