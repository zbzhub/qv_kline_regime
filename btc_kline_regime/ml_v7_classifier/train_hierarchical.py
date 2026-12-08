from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import warnings
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .hierarchical import CLASS_TO_FAMILY, FAMILY_CLASS_INDICES, MACRO_CLASSES, HierarchicalPipeline
from .reporting import build_html_report
from .train import (
    CLASSES,
    MAX_VALIDATION_RUN_RATIO,
    MIN_VALIDATION_RUN_RATIO,
    ModelSpec,
    boundary_distance,
    chronological_folds,
    classification_metrics,
    count_runs,
    create_model,
    estimate_transition_matrix,
    json_ready,
    load_dataset,
    nvidia_summary,
    package_versions,
    sample_weights,
    select_smoothing_candidate,
    smooth_probabilities,
)

SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train V7 as direction first, then subtype within each direction"
    )
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--gap-days", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--report-filename", default="V7_HIERARCHICAL_ML_REPORT.html")
    parser.add_argument("--model-filename", default="v7_hierarchical_regime_classifier.joblib")
    return parser.parse_args()


def hierarchical_specs(*, quick: bool) -> list[ModelSpec]:
    specs = [
        ModelSpec(
            "h_logreg_summary_c03", "LogisticRegression", "v7_visual_summary", None, {"C": 0.3}
        ),
        ModelSpec("h_rf_core_leaf3", "RandomForest", "price_core", None, {"min_samples_leaf": 3}),
        ModelSpec(
            "h_rf_summary_leaf5", "RandomForest", "v7_visual_summary", None, {"min_samples_leaf": 5}
        ),
        ModelSpec(
            "h_rf_visual_leaf5", "RandomForest", "v7_visual_core", None, {"min_samples_leaf": 5}
        ),
        ModelSpec(
            "h_extra_summary_leaf3",
            "ExtraTrees",
            "v7_visual_summary",
            None,
            {"min_samples_leaf": 3},
        ),
        ModelSpec(
            "h_extra_visual_leaf5", "ExtraTrees", "v7_visual_core", None, {"min_samples_leaf": 5}
        ),
        ModelSpec(
            "h_hist_summary_leaf15",
            "HistGradientBoosting",
            "v7_visual_summary",
            None,
            {"min_samples_leaf": 15},
        ),
        ModelSpec(
            "h_hist_visual_leaf20",
            "HistGradientBoosting",
            "v7_visual_core",
            None,
            {"min_samples_leaf": 20},
        ),
    ]
    if quick:
        keep = {"h_rf_core_leaf3", "h_extra_summary_leaf3", "h_hist_summary_leaf15"}
        return [spec for spec in specs if spec.experiment_id in keep]
    return specs


def _fit_pipeline(
    matrix: np.ndarray,
    target: np.ndarray,
    columns: list[str],
    spec: ModelSpec,
) -> HierarchicalPipeline:
    return HierarchicalPipeline.fit(
        matrix,
        target,
        columns,
        lambda: create_model(spec, device="cpu"),
        sample_weights,
        selector_k=spec.selector_k,
    )


def _smoothing_grid() -> list[tuple[str, float, int, float]]:
    candidates = [
        ("ema", alpha, confirmation, 0.0)
        for alpha in (1.0, 0.70, 0.45)
        for confirmation in (1, 2, 3, 5, 7, 10)
    ]
    candidates.extend(
        ("markov", alpha, confirmation, weight)
        for alpha in (1.0, 0.70)
        for confirmation in (1, 2, 3, 5, 7)
        for weight in (0.15, 0.30, 0.60, 1.0)
    )
    return candidates


def run_validation(
    dataset: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    train_count: int,
    specs: list[ModelSpec],
    *,
    fold_count: int,
    gap_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    folds = chronological_folds(train_count, fold_count, gap_days)
    target = dataset["target"].to_numpy(dtype=int)
    experiment_rows: list[dict[str, Any]] = []
    smoothing_rows: list[dict[str, Any]] = []
    for number, spec in enumerate(specs, start=1):
        columns = feature_sets[spec.feature_set]
        matrix = dataset[columns].to_numpy(dtype=float)
        fold_outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        fit_seconds = 0.0
        print(f"[{number:02d}/{len(specs):02d}] {spec.display_name}", flush=True)
        for fold_number, (fit_index, validation_index) in enumerate(folds, start=1):
            started = time.perf_counter()
            fitted = _fit_pipeline(matrix[fit_index], target[fit_index], columns, spec)
            fit_seconds += time.perf_counter() - started
            fold_outputs.append(
                (
                    target[validation_index],
                    fitted.predict_proba(matrix[validation_index]),
                    estimate_transition_matrix(target[fit_index], len(CLASSES)),
                )
            )
            print(
                f"  fold {fold_number}: train={len(fit_index)} validation={len(validation_index)}",
                flush=True,
            )
        candidates: list[dict[str, Any]] = []
        for decoder, alpha, confirmation_days, transition_weight in _smoothing_grid():
            metrics = []
            run_ratios = []
            for y_true, probabilities, transition in fold_outputs:
                y_pred, _ = smooth_probabilities(
                    probabilities,
                    alpha=alpha,
                    confirmation_days=confirmation_days,
                    transition=transition if decoder == "markov" else None,
                    transition_weight=transition_weight,
                )
                metrics.append(classification_metrics(y_true, y_pred))
                run_ratios.append(count_runs(y_pred) / max(count_runs(y_true), 1))
            macro_f1 = np.array([item["macro_f1"] for item in metrics])
            row = {
                "experiment_id": spec.experiment_id,
                "decoder": decoder,
                "ema_alpha": alpha,
                "confirmation_days": confirmation_days,
                "transition_weight": transition_weight,
                "validation_macro_f1_mean": float(macro_f1.mean()),
                "validation_macro_f1_std": float(macro_f1.std(ddof=0)),
                "validation_accuracy_mean": float(np.mean([item["accuracy"] for item in metrics])),
                "validation_balanced_accuracy_mean": float(
                    np.mean([item["balanced_accuracy"] for item in metrics])
                ),
                "validation_weighted_f1_mean": float(
                    np.mean([item["weighted_f1"] for item in metrics])
                ),
                "validation_run_ratio_mean": float(np.mean(run_ratios)),
            }
            row["validation_stability_eligible"] = bool(
                MIN_VALIDATION_RUN_RATIO
                <= row["validation_run_ratio_mean"]
                <= MAX_VALIDATION_RUN_RATIO
            )
            smoothing_rows.append(row)
            candidates.append(row)
        best = select_smoothing_candidate(candidates)
        experiment_rows.append(
            {
                **best,
                "display_name": f"分层 | {spec.display_name}",
                "model_family": spec.model_family,
                "feature_set": spec.feature_set,
                "selector_k": spec.selector_k or 0,
                "input_feature_count": len(columns),
                "fit_seconds": fit_seconds,
                "params_json": json.dumps(spec.params, ensure_ascii=False, sort_keys=True),
            }
        )
        print(
            f"  best Macro F1={best['validation_macro_f1_mean']:.4f}, "
            f"run ratio={best['validation_run_ratio_mean']:.2f}",
            flush=True,
        )
    return pd.DataFrame(experiment_rows), pd.DataFrame(smoothing_rows)


def _layer_metrics(
    pipeline: HierarchicalPipeline,
    matrix: np.ndarray,
    target: np.ndarray,
) -> pd.DataFrame:
    from sklearn.metrics import accuracy_score, f1_score

    macro_probabilities, subtype_probabilities = pipeline.predict_layers(matrix)
    true_macro = CLASS_TO_FAMILY[target]
    rows = [
        {
            "layer": "direction",
            "scope": "UP/RANGE/DOWN",
            "samples": len(target),
            "accuracy": float(accuracy_score(true_macro, np.argmax(macro_probabilities, axis=1))),
            "macro_f1": float(
                f1_score(true_macro, np.argmax(macro_probabilities, axis=1), average="macro")
            ),
        }
    ]
    for family, class_indices in FAMILY_CLASS_INDICES.items():
        mask = np.isin(target, class_indices)
        local_true = np.where(target[mask] == class_indices[0], 0, 1)
        local_pred = np.argmax(subtype_probabilities[family][mask], axis=1)
        rows.append(
            {
                "layer": "subtype",
                "scope": family,
                "samples": int(mask.sum()),
                "accuracy": float(accuracy_score(local_true, local_pred)),
                "macro_f1": float(f1_score(local_true, local_pred, average="macro")),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    from joblib import dump
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    args = parse_args()
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    np.random.seed(SEED)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC)
    print("Building strictly trailing price and visual-path features...", flush=True)
    dataset, bundle = load_dataset(args.bars.resolve(), args.labels.resolve(), label_name="V7")
    sample_count = len(dataset)
    train_count = math.floor(sample_count * 0.80)
    specs = hierarchical_specs(quick=args.quick)
    experiments, smoothing = run_validation(
        dataset,
        bundle.feature_sets,
        train_count,
        specs,
        fold_count=args.folds,
        gap_days=args.gap_days,
    )
    ranked = experiments.sort_values(
        ["validation_macro_f1_mean", "validation_macro_f1_std"],
        ascending=[False, True],
    )
    winner_row = ranked.iloc[0]
    winner = next(spec for spec in specs if spec.experiment_id == winner_row["experiment_id"])
    columns = bundle.feature_sets[winner.feature_set]
    matrix = dataset[columns].to_numpy(dtype=float)
    target = dataset["target"].to_numpy(dtype=int)
    print(f"Retraining winner on first 80%: {winner.display_name}", flush=True)
    fitted = _fit_pipeline(matrix[:train_count], target[:train_count], columns, winner)
    raw_probabilities = fitted.predict_proba(matrix[train_count:])
    transition = estimate_transition_matrix(target[:train_count], len(CLASSES))
    decoder = str(winner_row["decoder"])
    predictions, filtered = smooth_probabilities(
        raw_probabilities,
        alpha=float(winner_row["ema_alpha"]),
        confirmation_days=int(winner_row["confirmation_days"]),
        transition=transition if decoder == "markov" else None,
        transition_weight=float(winner_row["transition_weight"]),
    )
    y_test = target[train_count:]
    metrics = classification_metrics(y_test, predictions)
    confusion = confusion_matrix(y_test, predictions, labels=np.arange(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predictions, labels=np.arange(len(CLASSES)), zero_division=0
    )
    per_class = pd.DataFrame(
        {"class": CLASSES, "precision": precision, "recall": recall, "f1": f1, "support": support}
    )
    distances = boundary_distance(y_test)
    test_frame = dataset.iloc[train_count:][["timestamp", "close", "stable_state"]].copy()
    test_frame["true_index"] = y_test
    test_frame["pred_index"] = predictions
    test_frame["raw_pred_index"] = np.argmax(raw_probabilities, axis=1)
    test_frame["true_state"] = [CLASSES[index] for index in y_test]
    test_frame["pred_state"] = [CLASSES[index] for index in predictions]
    test_frame["confidence"] = filtered[np.arange(len(predictions)), predictions]
    test_frame["correct"] = y_test == predictions
    test_frame["boundary_distance"] = distances
    quarterly_rows = []
    quarters = test_frame["timestamp"].dt.tz_convert(None).dt.to_period("Q").astype(str)
    for quarter, indexes in test_frame.groupby(quarters).groups.items():
        positions = test_frame.index.get_indexer(indexes)
        quarterly_rows.append(
            {
                "quarter": quarter,
                "samples": len(positions),
                **classification_metrics(y_test[positions], predictions[positions]),
            }
        )
    quarterly = pd.DataFrame(quarterly_rows)
    train_distribution = dataset.iloc[:train_count]["stable_state"].value_counts().to_dict()
    test_distribution = dataset.iloc[train_count:]["stable_state"].value_counts().to_dict()
    majority = int(np.bincount(target[:train_count], minlength=len(CLASSES)).argmax())
    baseline = classification_metrics(y_test, np.full(len(y_test), majority, dtype=int))
    near_boundary = distances <= 3
    summary = {
        "label_name": "V7 分层模型",
        "feature_policy": "仅使用截至当日可得的价格和目视路径特征；不使用后视分段字段",
        "sample_rows": sample_count,
        "bars_start": pd.to_datetime(bundle.frame.iloc[0]["timestamp"], utc=True)
        .date()
        .isoformat(),
        "best_display_name": f"方向层 + 子形态层；{winner.display_name}",
        "selected_feature_count": len(columns),
        "decoder": decoder,
        "ema_alpha": float(winner_row["ema_alpha"]),
        "confirmation_days": int(winner_row["confirmation_days"]),
        "transition_weight": float(winner_row["transition_weight"]),
        "validation_macro_f1": float(winner_row["validation_macro_f1_mean"]),
        "validation_run_ratio": float(winner_row["validation_run_ratio_mean"]),
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_macro_f1_observed": metrics["macro_f1_observed"],
        "test_balanced_accuracy": metrics["balanced_accuracy"],
        "test_weighted_f1": metrics["weighted_f1"],
        "baseline_accuracy": baseline["accuracy"],
        "train_start": dataset.iloc[0]["timestamp"].date().isoformat(),
        "train_end": dataset.iloc[train_count - 1]["timestamp"].date().isoformat(),
        "test_start": dataset.iloc[train_count]["timestamp"].date().isoformat(),
        "test_end": dataset.iloc[-1]["timestamp"].date().isoformat(),
        "train_rows": train_count,
        "test_rows": sample_count - train_count,
        "train_distribution": train_distribution,
        "test_distribution": test_distribution,
        "test_absent_classes": [name for name in CLASSES if test_distribution.get(name, 0) == 0],
        "true_runs": count_runs(y_test),
        "predicted_runs": count_runs(predictions),
        "boundary_accuracy": float(np.mean(predictions[near_boundary] == y_test[near_boundary])),
        "interior_accuracy": float(np.mean(predictions[~near_boundary] == y_test[~near_boundary])),
    }
    run_meta = {
        "created_at_utc": datetime.now(UTC),
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "gpu": nvidia_summary(),
        "architecture": "direction-first hierarchical classification",
        "macro_classes": MACRO_CLASSES,
        "subtype_classes": {
            key: [CLASSES[index] for index in value] for key, value in FAMILY_CLASS_INDICES.items()
        },
        "bars_path": args.bars.resolve(),
        "labels_path": args.labels.resolve(),
        "split_policy": "first floor(N*0.80) rows train; remaining rows test",
        "internal_validation": {
            "type": "expanding chronological folds",
            "fold_count": args.folds,
            "gap_days": args.gap_days,
        },
        "winner": asdict(winner),
        "input_features": columns,
        "decoder": decoder,
        "ema_alpha": summary["ema_alpha"],
        "confirmation_days": summary["confirmation_days"],
        "transition_weight": summary["transition_weight"],
        "transition_matrix": transition.tolist(),
        "elapsed_seconds": (datetime.now(UTC) - started_at).total_seconds(),
    }
    layer_metrics = _layer_metrics(fitted, matrix[train_count:], y_test)
    feature_importance = fitted.feature_importance()
    artifact = {
        "artifact_version": 2,
        "model_architecture": "hierarchical_direction_then_subtype",
        "classes": CLASSES,
        "macro_classes": MACRO_CLASSES,
        "family_class_indices": FAMILY_CLASS_INDICES,
        "input_features": columns,
        "pipeline": fitted,
        "decoder": decoder,
        "ema_alpha": summary["ema_alpha"],
        "confirmation_days": summary["confirmation_days"],
        "transition_weight": summary["transition_weight"],
        "transition_matrix": transition,
        "run_metadata": json_ready(run_meta),
    }
    dump(artifact, output_dir / args.model_filename)
    experiments.to_csv(output_dir / "experiment_results.csv", index=False)
    smoothing.to_csv(output_dir / "smoothing_grid_results.csv", index=False)
    test_frame.to_csv(output_dir / "test_predictions.csv", index=False)
    per_class.to_csv(output_dir / "per_class_metrics.csv", index=False)
    quarterly.to_csv(output_dir / "quarterly_metrics.csv", index=False)
    layer_metrics.to_csv(output_dir / "layer_metrics.csv", index=False)
    pd.DataFrame(confusion, index=CLASSES, columns=CLASSES).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    pd.DataFrame(feature_importance, columns=["feature", "importance"]).to_csv(
        output_dir / "model_feature_importance.csv", index=False
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {"summary": json_ready(summary), "run_meta": json_ready(run_meta)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    build_html_report(
        {
            "classes": CLASSES,
            "label_name": "V7 分层模型",
            "experiments": experiments,
            "predictions": test_frame,
            "per_class": per_class,
            "quarterly": quarterly,
            "confusion": confusion,
            "summary": summary,
            "run_meta": json_ready(run_meta),
            "feature_importance": feature_importance,
            "report_subtitle": (
                "先判上涨/震荡/下跌，再判各方向内的两个子形态；"
                "严格时序验证与独立时间外测试"
            ),
        },
        output_dir / args.report_filename,
    )
    print(json.dumps(json_ready(summary), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
