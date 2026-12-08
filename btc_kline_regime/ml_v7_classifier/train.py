from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import FeatureBundle, build_features
from .pipeline import FittedPipeline
from .reporting import build_html_report

CLASSES = [
    "UNILATERAL_UP",
    "CHOPPY_UP",
    "NARROW_RANGE",
    "WIDE_RANGE",
    "CHOPPY_DOWN",
    "UNILATERAL_DOWN",
]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
SEED = 42
MIN_VALIDATION_RUN_RATIO = 0.50
MAX_VALIDATION_RUN_RATIO = 2.00


@dataclass(frozen=True)
class ModelSpec:
    experiment_id: str
    model_family: str
    feature_set: str
    selector_k: int | None
    params: dict[str, Any]

    @property
    def display_name(self) -> str:
        feature_name = f"compact-{self.selector_k}" if self.selector_k else self.feature_set
        detail = ", ".join(f"{key}={value}" for key, value in self.params.items())
        return f"{self.model_family} | {feature_name} | {detail}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a six-class BTC regime classifier")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--gap-days", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="Run a reduced smoke-test grid")
    parser.add_argument("--label-name", default="V7", help="label name shown in reports")
    parser.add_argument(
        "--feature-policy",
        choices=("all", "price-only", "v7-enhanced"),
        default="all",
        help="choose legacy, price-only, or V7 visual-path enhanced feature experiments",
    )
    parser.add_argument("--report-filename", default="V7_BTC_KLINE_REGIME_ML_REPORT.html")
    parser.add_argument("--model-filename", default="v7_regime_classifier.joblib")
    return parser.parse_args()


def load_dataset(
    bars_path: Path,
    labels_path: Path,
    *,
    label_name: str = "regime",
) -> tuple[pd.DataFrame, FeatureBundle]:
    bars = pd.read_csv(bars_path)
    label_header = pd.read_csv(labels_path, nrows=0).columns
    label_time_column = "timestamp" if "timestamp" in label_header else "as_of_time"
    if label_time_column not in label_header:
        raise ValueError(f"{label_name} labels require a timestamp or as_of_time column")
    labels = pd.read_csv(labels_path, usecols=[label_time_column, "stable_state"]).rename(
        columns={label_time_column: "timestamp"}
    )
    labels["timestamp"] = pd.to_datetime(labels["timestamp"], utc=True, errors="raise")
    labels = labels.sort_values("timestamp", kind="stable").drop_duplicates("timestamp")
    unknown = sorted(set(labels["stable_state"]) - set(CLASSES))
    if unknown:
        raise ValueError(f"{label_name} labels contain unknown states: {unknown}")
    if set(labels["stable_state"]) != set(CLASSES):
        missing = sorted(set(CLASSES) - set(labels["stable_state"]))
        raise ValueError(f"{label_name} labels do not cover all six states: {missing}")
    bundle = build_features(bars)
    dataset = labels.merge(bundle.frame, on="timestamp", how="left", validate="one_to_one").copy()
    if dataset.drop(columns=["timestamp", "stable_state"]).isna().all(axis=1).any():
        raise ValueError(f"some {label_name} label dates have no K-line feature row")
    dataset["target"] = dataset["stable_state"].map(CLASS_TO_INDEX).astype(int)
    dataset["close"] = pd.to_numeric(
        bars.assign(timestamp=pd.to_datetime(bars["timestamp"], utc=True))
        .set_index("timestamp")["close"]
        .reindex(dataset["timestamp"])
        .to_numpy(),
        errors="raise",
    )
    return dataset.reset_index(drop=True), bundle


def chronological_folds(
    sample_count: int, fold_count: int, gap_days: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    if fold_count < 2:
        raise ValueError("at least two chronological validation folds are required")
    edges = np.linspace(int(sample_count * 0.50), sample_count, fold_count + 1, dtype=int)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(fold_count):
        train_end = int(edges[index])
        validation_start = train_end + gap_days
        validation_end = int(edges[index + 1])
        if validation_end - validation_start < 20:
            raise ValueError("validation fold is too short after applying the gap")
        folds.append((np.arange(train_end), np.arange(validation_start, validation_end)))
    return folds


def model_specs(*, quick: bool, feature_policy: str = "all") -> list[ModelSpec]:
    specs = [
        ModelSpec("logreg_core_c03", "LogisticRegression", "price_core", None, {"C": 0.3}),
        ModelSpec("logreg_price_c03", "LogisticRegression", "price_multiscale", None, {"C": 0.3}),
        ModelSpec("logreg_all_c03", "LogisticRegression", "all_multiscale", None, {"C": 0.3}),
        ModelSpec("logreg_compact_c03", "LogisticRegression", "all_multiscale", 80, {"C": 0.3}),
        ModelSpec("logreg_all_c12", "LogisticRegression", "all_multiscale", None, {"C": 1.2}),
        ModelSpec("rf_core_leaf3", "RandomForest", "price_core", None, {"min_samples_leaf": 3}),
        ModelSpec("rf_all_leaf3", "RandomForest", "all_multiscale", None, {"min_samples_leaf": 3}),
        ModelSpec(
            "rf_compact_leaf2", "RandomForest", "all_multiscale", 80, {"min_samples_leaf": 2}
        ),
        ModelSpec("extra_core_leaf3", "ExtraTrees", "price_core", None, {"min_samples_leaf": 3}),
        ModelSpec("extra_all_leaf3", "ExtraTrees", "all_multiscale", None, {"min_samples_leaf": 3}),
        ModelSpec(
            "extra_compact_leaf2", "ExtraTrees", "all_multiscale", 80, {"min_samples_leaf": 2}
        ),
        ModelSpec(
            "hist_core_leaf15", "HistGradientBoosting", "price_core", None, {"min_samples_leaf": 15}
        ),
        ModelSpec(
            "hist_all_leaf15",
            "HistGradientBoosting",
            "all_multiscale",
            None,
            {"min_samples_leaf": 15},
        ),
        ModelSpec(
            "hist_compact_leaf10",
            "HistGradientBoosting",
            "all_multiscale",
            80,
            {"min_samples_leaf": 10},
        ),
        ModelSpec("xgb_core_d3", "XGBoost GPU", "price_core", None, {"max_depth": 3}),
        ModelSpec("xgb_all_d3", "XGBoost GPU", "all_multiscale", None, {"max_depth": 3}),
        ModelSpec("xgb_compact_d3", "XGBoost GPU", "all_multiscale", 80, {"max_depth": 3}),
        ModelSpec("xgb_all_d5", "XGBoost GPU", "all_multiscale", None, {"max_depth": 5}),
        ModelSpec("cat_all_d5", "CatBoost GPU", "all_multiscale", None, {"depth": 5}),
        ModelSpec("cat_compact_d5", "CatBoost GPU", "all_multiscale", 80, {"depth": 5}),
        ModelSpec("cat_all_d7", "CatBoost GPU", "all_multiscale", None, {"depth": 7}),
    ]
    if feature_policy == "v7-enhanced":
        specs = [
            ModelSpec(
                "baseline_rf_core_leaf3",
                "RandomForest",
                "price_core",
                None,
                {"min_samples_leaf": 3},
            ),
            ModelSpec(
                "baseline_rf_all_leaf3",
                "RandomForest",
                "all_multiscale",
                None,
                {"min_samples_leaf": 3},
            ),
            ModelSpec(
                "v7_logreg_visual_c03", "LogisticRegression", "v7_visual_core", None, {"C": 0.3}
            ),
            ModelSpec(
                "v7_logreg_visual_c12", "LogisticRegression", "v7_visual_core", None, {"C": 1.2}
            ),
            ModelSpec(
                "v7_logreg_summary_c03",
                "LogisticRegression",
                "v7_visual_summary",
                None,
                {"C": 0.3},
            ),
            ModelSpec(
                "v7_rf_summary_leaf3",
                "RandomForest",
                "v7_visual_summary",
                None,
                {"min_samples_leaf": 3},
            ),
            ModelSpec(
                "v7_rf_visual_leaf3",
                "RandomForest",
                "v7_visual_core",
                None,
                {"min_samples_leaf": 3},
            ),
            ModelSpec(
                "v7_rf_visual_leaf5",
                "RandomForest",
                "v7_visual_core",
                None,
                {"min_samples_leaf": 5},
            ),
            ModelSpec(
                "v7_rf_multiscale_leaf5",
                "RandomForest",
                "v7_visual_multiscale",
                None,
                {"min_samples_leaf": 5},
            ),
            ModelSpec(
                "v7_rf_activity_leaf5",
                "RandomForest",
                "v7_visual_activity",
                None,
                {"min_samples_leaf": 5},
            ),
            ModelSpec(
                "v7_rf_compact100_leaf3",
                "RandomForest",
                "v7_visual_activity",
                100,
                {"min_samples_leaf": 3},
            ),
            ModelSpec(
                "v7_extra_visual_leaf3",
                "ExtraTrees",
                "v7_visual_core",
                None,
                {"min_samples_leaf": 3},
            ),
            ModelSpec(
                "v7_extra_summary_leaf3",
                "ExtraTrees",
                "v7_visual_summary",
                None,
                {"min_samples_leaf": 3},
            ),
            ModelSpec(
                "v7_extra_multiscale_leaf5",
                "ExtraTrees",
                "v7_visual_multiscale",
                None,
                {"min_samples_leaf": 5},
            ),
            ModelSpec(
                "v7_extra_compact100_leaf3",
                "ExtraTrees",
                "v7_visual_activity",
                100,
                {"min_samples_leaf": 3},
            ),
            ModelSpec(
                "v7_hist_visual_leaf15",
                "HistGradientBoosting",
                "v7_visual_core",
                None,
                {"min_samples_leaf": 15},
            ),
            ModelSpec(
                "v7_hist_summary_leaf15",
                "HistGradientBoosting",
                "v7_visual_summary",
                None,
                {"min_samples_leaf": 15},
            ),
            ModelSpec(
                "v7_hist_multiscale_leaf20",
                "HistGradientBoosting",
                "v7_visual_multiscale",
                None,
                {"min_samples_leaf": 20},
            ),
            ModelSpec("v7_xgb_visual_d3", "XGBoost GPU", "v7_visual_core", None, {"max_depth": 3}),
            ModelSpec(
                "v7_xgb_summary_d3",
                "XGBoost GPU",
                "v7_visual_summary",
                None,
                {"max_depth": 3},
            ),
            ModelSpec(
                "v7_xgb_multiscale_d3",
                "XGBoost GPU",
                "v7_visual_multiscale",
                None,
                {"max_depth": 3},
            ),
            ModelSpec(
                "v7_xgb_activity_d3", "XGBoost GPU", "v7_visual_activity", None, {"max_depth": 3}
            ),
            ModelSpec("v7_cat_visual_d5", "CatBoost GPU", "v7_visual_core", None, {"depth": 5}),
            ModelSpec("v7_cat_summary_d5", "CatBoost GPU", "v7_visual_summary", None, {"depth": 5}),
            ModelSpec(
                "v7_cat_multiscale_d5", "CatBoost GPU", "v7_visual_multiscale", None, {"depth": 5}
            ),
            ModelSpec(
                "v7_cat_multiscale_d7", "CatBoost GPU", "v7_visual_multiscale", None, {"depth": 7}
            ),
            ModelSpec(
                "v7_cat_activity_d5", "CatBoost GPU", "v7_visual_activity", None, {"depth": 5}
            ),
        ]
    elif feature_policy == "price-only":
        converted: list[ModelSpec] = []
        seen: set[tuple[str, str, int | None, str]] = set()
        for spec in specs:
            feature_set = (
                "price_multiscale" if spec.feature_set == "all_multiscale" else spec.feature_set
            )
            key = (
                spec.model_family,
                feature_set,
                spec.selector_k,
                json.dumps(spec.params, sort_keys=True),
            )
            if key in seen:
                continue
            seen.add(key)
            converted.append(
                ModelSpec(
                    experiment_id=f"{spec.experiment_id}_price_only",
                    model_family=spec.model_family,
                    feature_set=feature_set,
                    selector_k=spec.selector_k,
                    params=spec.params,
                )
            )
        specs = converted
    elif feature_policy != "all":
        raise ValueError(f"unsupported feature policy: {feature_policy}")
    if not quick:
        return specs
    keep = {
        "logreg_core_c03",
        "extra_all_leaf3",
        "hist_compact_leaf10",
        "xgb_all_d3",
        "cat_compact_d5",
    }
    if feature_policy == "price-only":
        keep = {f"{item}_price_only" for item in keep}
    elif feature_policy == "v7-enhanced":
        keep = {
            "baseline_rf_core_leaf3",
            "v7_logreg_summary_c03",
            "v7_extra_summary_leaf3",
            "v7_hist_summary_leaf15",
            "v7_xgb_summary_d3",
            "v7_cat_summary_d5",
        }
    return [spec for spec in specs if spec.experiment_id in keep]


def create_model(spec: ModelSpec, *, device: str) -> tuple[Any, bool]:
    if spec.model_family == "LogisticRegression":
        from sklearn.linear_model import LogisticRegression

        return (
            LogisticRegression(
                C=spec.params["C"],
                class_weight="balanced",
                max_iter=3000,
                random_state=SEED,
            ),
            True,
        )
    if spec.model_family == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier

        return (
            RandomForestClassifier(
                n_estimators=600,
                min_samples_leaf=spec.params["min_samples_leaf"],
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            ),
            False,
        )
    if spec.model_family == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesClassifier

        return (
            ExtraTreesClassifier(
                n_estimators=700,
                min_samples_leaf=spec.params["min_samples_leaf"],
                max_features=0.65,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
            False,
        )
    if spec.model_family == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return (
            HistGradientBoostingClassifier(
                learning_rate=0.055,
                max_iter=350,
                max_leaf_nodes=31,
                min_samples_leaf=spec.params["min_samples_leaf"],
                l2_regularization=1.5,
                random_state=SEED,
            ),
            False,
        )
    if spec.model_family == "XGBoost GPU":
        from xgboost import XGBClassifier

        return (
            XGBClassifier(
                n_estimators=700,
                max_depth=spec.params["max_depth"],
                learning_rate=0.04,
                min_child_weight=4,
                subsample=0.85,
                colsample_bytree=0.78,
                reg_alpha=0.08,
                reg_lambda=2.0,
                objective="multi:softprob",
                num_class=len(CLASSES),
                eval_metric="mlogloss",
                tree_method="hist",
                device="cuda" if device == "cuda" else "cpu",
                random_state=SEED,
                n_jobs=12,
            ),
            False,
        )
    if spec.model_family == "CatBoost GPU":
        from catboost import CatBoostClassifier

        return (
            CatBoostClassifier(
                iterations=700,
                depth=spec.params["depth"],
                learning_rate=0.045,
                loss_function="MultiClass",
                l2_leaf_reg=5.0,
                random_strength=0.4,
                border_count=128,
                task_type="GPU" if device == "cuda" else "CPU",
                devices="0" if device == "cuda" else None,
                random_seed=SEED,
                verbose=False,
                allow_writing_files=False,
            ),
            False,
        )
    raise ValueError(f"unsupported model family: {spec.model_family}")


def sample_weights(y: np.ndarray) -> np.ndarray:
    from sklearn.utils.class_weight import compute_sample_weight

    return np.asarray(compute_sample_weight(class_weight="balanced", y=y), dtype=float)


def smooth_probabilities(
    probabilities: np.ndarray,
    *,
    alpha: float,
    confirmation_days: int,
    transition: np.ndarray | None = None,
    transition_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < alpha <= 1:
        raise ValueError("EMA alpha must be in (0, 1]")
    if confirmation_days < 1:
        raise ValueError("confirmation days must be positive")
    filtered = np.zeros_like(probabilities, dtype=float)
    predictions = np.zeros(len(probabilities), dtype=int)
    ema = probabilities[0].astype(float).copy()
    posterior = ema / np.maximum(ema.sum(), 1e-12)
    stable = int(np.argmax(posterior))
    pending = -1
    pending_days = 0
    for index, probability in enumerate(probabilities):
        ema = probability.astype(float) if index == 0 else alpha * probability + (1 - alpha) * ema
        if index == 0 or transition is None or transition_weight <= 0:
            posterior = ema / np.maximum(ema.sum(), 1e-12)
        else:
            prior = posterior @ transition
            log_score = np.log(np.clip(ema, 1e-12, 1.0)) + transition_weight * np.log(
                np.clip(prior, 1e-12, 1.0)
            )
            log_score -= log_score.max()
            posterior = np.exp(log_score)
            posterior /= np.maximum(posterior.sum(), 1e-12)
        filtered[index] = posterior
        candidate = int(np.argmax(posterior))
        if candidate == stable:
            pending = -1
            pending_days = 0
        else:
            if candidate == pending:
                pending_days += 1
            else:
                pending = candidate
                pending_days = 1
            if pending_days >= confirmation_days:
                stable = candidate
                pending = -1
                pending_days = 0
        predictions[index] = stable
    return predictions, filtered


def estimate_transition_matrix(y: np.ndarray, class_count: int) -> np.ndarray:
    counts = np.full((class_count, class_count), 0.25, dtype=float)
    for previous, current in zip(y[:-1], y[1:], strict=True):
        counts[int(previous), int(current)] += 1.0
    return counts / counts.sum(axis=1, keepdims=True)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, recall_score

    observed = np.unique(y_true)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            recall_score(y_true, y_pred, labels=observed, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, labels=np.arange(len(CLASSES)), average="macro", zero_division=0
            )
        ),
        "macro_f1_observed": float(
            f1_score(y_true, y_pred, labels=observed, average="macro", zero_division=0)
        ),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def count_runs(values: np.ndarray) -> int:
    return int(0 if len(values) == 0 else 1 + np.count_nonzero(values[1:] != values[:-1]))


def select_smoothing_candidate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("smoothing candidate list is empty")
    stable = [
        row
        for row in rows
        if MIN_VALIDATION_RUN_RATIO <= row["validation_run_ratio_mean"] <= MAX_VALIDATION_RUN_RATIO
    ]
    pool = stable or rows
    return max(
        pool,
        key=lambda row: (
            row["validation_macro_f1_mean"],
            -row["validation_macro_f1_std"],
            -abs(math.log(max(row["validation_run_ratio_mean"], 1e-12))),
        ),
    )


def boundary_distance(y_true: np.ndarray) -> np.ndarray:
    transitions = np.flatnonzero(y_true[1:] != y_true[:-1]) + 1
    if len(transitions) == 0:
        return np.full(len(y_true), len(y_true), dtype=int)
    indexes = np.arange(len(y_true))
    return np.min(np.abs(indexes[:, None] - transitions[None, :]), axis=1)


def run_validation(
    dataset: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    train_count: int,
    specs: list[ModelSpec],
    *,
    fold_count: int,
    gap_days: int,
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame, set[str], list[dict[str, Any]]]:
    folds = chronological_folds(train_count, fold_count, gap_days)
    experiment_rows: list[dict[str, Any]] = []
    smoothing_rows: list[dict[str, Any]] = []
    successful_gpu_families: set[str] = set()
    failures: list[dict[str, Any]] = []
    for number, spec in enumerate(specs, start=1):
        columns = feature_sets[spec.feature_set]
        matrix = dataset[columns].to_numpy(dtype=float)
        target = dataset["target"].to_numpy(dtype=int)
        fold_outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        fit_seconds = 0.0
        print(f"[{number:02d}/{len(specs):02d}] {spec.display_name}", flush=True)
        try:
            for fold_number, (fit_index, validation_index) in enumerate(folds, start=1):
                model, scale = create_model(spec, device=device)
                started = time.perf_counter()
                fitted = FittedPipeline.fit(
                    matrix[fit_index],
                    target[fit_index],
                    columns,
                    model,
                    selector_k=spec.selector_k,
                    scale=scale,
                    sample_weight=sample_weights(target[fit_index]),
                    class_count=len(CLASSES),
                )
                fit_seconds += time.perf_counter() - started
                probabilities = fitted.predict_proba(matrix[validation_index])
                fold_outputs.append(
                    (
                        target[validation_index],
                        probabilities,
                        estimate_transition_matrix(target[fit_index], len(CLASSES)),
                    )
                )
                print(
                    f"  fold {fold_number}: train={len(fit_index)} "
                    f"validation={len(validation_index)}",
                    flush=True,
                )
            if spec.model_family in {"XGBoost GPU", "CatBoost GPU"} and device == "cuda":
                successful_gpu_families.add(spec.model_family)
        except Exception as exc:
            failure = {
                "experiment_id": spec.experiment_id,
                "model_family": spec.model_family,
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(failure)
            print(f"  SKIPPED: {failure['error']}", flush=True)
            continue

        candidate_smoothing: list[dict[str, Any]] = []
        decoder_grid = [
            ("ema", alpha, confirmation_days, 0.0)
            for alpha in (1.0, 0.70, 0.45)
            for confirmation_days in (1, 2, 3, 5, 7, 10, 14)
        ]
        decoder_grid.extend(
            ("markov", alpha, confirmation_days, transition_weight)
            for alpha in (1.0, 0.70)
            for confirmation_days in (1, 2, 3, 5, 7, 10)
            for transition_weight in (0.15, 0.30, 0.60, 1.0, 1.5)
        )
        for decoder, alpha, confirmation_days, transition_weight in decoder_grid:
            fold_metrics = []
            fold_run_ratios = []
            for y_true, probabilities, transition in fold_outputs:
                y_pred, _ = smooth_probabilities(
                    probabilities,
                    alpha=alpha,
                    confirmation_days=confirmation_days,
                    transition=transition if decoder == "markov" else None,
                    transition_weight=transition_weight,
                )
                fold_metrics.append(classification_metrics(y_true, y_pred))
                fold_run_ratios.append(count_runs(y_pred) / max(count_runs(y_true), 1))
            macro_values = np.array([item["macro_f1"] for item in fold_metrics])
            row = {
                "experiment_id": spec.experiment_id,
                "decoder": decoder,
                "ema_alpha": alpha,
                "confirmation_days": confirmation_days,
                "transition_weight": transition_weight,
                "validation_macro_f1_mean": float(macro_values.mean()),
                "validation_macro_f1_std": float(macro_values.std(ddof=0)),
                "validation_accuracy_mean": float(
                    np.mean([item["accuracy"] for item in fold_metrics])
                ),
                "validation_balanced_accuracy_mean": float(
                    np.mean([item["balanced_accuracy"] for item in fold_metrics])
                ),
                "validation_weighted_f1_mean": float(
                    np.mean([item["weighted_f1"] for item in fold_metrics])
                ),
                "validation_run_ratio_mean": float(np.mean(fold_run_ratios)),
            }
            row["validation_stability_eligible"] = bool(
                MIN_VALIDATION_RUN_RATIO
                <= row["validation_run_ratio_mean"]
                <= MAX_VALIDATION_RUN_RATIO
            )
            smoothing_rows.append(row)
            candidate_smoothing.append(row)
        best_smoothing = select_smoothing_candidate(candidate_smoothing)
        experiment_rows.append(
            {
                **best_smoothing,
                "display_name": spec.display_name,
                "model_family": spec.model_family,
                "feature_set": spec.feature_set,
                "selector_k": spec.selector_k or 0,
                "input_feature_count": len(columns),
                "fit_seconds": fit_seconds,
                "params_json": json.dumps(spec.params, ensure_ascii=False, sort_keys=True),
            }
        )
        print(
            f"  best validation Macro F1={best_smoothing['validation_macro_f1_mean']:.4f} "
            f"decoder={best_smoothing['decoder']} "
            f"alpha={best_smoothing['ema_alpha']:.2f} "
            f"confirm={best_smoothing['confirmation_days']}",
            flush=True,
        )
    experiments = pd.DataFrame(experiment_rows)
    if experiments.empty:
        raise RuntimeError(f"all experiments failed: {failures}")
    return experiments, pd.DataFrame(smoothing_rows), successful_gpu_families, failures


def nvidia_summary() -> str:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=15,
        ).strip()
    except Exception as exc:
        return f"unavailable: {type(exc).__name__}: {exc}"


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in ("numpy", "pandas", "sklearn", "xgboost", "catboost", "plotly", "joblib"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:
            versions[name] = f"missing: {type(exc).__name__}"
    return versions


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def main() -> int:
    args = parse_args()
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    np.random.seed(SEED)
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC)
    print("Building strictly trailing OHLCV features...", flush=True)
    dataset, bundle = load_dataset(
        args.bars.resolve(),
        args.labels.resolve(),
        label_name=args.label_name,
    )
    sample_count = len(dataset)
    train_count = int(sample_count * 0.80)
    if train_count <= 0 or train_count >= sample_count:
        raise ValueError("80/20 split produced an empty partition")
    print(
        f"Dataset: {sample_count} rows, train={train_count}, test={sample_count - train_count}, "
        f"features={len(bundle.feature_sets['all_multiscale'])}",
        flush=True,
    )
    specs = model_specs(quick=args.quick, feature_policy=args.feature_policy)
    experiments, smoothing_results, gpu_families, failures = run_validation(
        dataset,
        bundle.feature_sets,
        train_count,
        specs,
        fold_count=args.folds,
        gap_days=args.gap_days,
        device=args.device,
    )
    if args.device == "cuda" and not gpu_families:
        raise RuntimeError("no GPU model completed successfully; refusing to claim GPU training")

    ranked = experiments.sort_values(
        ["validation_macro_f1_mean", "validation_macro_f1_std"],
        ascending=[False, True],
    )
    winner_row = ranked.iloc[0]
    winner_spec = next(item for item in specs if item.experiment_id == winner_row["experiment_id"])
    winner_columns = bundle.feature_sets[winner_spec.feature_set]
    matrix = dataset[winner_columns].to_numpy(dtype=float)
    target = dataset["target"].to_numpy(dtype=int)
    print(f"Retraining winner on first 80%: {winner_spec.display_name}", flush=True)
    winner_model, scale = create_model(winner_spec, device=args.device)
    final_started = time.perf_counter()
    pipeline = FittedPipeline.fit(
        matrix[:train_count],
        target[:train_count],
        winner_columns,
        winner_model,
        selector_k=winner_spec.selector_k,
        scale=scale,
        sample_weight=sample_weights(target[:train_count]),
        class_count=len(CLASSES),
    )
    final_fit_seconds = time.perf_counter() - final_started
    inference_started = time.perf_counter()
    raw_probabilities = pipeline.predict_proba(matrix[train_count:])
    raw_inference_seconds = time.perf_counter() - inference_started
    ema_alpha = float(winner_row["ema_alpha"])
    confirmation_days = int(winner_row["confirmation_days"])
    decoder = str(winner_row["decoder"])
    transition_weight = float(winner_row["transition_weight"])
    final_transition = estimate_transition_matrix(target[:train_count], len(CLASSES))
    predictions, smoothed_probabilities = smooth_probabilities(
        raw_probabilities,
        alpha=ema_alpha,
        confirmation_days=confirmation_days,
        transition=final_transition if decoder == "markov" else None,
        transition_weight=transition_weight,
    )
    y_test = target[train_count:]
    metrics = classification_metrics(y_test, predictions)

    from joblib import dump
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    confusion = confusion_matrix(y_test, predictions, labels=np.arange(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=np.arange(len(CLASSES)),
        zero_division=0,
    )
    per_class = pd.DataFrame(
        {
            "class": CLASSES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    distances = boundary_distance(y_test)
    stable_probabilities = smoothed_probabilities[np.arange(len(predictions)), predictions]
    test_frame = dataset.iloc[train_count:][["timestamp", "close", "stable_state"]].copy()
    test_frame["true_index"] = y_test
    test_frame["pred_index"] = predictions
    test_frame["raw_pred_index"] = np.argmax(raw_probabilities, axis=1)
    test_frame["true_state"] = [CLASSES[index] for index in y_test]
    test_frame["pred_state"] = [CLASSES[index] for index in predictions]
    test_frame["confidence"] = stable_probabilities
    test_frame["correct"] = y_test == predictions
    test_frame["boundary_distance"] = distances

    quarterly_rows = []
    quarters = test_frame["timestamp"].dt.tz_convert(None).dt.to_period("Q").astype(str)
    for quarter, indexes in test_frame.groupby(quarters).groups.items():
        positions = test_frame.index.get_indexer(indexes)
        quarter_metrics = classification_metrics(y_test[positions], predictions[positions])
        quarterly_rows.append({"quarter": quarter, "samples": len(positions), **quarter_metrics})
    quarterly = pd.DataFrame(quarterly_rows)

    train_distribution = dataset.iloc[:train_count]["stable_state"].value_counts().to_dict()
    test_distribution = dataset.iloc[train_count:]["stable_state"].value_counts().to_dict()
    absent_classes = [name for name in CLASSES if test_distribution.get(name, 0) == 0]
    majority_class = int(np.bincount(target[:train_count], minlength=len(CLASSES)).argmax())
    baseline_prediction = np.full(len(y_test), majority_class, dtype=int)
    baseline_metrics = classification_metrics(y_test, baseline_prediction)
    near_boundary = distances <= 3
    boundary_accuracy = float(np.mean(predictions[near_boundary] == y_test[near_boundary]))
    interior_accuracy = float(np.mean(predictions[~near_boundary] == y_test[~near_boundary]))

    gpu_config = None
    if winner_spec.model_family == "XGBoost GPU":
        gpu_config = pipeline.model.get_booster().save_config()
    elif winner_spec.model_family == "CatBoost GPU":
        gpu_config = json.dumps(pipeline.model.get_all_params(), ensure_ascii=False, sort_keys=True)

    run_meta = {
        "created_at_utc": datetime.now(UTC),
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "gpu": nvidia_summary(),
        "gpu_models_completed": sorted(gpu_families),
        "winning_gpu_config": gpu_config,
        "bars_path": args.bars.resolve(),
        "labels_path": args.labels.resolve(),
        "split_policy": "first floor(N*0.80) rows train; remaining rows test",
        "internal_validation": {
            "type": "four expanding chronological folds",
            "fold_count": args.folds,
            "gap_days": args.gap_days,
        },
        "decoder_selection_policy": (
            "maximize validation Macro F1 among candidates with mean predicted/true run ratio "
            f"between {MIN_VALIDATION_RUN_RATIO:.2f} and {MAX_VALIDATION_RUN_RATIO:.2f}; "
            "fallback to all candidates only if the eligible set is empty"
        ),
        "feature_policy": (
            "strictly trailing price-derived features; no activity fields or hindsight fields"
            if args.feature_policy == "price-only"
            else (
                "strictly trailing OHLCV/trade-count plus visual-path features; no hindsight fields"
                if args.feature_policy == "v7-enhanced"
                else "strictly trailing raw OHLCV/trade-count derived features; no hindsight fields"
            )
        ),
        "feature_policy_name": args.feature_policy,
        "label_name": args.label_name,
        "feature_sets": {key: len(value) for key, value in bundle.feature_sets.items()},
        "winner": asdict(winner_spec),
        "winner_selected_features": pipeline.feature_names,
        "decoder": decoder,
        "ema_alpha": ema_alpha,
        "confirmation_days": confirmation_days,
        "transition_weight": transition_weight,
        "transition_matrix": final_transition.tolist(),
        "final_fit_seconds": final_fit_seconds,
        "test_inference_seconds": raw_inference_seconds,
        "failed_experiments": failures,
        "elapsed_seconds": (datetime.now(UTC) - started_at).total_seconds(),
    }
    summary = {
        "label_name": args.label_name,
        "feature_policy": args.feature_policy,
        "sample_rows": sample_count,
        "bars_start": pd.to_datetime(bundle.frame.iloc[0]["timestamp"], utc=True)
        .date()
        .isoformat(),
        "best_display_name": winner_spec.display_name,
        "selected_feature_count": len(pipeline.feature_names),
        "decoder": decoder,
        "ema_alpha": ema_alpha,
        "confirmation_days": confirmation_days,
        "transition_weight": transition_weight,
        "validation_macro_f1": float(winner_row["validation_macro_f1_mean"]),
        "validation_run_ratio": float(winner_row["validation_run_ratio_mean"]),
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_macro_f1_observed": metrics["macro_f1_observed"],
        "test_balanced_accuracy": metrics["balanced_accuracy"],
        "test_weighted_f1": metrics["weighted_f1"],
        "baseline_accuracy": baseline_metrics["accuracy"],
        "train_start": dataset.iloc[0]["timestamp"].date().isoformat(),
        "train_end": dataset.iloc[train_count - 1]["timestamp"].date().isoformat(),
        "test_start": dataset.iloc[train_count]["timestamp"].date().isoformat(),
        "test_end": dataset.iloc[-1]["timestamp"].date().isoformat(),
        "train_rows": train_count,
        "test_rows": sample_count - train_count,
        "train_distribution": train_distribution,
        "test_distribution": test_distribution,
        "test_absent_classes": absent_classes,
        "true_runs": count_runs(y_test),
        "predicted_runs": count_runs(predictions),
        "boundary_accuracy": boundary_accuracy,
        "interior_accuracy": interior_accuracy,
    }

    experiments.to_csv(output_dir / "experiment_results.csv", index=False)
    smoothing_results.to_csv(output_dir / "smoothing_grid_results.csv", index=False)
    test_frame.to_csv(output_dir / "test_predictions.csv", index=False)
    per_class.to_csv(output_dir / "per_class_metrics.csv", index=False)
    quarterly.to_csv(output_dir / "quarterly_metrics.csv", index=False)
    pd.DataFrame(confusion, index=CLASSES, columns=CLASSES).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    pd.DataFrame(pipeline.feature_importance(), columns=["feature", "importance"]).to_csv(
        output_dir / "model_feature_importance.csv",
        index=False,
    )
    dump(
        {
            "pipeline": pipeline,
            "classes": CLASSES,
            "feature_set": winner_spec.feature_set,
            "input_features": winner_columns,
            "decoder": decoder,
            "ema_alpha": ema_alpha,
            "confirmation_days": confirmation_days,
            "transition_weight": transition_weight,
            "transition_matrix": final_transition,
            "training_end": dataset.iloc[train_count - 1]["timestamp"].isoformat(),
            "metadata": json_ready(run_meta),
        },
        output_dir / args.model_filename,
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            json_ready({"summary": summary, "run_meta": run_meta}), ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    report_path = build_html_report(
        {
            "classes": CLASSES,
            "label_name": args.label_name,
            "experiments": experiments,
            "predictions": test_frame,
            "per_class": per_class,
            "quarterly": quarterly,
            "confusion": confusion,
            "summary": summary,
            "run_meta": json_ready(run_meta),
            "feature_importance": pipeline.feature_importance(),
        },
        output_dir / args.report_filename,
    )
    print(json.dumps(json_ready(summary), ensure_ascii=False, indent=2), flush=True)
    print(f"Report: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
