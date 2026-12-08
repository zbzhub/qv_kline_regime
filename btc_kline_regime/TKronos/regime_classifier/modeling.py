from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler

from .constants import REGIME_LABELS


@dataclass
class FittedClassifier:
    name: str
    transformer: Any
    classifier: LogisticRegression
    input_dimension: int
    projected_dimension: int
    c_value: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.transformer.transform(x)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        raw = self.classifier.predict_proba(self.transform(x))
        result = np.zeros((len(x), len(REGIME_LABELS)), dtype=np.float64)
        for source_index, class_index in enumerate(self.classifier.classes_):
            result[:, int(class_index)] = raw[:, source_index]
        return result


@dataclass
class SingleStreamTransformer:
    scaler: StandardScaler
    pca: PCA | None

    def transform(self, x: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(x)
        return self.pca.transform(scaled) if self.pca is not None else scaled


@dataclass
class HybridTransformer:
    embedding_dimension: int
    embedding_scaler: StandardScaler
    embedding_pca: PCA
    compact_scaler: StandardScaler

    def transform(self, x: np.ndarray) -> np.ndarray:
        embeddings = x[:, : self.embedding_dimension]
        compact = x[:, self.embedding_dimension :]
        reduced = self.embedding_pca.transform(self.embedding_scaler.transform(embeddings))
        scaled_compact = self.compact_scaler.transform(compact)
        return np.column_stack([reduced, scaled_compact])


def sample_weights(rows: pd.DataFrame, boundary_days: int = 3) -> np.ndarray:
    segment_counts = rows.groupby("segment_id")["segment_id"].transform("size").to_numpy()
    weights = 1.0 / segment_counts.astype(np.float64)
    labels = rows["state"].to_numpy()
    class_totals = {label: float(weights[labels == label].sum()) for label in REGIME_LABELS}
    positive_totals = [value for value in class_totals.values() if value > 0]
    target = float(np.mean(positive_totals))
    for label, total in class_totals.items():
        if total > 0:
            weights[labels == label] *= np.sqrt(target / total)
    boundary_mask = rows["boundary_distance"].to_numpy() < boundary_days
    weights[boundary_mask] *= 0.5
    return weights / weights.mean()


def fit_candidates(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    train_weights: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    use_pca: bool,
    hybrid_split_index: int | None = None,
    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> tuple[FittedClassifier, list[dict[str, float]]]:
    trials: list[dict[str, float]] = []
    best: FittedClassifier | None = None
    best_score = -1.0
    component_candidates: tuple[int | None, ...] = (None,)
    if use_pca or hybrid_split_index is not None:
        component_candidates = (96,)
    for requested_components in component_candidates:
        if hybrid_split_index is not None:
            embedding_train = x_train[:, :hybrid_split_index]
            compact_train = x_train[:, hybrid_split_index:]
            embedding_scaler = StandardScaler().fit(embedding_train)
            components = min(
                int(requested_components),
                embedding_train.shape[0] - 1,
                embedding_train.shape[1],
            )
            embedding_pca = PCA(
                n_components=components, whiten=True, random_state=42
            ).fit(embedding_scaler.transform(embedding_train))
            transformer: Any = HybridTransformer(
                embedding_dimension=hybrid_split_index,
                embedding_scaler=embedding_scaler,
                embedding_pca=embedding_pca,
                compact_scaler=StandardScaler().fit(compact_train),
            )
        else:
            scaler = StandardScaler().fit(x_train)
            pca = None
            if requested_components is not None:
                components = min(
                    int(requested_components), x_train.shape[0] - 1, x_train.shape[1]
                )
                pca = PCA(n_components=components, whiten=True, random_state=42).fit(
                    scaler.transform(x_train)
                )
            transformer = SingleStreamTransformer(scaler=scaler, pca=pca)
        transformed_train = transformer.transform(x_train)
        transformed_validation = transformer.transform(x_validation)
        for c_value in c_values:
            classifier = LogisticRegression(
                C=c_value,
                max_iter=5000,
                solver="lbfgs",
                random_state=42,
            )
            classifier.fit(transformed_train, y_train, sample_weight=train_weights)
            predicted = classifier.predict(transformed_validation)
            score = float(
                f1_score(
                    y_validation,
                    predicted,
                    labels=np.arange(len(REGIME_LABELS)),
                    average="macro",
                    zero_division=0,
                )
            )
            trials.append(
                {
                    "c": c_value,
                    "pca_components": int(requested_components or 0),
                    "validation_macro_f1": score,
                }
            )
            if score > best_score:
                best_score = score
                best = FittedClassifier(
                    name=name,
                    transformer=transformer,
                    classifier=classifier,
                    input_dimension=int(x_train.shape[1]),
                    projected_dimension=int(transformed_train.shape[1]),
                    c_value=c_value,
                )
    assert best is not None
    return best, trials


def tune_causal_decoder(
    probabilities: np.ndarray,
    y_true: np.ndarray,
) -> tuple[dict[str, float | int], list[dict[str, float | int]]]:
    candidates: list[dict[str, float | int]] = []
    best: dict[str, float | int] | None = None
    for alpha in (1.0, 0.7, 0.5, 0.35):
        for confirmation in (1, 2, 3):
            for margin in (0.0, 0.05, 0.10):
                predicted, _ = decode_probabilities(
                    probabilities,
                    alpha=alpha,
                    confirmation=confirmation,
                    margin=margin,
                )
                score = float(
                    f1_score(
                        y_true,
                        predicted,
                        labels=np.arange(len(REGIME_LABELS)),
                        average="macro",
                        zero_division=0,
                    )
                )
                switch_ratio = switch_count(predicted) / max(1, switch_count(y_true))
                objective = score - 0.01 * max(0.0, switch_ratio - 1.25)
                row = {
                    "alpha": alpha,
                    "confirmation": confirmation,
                    "margin": margin,
                    "macro_f1": score,
                    "switch_ratio": switch_ratio,
                    "objective": objective,
                }
                candidates.append(row)
                if best is None or float(row["objective"]) > float(best["objective"]):
                    best = row
    assert best is not None
    return {key: best[key] for key in ("alpha", "confirmation", "margin")}, candidates


def decode_probabilities(
    probabilities: np.ndarray,
    *,
    alpha: float,
    confirmation: int,
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    if len(probabilities) == 0:
        return np.array([], dtype=int), probabilities.copy()
    smoothed = np.empty_like(probabilities, dtype=np.float64)
    smoothed[0] = probabilities[0]
    for index in range(1, len(probabilities)):
        smoothed[index] = alpha * probabilities[index] + (1.0 - alpha) * smoothed[index - 1]
    output = np.empty(len(probabilities), dtype=int)
    current = int(np.argmax(smoothed[0]))
    output[0] = current
    pending = -1
    pending_days = 0
    for index in range(1, len(smoothed)):
        candidate = int(np.argmax(smoothed[index]))
        advantage = smoothed[index, candidate] - smoothed[index, current]
        if candidate == current or advantage < margin:
            pending = -1
            pending_days = 0
        else:
            if candidate == pending:
                pending_days += 1
            else:
                pending = candidate
                pending_days = 1
            if pending_days >= confirmation:
                current = candidate
                pending = -1
                pending_days = 0
        output[index] = current
    return output, smoothed


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    labels = np.arange(len(REGIME_LABELS))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=REGIME_LABELS,
        output_dict=True,
        zero_division=0,
    )
    present_labels = np.unique(y_true)
    present_recalls = [
        float(np.mean(y_pred[y_true == label] == label)) for label in present_labels
    ]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(np.mean(present_recalls)),
        "macro_f1_fixed_six": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "switch_count": switch_count(y_pred),
        "true_switch_count": switch_count(y_true),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_report": {label: report[label] for label in REGIME_LABELS},
    }


def boundary_tolerant_accuracy(y_true: np.ndarray, y_pred: np.ndarray, days: int = 3) -> float:
    correct = 0
    for index, prediction in enumerate(y_pred):
        left = max(0, index - days)
        right = min(len(y_true), index + days + 1)
        correct += int(prediction in y_true[left:right])
    return correct / max(1, len(y_true))


def switch_count(values: np.ndarray) -> int:
    return int(np.count_nonzero(values[1:] != values[:-1])) if len(values) > 1 else 0


def save_classifier(model: FittedClassifier, path: str) -> None:
    joblib.dump(model, path)
