from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import product
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    f_classif,
    mutual_info_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
except ImportError:  # optional until an XGBoost configuration is selected
    XGBClassifier = None

from .constants import DIRECTIONS, DIRECTION_BY_REGIME, REGIMES, REGIMES_BY_DIRECTION


@dataclass(frozen=True)
class ModelConfig:
    name: str
    feature_set: str
    architecture: str
    estimator: str
    min_samples_leaf: int = 3
    max_features: str | float = "sqrt"
    n_estimators: int = 350
    selection_method: str = "none"
    selection_k: int | None = None
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    l2_regularization: float = 1.0
    max_depth: int = 4
    subsample: float = 0.8
    reg_alpha: float = 0.1
    weight_mode: str = "segment"
    boundary_days: int = 2
    boundary_weight: float = 0.65


class ProbabilityEstimator:
    def __init__(
        self,
        estimator: str,
        min_samples_leaf: int,
        max_features: str | float,
        n_estimators: int,
        random_state: int,
        selection_method: str = "none",
        selection_k: int | None = None,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        l2_regularization: float = 1.0,
        max_depth: int = 4,
        subsample: float = 0.8,
        reg_alpha: float = 0.1,
    ) -> None:
        self.estimator_kind = estimator
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.selection_method = selection_method
        self.selection_k = selection_k
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.l2_regularization = l2_regularization
        self.max_depth = max_depth
        self.subsample = subsample
        self.reg_alpha = reg_alpha
        self.constant_class: str | None = None
        self.pipeline: Pipeline | None = None
        self.classes_: np.ndarray = np.array([], dtype=object)
        self.encoded_classes_: np.ndarray | None = None

    def fit(self, x: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray) -> "ProbabilityEstimator":
        unique = pd.Index(y).unique().tolist()
        if len(unique) == 1:
            self.constant_class = str(unique[0])
            self.classes_ = np.array(unique, dtype=object)
            return self
        common = {
            "n_estimators": self.n_estimators,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "n_jobs": -1,
            "random_state": self.random_state,
        }
        if self.estimator_kind == "random_forest":
            classifier = RandomForestClassifier(
                **common,
                max_depth=None,
                bootstrap=True,
            )
        elif self.estimator_kind == "extra_trees":
            classifier = ExtraTreesClassifier(
                **common,
                max_depth=None,
                bootstrap=False,
            )
        elif self.estimator_kind == "hist_gradient_boosting":
            classifier = HistGradientBoostingClassifier(
                learning_rate=self.learning_rate,
                max_iter=self.n_estimators,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                max_features=self.max_features,
                early_stopping=False,
                random_state=self.random_state,
            )
        elif self.estimator_kind == "xgboost":
            if XGBClassifier is None:
                raise RuntimeError("Install xgboost to use an XGBoost configuration")
            classifier = XGBClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_child_weight=self.min_samples_leaf,
                subsample=self.subsample,
                colsample_bytree=float(self.max_features),
                reg_alpha=self.reg_alpha,
                reg_lambda=self.l2_regularization,
                objective="multi:softprob" if len(unique) > 2 else "binary:logistic",
                eval_metric="mlogloss" if len(unique) > 2 else "logloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=self.random_state,
                verbosity=0,
            )
        else:
            raise ValueError(f"Unknown estimator {self.estimator_kind}")
        steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
        if self.selection_method != "none":
            if not self.selection_k:
                raise ValueError("selection_k is required when feature selection is enabled")
            k = min(int(self.selection_k), x.shape[1])
            if self.selection_method == "f_classif":
                score_func = f_classif
            elif self.selection_method == "mutual_info":
                score_func = partial(mutual_info_classif, random_state=self.random_state)
            elif self.selection_method == "tree":
                score_func = None
            else:
                raise ValueError(f"Unknown selection method {self.selection_method}")
            steps.append(("variance", VarianceThreshold()))
            if self.selection_method == "tree":
                selector_estimator = ExtraTreesClassifier(
                    n_estimators=160,
                    min_samples_leaf=max(5, self.min_samples_leaf),
                    max_features=0.5,
                    n_jobs=-1,
                    random_state=self.random_state + 10_000,
                )
                steps.append(
                    (
                        "selector",
                        SelectFromModel(
                            selector_estimator,
                            threshold=-np.inf,
                            max_features=k,
                        ),
                    )
                )
            else:
                steps.append(("selector", SelectKBest(score_func=score_func, k=k)))
        steps.append(("classifier", classifier))
        self.pipeline = Pipeline(steps)
        fit_params = {"classifier__sample_weight": sample_weight}
        if self.selection_method == "tree":
            fit_params["selector__sample_weight"] = sample_weight
        fit_target = y
        if self.estimator_kind == "xgboost":
            self.encoded_classes_ = np.asarray(sorted(unique), dtype=object)
            lookup = {label: index for index, label in enumerate(self.encoded_classes_)}
            fit_target = y.map(lookup).astype(int)
        self.pipeline.fit(x, fit_target, **fit_params)
        if self.encoded_classes_ is not None:
            self.classes_ = self.encoded_classes_
        else:
            self.classes_ = self.pipeline.named_steps["classifier"].classes_
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.constant_class is not None:
            return np.ones((len(x), 1), dtype=float)
        if self.pipeline is None:
            raise RuntimeError("Estimator is not fitted")
        return self.pipeline.predict_proba(x)


def segment_balanced_weights(
    metadata: pd.DataFrame,
    target: pd.Series,
    boundary_days: int = 2,
    boundary_weight: float = 0.65,
    mode: str = "segment",
) -> np.ndarray:
    temp = pd.DataFrame(
        {
            "segment_id": metadata["segment_id"].to_numpy(),
            "target": target.to_numpy(),
        },
        index=metadata.index,
    )
    if mode in {"segment", "sqrt_segment"}:
        segment_rows = temp.groupby("segment_id")["target"].first()
        class_segment_counts = segment_rows.value_counts()
        class_weight = len(segment_rows) / (len(class_segment_counts) * class_segment_counts)
        segment_sizes = temp.groupby("segment_id")["target"].transform("size").astype(float)
        duration_power = 1.0 if mode == "segment" else 0.5
        weights = temp["target"].map(class_weight).astype(float) / segment_sizes.pow(duration_power)
    elif mode == "class_day":
        class_day_counts = temp["target"].value_counts()
        class_weight = len(temp) / (len(class_day_counts) * class_day_counts)
        weights = temp["target"].map(class_weight).astype(float)
    elif mode == "uniform":
        weights = pd.Series(1.0, index=temp.index)
    else:
        raise ValueError(f"Unknown weight mode {mode}")

    if boundary_days > 0:
        from_start = temp.groupby("segment_id").cumcount()
        from_end = temp.iloc[::-1].groupby("segment_id").cumcount().iloc[::-1]
        boundary = (from_start < boundary_days) | (from_end < boundary_days)
        weights.loc[boundary] *= boundary_weight
    weights *= len(weights) / weights.sum()
    return weights.to_numpy(dtype=float)


class DirectRegimeModel:
    def __init__(self, config: ModelConfig, feature_columns: list[str], random_state: int = 42) -> None:
        self.config = config
        self.feature_columns = feature_columns
        self.random_state = random_state
        self.estimator = ProbabilityEstimator(
            config.estimator,
            config.min_samples_leaf,
            config.max_features,
            config.n_estimators,
            random_state,
            config.selection_method,
            config.selection_k,
            config.learning_rate,
            config.max_leaf_nodes,
            config.l2_regularization,
            config.max_depth,
            config.subsample,
            config.reg_alpha,
        )

    def fit(self, frame: pd.DataFrame) -> "DirectRegimeModel":
        weights = segment_balanced_weights(
            frame,
            frame["regime_code"],
            self.config.boundary_days,
            self.config.boundary_weight,
            self.config.weight_mode,
        )
        self.estimator.fit(frame[self.feature_columns], frame["regime_code"], weights)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        partial = self.estimator.predict_proba(frame[self.feature_columns])
        aligned = np.zeros((len(frame), len(REGIMES)), dtype=float)
        for column, label in enumerate(self.estimator.classes_):
            aligned[:, REGIMES.index(str(label))] = partial[:, column]
        return aligned


class HierarchicalRegimeModel:
    def __init__(self, config: ModelConfig, feature_columns: list[str], random_state: int = 42) -> None:
        self.config = config
        self.feature_columns = feature_columns
        self.random_state = random_state
        self.direction_model = ProbabilityEstimator(
            config.estimator,
            config.min_samples_leaf,
            config.max_features,
            config.n_estimators,
            random_state,
            config.selection_method,
            config.selection_k,
            config.learning_rate,
            config.max_leaf_nodes,
            config.l2_regularization,
            config.max_depth,
            config.subsample,
            config.reg_alpha,
        )
        self.submodels: dict[str, ProbabilityEstimator] = {}

    def _new_estimator(self, seed_offset: int) -> ProbabilityEstimator:
        return ProbabilityEstimator(
            self.config.estimator,
            self.config.min_samples_leaf,
            self.config.max_features,
            self.config.n_estimators,
            self.random_state + seed_offset,
            self.config.selection_method,
            self.config.selection_k,
            self.config.learning_rate,
            self.config.max_leaf_nodes,
            self.config.l2_regularization,
            self.config.max_depth,
            self.config.subsample,
            self.config.reg_alpha,
        )

    def fit(self, frame: pd.DataFrame) -> "HierarchicalRegimeModel":
        direction = frame["regime_code"].map(DIRECTION_BY_REGIME)
        direction_weights = segment_balanced_weights(
            frame,
            direction,
            self.config.boundary_days,
            self.config.boundary_weight,
            self.config.weight_mode,
        )
        self.direction_model.fit(frame[self.feature_columns], direction, direction_weights)
        for offset, direction_name in enumerate(DIRECTIONS, start=1):
            subset = frame.loc[direction.eq(direction_name)]
            estimator = self._new_estimator(offset)
            weights = segment_balanced_weights(
                subset,
                subset["regime_code"],
                self.config.boundary_days,
                self.config.boundary_weight,
                self.config.weight_mode,
            )
            estimator.fit(subset[self.feature_columns], subset["regime_code"], weights)
            self.submodels[direction_name] = estimator
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.feature_columns]
        direction_partial = self.direction_model.predict_proba(x)
        direction_aligned = np.zeros((len(frame), len(DIRECTIONS)), dtype=float)
        for column, label in enumerate(self.direction_model.classes_):
            direction_aligned[:, DIRECTIONS.index(str(label))] = direction_partial[:, column]

        final = np.zeros((len(frame), len(REGIMES)), dtype=float)
        for direction_name in DIRECTIONS:
            submodel = self.submodels[direction_name]
            conditional = submodel.predict_proba(x)
            direction_probability = direction_aligned[:, DIRECTIONS.index(direction_name)]
            for column, label in enumerate(submodel.classes_):
                final[:, REGIMES.index(str(label))] = direction_probability * conditional[:, column]
        row_sum = final.sum(axis=1, keepdims=True)
        return np.divide(final, row_sum, out=np.full_like(final, 1 / len(REGIMES)), where=row_sum > 0)


class CascadeRegimeModel:
    """Binary cascade: range/trend -> direction -> subtype."""

    def __init__(self, config: ModelConfig, feature_columns: list[str], random_state: int = 42) -> None:
        self.config = config
        self.feature_columns = feature_columns
        self.random_state = random_state
        self.coarse_model = self._new_estimator(0)
        self.direction_model = self._new_estimator(1)
        self.submodels: dict[str, ProbabilityEstimator] = {}

    def _new_estimator(self, seed_offset: int) -> ProbabilityEstimator:
        return ProbabilityEstimator(
            self.config.estimator,
            self.config.min_samples_leaf,
            self.config.max_features,
            self.config.n_estimators,
            self.random_state + seed_offset,
            self.config.selection_method,
            self.config.selection_k,
            self.config.learning_rate,
            self.config.max_leaf_nodes,
            self.config.l2_regularization,
            self.config.max_depth,
            self.config.subsample,
            self.config.reg_alpha,
        )

    def _weights(self, frame: pd.DataFrame, target: pd.Series) -> np.ndarray:
        return segment_balanced_weights(
            frame,
            target,
            self.config.boundary_days,
            self.config.boundary_weight,
            self.config.weight_mode,
        )

    def fit(self, frame: pd.DataFrame) -> "CascadeRegimeModel":
        direction = frame["regime_code"].map(DIRECTION_BY_REGIME)
        coarse = direction.where(direction.eq("RANGE"), "DIRECTIONAL")
        self.coarse_model.fit(
            frame[self.feature_columns],
            coarse,
            self._weights(frame, coarse),
        )

        directional = frame.loc[direction.ne("RANGE")].copy()
        directional_target = directional["regime_code"].map(DIRECTION_BY_REGIME)
        self.direction_model.fit(
            directional[self.feature_columns],
            directional_target,
            self._weights(directional, directional_target),
        )

        for offset, branch in enumerate(DIRECTIONS, start=2):
            subset = frame.loc[direction.eq(branch)].copy()
            estimator = self._new_estimator(offset)
            estimator.fit(
                subset[self.feature_columns],
                subset["regime_code"],
                self._weights(subset, subset["regime_code"]),
            )
            self.submodels[branch] = estimator
        return self

    @staticmethod
    def _aligned(estimator: ProbabilityEstimator, x: pd.DataFrame, labels: list[str]) -> np.ndarray:
        partial = estimator.predict_proba(x)
        aligned = np.zeros((len(x), len(labels)), dtype=float)
        for column, label in enumerate(estimator.classes_):
            aligned[:, labels.index(str(label))] = partial[:, column]
        return aligned

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.feature_columns]
        coarse = self._aligned(self.coarse_model, x, ["DIRECTIONAL", "RANGE"])
        direction = self._aligned(self.direction_model, x, ["UP", "DOWN"])
        final = np.zeros((len(frame), len(REGIMES)), dtype=float)

        range_conditional = self._aligned(self.submodels["RANGE"], x, REGIMES_BY_DIRECTION["RANGE"])
        for index, regime in enumerate(REGIMES_BY_DIRECTION["RANGE"]):
            final[:, REGIMES.index(regime)] = coarse[:, 1] * range_conditional[:, index]

        for direction_index, branch in enumerate(("UP", "DOWN")):
            conditional = self._aligned(self.submodels[branch], x, REGIMES_BY_DIRECTION[branch])
            branch_probability = coarse[:, 0] * direction[:, direction_index]
            for index, regime in enumerate(REGIMES_BY_DIRECTION[branch]):
                final[:, REGIMES.index(regime)] = branch_probability * conditional[:, index]
        row_sum = final.sum(axis=1, keepdims=True)
        return np.divide(final, row_sum, out=np.full_like(final, 1 / len(REGIMES)), where=row_sum > 0)


def create_model(config: ModelConfig, feature_columns: list[str], random_state: int = 42):
    if config.architecture == "direct":
        return DirectRegimeModel(config, feature_columns, random_state)
    if config.architecture == "hierarchical":
        return HierarchicalRegimeModel(config, feature_columns, random_state)
    if config.architecture == "cascade":
        return CascadeRegimeModel(config, feature_columns, random_state)
    raise ValueError(f"Unknown architecture {config.architecture}")


def labels_from_probabilities(probabilities: np.ndarray) -> np.ndarray:
    return np.asarray(REGIMES, dtype=object)[np.argmax(probabilities, axis=1)]


def count_segments(labels: Iterable[str]) -> int:
    values = list(labels)
    if not values:
        return 0
    return 1 + sum(left != right for left, right in zip(values[:-1], values[1:]))


def metric_summary(y_true: Iterable[str], y_pred: Iterable[str]) -> dict[str, object]:
    truth = np.asarray(list(y_true), dtype=object)
    prediction = np.asarray(list(y_pred), dtype=object)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        prediction,
        labels=REGIMES,
        zero_division=0,
    )
    true_segments = count_segments(truth)
    predicted_segments = count_segments(prediction)
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        # Average recall over the fixed six-class label space. Unlike sklearn's
        # default balanced_accuracy_score, this is stable when a fold lacks a class.
        "balanced_accuracy": float(np.mean(recall)),
        "macro_f1": float(f1_score(truth, prediction, labels=REGIMES, average="macro", zero_division=0)),
        "true_segments": int(true_segments),
        "predicted_segments": int(predicted_segments),
        "segment_ratio": float(predicted_segments / true_segments) if true_segments else None,
        "per_class": {
            regime: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, regime in enumerate(REGIMES)
        },
        "confusion_matrix": confusion_matrix(truth, prediction, labels=REGIMES).tolist(),
    }


def decode_probabilities(
    probabilities: np.ndarray,
    alpha: float = 1.0,
    margin: float = 0.0,
    confirm_days: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if len(probabilities) == 0:
        return np.array([], dtype=object), probabilities.copy()
    smoothed = np.empty_like(probabilities, dtype=float)
    smoothed[0] = probabilities[0]
    for index in range(1, len(probabilities)):
        smoothed[index] = alpha * probabilities[index] + (1 - alpha) * smoothed[index - 1]

    current = int(np.argmax(smoothed[0]))
    pending: int | None = None
    pending_count = 0
    decoded = np.empty(len(smoothed), dtype=object)
    decoded[0] = REGIMES[current]
    for index in range(1, len(smoothed)):
        candidate = int(np.argmax(smoothed[index]))
        advantage = float(smoothed[index, candidate] - smoothed[index, current])
        if candidate != current and advantage >= margin:
            if pending == candidate:
                pending_count += 1
            else:
                pending = candidate
                pending_count = 1
            if pending_count >= confirm_days:
                current = candidate
                pending = None
                pending_count = 0
        else:
            pending = None
            pending_count = 0
        decoded[index] = REGIMES[current]
    return decoded, smoothed


def estimate_switch_matrix(labels: Iterable[str], pseudocount: float = 0.5) -> np.ndarray:
    """Estimate destination preferences at boundaries, excluding self-transitions."""

    values = list(labels)
    counts = np.full((len(REGIMES), len(REGIMES)), pseudocount, dtype=float)
    np.fill_diagonal(counts, 0.0)
    for left, right in zip(values[:-1], values[1:]):
        if left != right and left in REGIMES and right in REGIMES:
            counts[REGIMES.index(left), REGIMES.index(right)] += 1.0
    row_sums = counts.sum(axis=1, keepdims=True)
    return np.divide(
        counts,
        row_sums,
        out=np.full_like(counts, 1 / max(len(REGIMES) - 1, 1)),
        where=row_sums > 0,
    )


def decode_transition_probabilities(
    probabilities: np.ndarray,
    switch_matrix: np.ndarray,
    persistence: float = 0.96,
    emission_power: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Bayesian-style filter using only the previous posterior and current score."""

    if len(probabilities) == 0:
        return np.array([], dtype=object), probabilities.copy()
    transition = persistence * np.eye(len(REGIMES)) + (1 - persistence) * switch_matrix
    filtered = np.empty_like(probabilities, dtype=float)
    first = np.power(np.clip(probabilities[0], 1e-12, 1.0), emission_power)
    filtered[0] = first / first.sum()
    for index in range(1, len(probabilities)):
        prior = filtered[index - 1] @ transition
        emission = np.power(np.clip(probabilities[index], 1e-12, 1.0), emission_power)
        posterior = prior * emission
        total = posterior.sum()
        filtered[index] = posterior / total if total > 0 else probabilities[index]
    return labels_from_probabilities(filtered), filtered


def decode_with_params(
    probabilities: np.ndarray,
    params: dict[str, object],
    switch_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    method = str(params.get("method", "ewm"))
    if method == "ewm":
        return decode_probabilities(
            probabilities,
            alpha=float(params["alpha"]),
            margin=float(params["margin"]),
            confirm_days=int(params["confirm_days"]),
        )
    if method == "transition":
        if switch_matrix is None:
            raise ValueError("switch_matrix is required for the transition decoder")
        return decode_transition_probabilities(
            probabilities,
            switch_matrix,
            persistence=float(params["persistence"]),
            emission_power=float(params["emission_power"]),
        )
    raise ValueError(f"Unknown decoder method {method}")


def tune_decoder(
    validation_sequences: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[dict[str, object], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for alpha, margin, confirm_days in product(
        (0.2, 0.35, 0.5, 0.7, 1.0),
        (0.0, 0.03, 0.06, 0.10),
        (1, 2, 3, 5),
    ):
        fold_scores = []
        fold_f1 = []
        fold_accuracy = []
        fold_ratios = []
        for truth, probabilities, _ in validation_sequences:
            decoded, _ = decode_probabilities(probabilities, alpha, margin, confirm_days)
            metrics = metric_summary(truth, decoded)
            ratio = float(metrics["segment_ratio"] or 1.0)
            penalty = 0.03 * abs(np.log(max(ratio, 1e-6)))
            fold_scores.append(float(metrics["macro_f1"]) - penalty)
            fold_f1.append(float(metrics["macro_f1"]))
            fold_accuracy.append(float(metrics["accuracy"]))
            fold_ratios.append(ratio)
        rows.append(
            {
                "method": "ewm",
                "alpha": alpha,
                "margin": margin,
                "confirm_days": confirm_days,
                "persistence": np.nan,
                "emission_power": np.nan,
                "selection_score": float(np.mean(fold_scores)),
                "mean_macro_f1": float(np.mean(fold_f1)),
                "mean_accuracy": float(np.mean(fold_accuracy)),
                "mean_segment_ratio": float(np.mean(fold_ratios)),
            }
        )
    for persistence, emission_power in product(
        (0.70, 0.80, 0.90, 0.94, 0.96, 0.98, 0.99),
        (0.5, 1.0, 1.5, 2.0, 3.0),
    ):
        fold_scores = []
        fold_f1 = []
        fold_accuracy = []
        fold_ratios = []
        for truth, probabilities, training_truth in validation_sequences:
            switch_matrix = estimate_switch_matrix(training_truth)
            decoded, _ = decode_transition_probabilities(
                probabilities,
                switch_matrix,
                persistence=persistence,
                emission_power=emission_power,
            )
            metrics = metric_summary(truth, decoded)
            ratio = float(metrics["segment_ratio"] or 1.0)
            penalty = 0.03 * abs(np.log(max(ratio, 1e-6)))
            fold_scores.append(float(metrics["macro_f1"]) - penalty)
            fold_f1.append(float(metrics["macro_f1"]))
            fold_accuracy.append(float(metrics["accuracy"]))
            fold_ratios.append(ratio)
        rows.append(
            {
                "method": "transition",
                "alpha": np.nan,
                "margin": np.nan,
                "confirm_days": np.nan,
                "persistence": persistence,
                "emission_power": emission_power,
                "selection_score": float(np.mean(fold_scores)),
                "mean_macro_f1": float(np.mean(fold_f1)),
                "mean_accuracy": float(np.mean(fold_accuracy)),
                "mean_segment_ratio": float(np.mean(fold_ratios)),
            }
        )
    leaderboard = pd.DataFrame(rows).sort_values(
        ["selection_score", "mean_macro_f1", "mean_accuracy"], ascending=False
    ).reset_index(drop=True)
    best = leaderboard.iloc[0]
    if best["method"] == "transition":
        params = {
            "method": "transition",
            "persistence": float(best["persistence"]),
            "emission_power": float(best["emission_power"]),
        }
    else:
        params = {
            "method": "ewm",
            "alpha": float(best["alpha"]),
            "margin": float(best["margin"]),
            "confirm_days": int(best["confirm_days"]),
        }
    return params, leaderboard
