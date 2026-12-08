from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def mutual_information_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    from sklearn.feature_selection import mutual_info_classif

    return mutual_info_classif(X, y, random_state=42)


@dataclass
class FittedPipeline:
    feature_names: list[str]
    imputer: Any
    selector: Any
    scaler: Any
    model: Any
    class_count: int

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        model: Any,
        *,
        selector_k: int | None = None,
        scale: bool = False,
        sample_weight: np.ndarray | None = None,
        class_count: int | None = None,
    ) -> FittedPipeline:
        from sklearn.feature_selection import SelectKBest
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        transformed = imputer.fit_transform(X)
        selector = None
        selected_names = list(feature_names)
        if selector_k and selector_k < transformed.shape[1]:
            selector = SelectKBest(mutual_information_scores, k=selector_k)
            transformed = selector.fit_transform(transformed, y)
            selected_names = [
                name
                for name, keep in zip(feature_names, selector.get_support(), strict=True)
                if keep
            ]
        scaler = None
        if scale:
            scaler = StandardScaler()
            transformed = scaler.fit_transform(transformed)
        fit_kwargs = {"sample_weight": sample_weight} if sample_weight is not None else {}
        model.fit(transformed, y, **fit_kwargs)
        return cls(
            feature_names=selected_names,
            imputer=imputer,
            selector=selector,
            scaler=scaler,
            model=model,
            class_count=class_count or int(np.max(y)) + 1,
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        transformed = self.imputer.transform(X)
        if self.selector is not None:
            transformed = self.selector.transform(transformed)
        if self.scaler is not None:
            transformed = self.scaler.transform(transformed)
        return transformed

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(self.model.predict_proba(self.transform(X)), dtype=float)
        model_classes = np.asarray(self.model.classes_, dtype=int)
        if probabilities.shape[1] == self.class_count and np.array_equal(
            model_classes, np.arange(self.class_count)
        ):
            return probabilities
        aligned = np.zeros((len(probabilities), self.class_count), dtype=float)
        aligned[:, model_classes] = probabilities
        return aligned

    def feature_importance(self) -> list[tuple[str, float]]:
        if hasattr(self.model, "feature_importances_"):
            values = np.asarray(self.model.feature_importances_, dtype=float)
        elif hasattr(self.model, "coef_"):
            values = np.abs(np.asarray(self.model.coef_, dtype=float)).mean(axis=0)
        else:
            return []
        total = float(values.sum())
        normalized = values / total if total > 0 else values
        return sorted(
            zip(self.feature_names, normalized.tolist(), strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
