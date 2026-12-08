from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .pipeline import FittedPipeline

MACRO_CLASSES = ["UP", "RANGE", "DOWN"]
FAMILY_CLASS_INDICES = {
    "UP": (0, 1),
    "RANGE": (2, 3),
    "DOWN": (4, 5),
}
CLASS_TO_FAMILY = np.array([0, 0, 1, 1, 2, 2], dtype=int)


@dataclass
class HierarchicalPipeline:
    """Direction-first classifier with one binary subtype model per direction."""

    feature_names: list[str]
    macro_pipeline: FittedPipeline
    subtype_pipelines: dict[str, FittedPipeline]

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        model_factory: Callable[[], tuple[Any, bool]],
        sample_weight_factory: Callable[[np.ndarray], np.ndarray],
        *,
        selector_k: int | None = None,
    ) -> HierarchicalPipeline:
        macro_target = CLASS_TO_FAMILY[y]
        macro_model, macro_scale = model_factory()
        macro_pipeline = FittedPipeline.fit(
            X,
            macro_target,
            feature_names,
            macro_model,
            selector_k=selector_k,
            scale=macro_scale,
            sample_weight=sample_weight_factory(macro_target),
            class_count=len(MACRO_CLASSES),
        )
        subtype_pipelines: dict[str, FittedPipeline] = {}
        for family, class_indices in FAMILY_CLASS_INDICES.items():
            mask = np.isin(y, class_indices)
            if mask.sum() < 2 or len(np.unique(y[mask])) != 2:
                raise ValueError(f"training rows do not cover both {family} subtypes")
            local_target = np.where(y[mask] == class_indices[0], 0, 1)
            subtype_model, subtype_scale = model_factory()
            subtype_pipelines[family] = FittedPipeline.fit(
                X[mask],
                local_target,
                feature_names,
                subtype_model,
                selector_k=selector_k,
                scale=subtype_scale,
                sample_weight=sample_weight_factory(local_target),
                class_count=2,
            )
        return cls(
            feature_names=list(feature_names),
            macro_pipeline=macro_pipeline,
            subtype_pipelines=subtype_pipelines,
        )

    def predict_layers(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        macro = self.macro_pipeline.predict_proba(X)
        subtypes = {
            family: pipeline.predict_proba(X) for family, pipeline in self.subtype_pipelines.items()
        }
        return macro, subtypes

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        macro, subtypes = self.predict_layers(X)
        combined = np.zeros((len(X), 6), dtype=float)
        for family_index, family in enumerate(MACRO_CLASSES):
            for subtype_index, class_index in enumerate(FAMILY_CLASS_INDICES[family]):
                combined[:, class_index] = (
                    macro[:, family_index] * subtypes[family][:, subtype_index]
                )
        return combined / np.maximum(combined.sum(axis=1, keepdims=True), 1e-12)

    def feature_importance(self) -> list[tuple[str, float]]:
        totals: dict[str, float] = {}
        pipelines = [self.macro_pipeline, *self.subtype_pipelines.values()]
        for pipeline in pipelines:
            for name, value in pipeline.feature_importance():
                totals[name] = totals.get(name, 0.0) + float(value) / len(pipelines)
        denominator = sum(totals.values())
        if denominator <= 0:
            return []
        return sorted(
            ((name, value / denominator) for name, value in totals.items()),
            key=lambda item: item[1],
            reverse=True,
        )
