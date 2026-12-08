import numpy as np

from ml_v7_classifier.hierarchical import (
    CLASS_TO_FAMILY,
    FAMILY_CLASS_INDICES,
    HierarchicalPipeline,
)


def _model_factory():
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=1000, random_state=42), True


def _weights(target: np.ndarray) -> np.ndarray:
    return np.ones(len(target), dtype=float)


def test_hierarchical_pipeline_composes_direction_and_subtype_probabilities():
    rng = np.random.default_rng(42)
    target = np.tile(np.arange(6), 20)
    matrix = rng.normal(size=(len(target), 8))
    matrix[:, 0] += CLASS_TO_FAMILY[target] * 1.5
    matrix[:, 1] += (target % 2) * 0.8

    pipeline = HierarchicalPipeline.fit(
        matrix,
        target,
        [f"feature_{index}" for index in range(matrix.shape[1])],
        _model_factory,
        _weights,
    )
    macro, subtypes = pipeline.predict_layers(matrix)
    combined = pipeline.predict_proba(matrix)

    assert macro.shape == (len(target), 3)
    assert set(subtypes) == set(FAMILY_CLASS_INDICES)
    assert all(probabilities.shape == (len(target), 2) for probabilities in subtypes.values())
    assert combined.shape == (len(target), 6)
    np.testing.assert_allclose(combined.sum(axis=1), 1.0)
    np.testing.assert_allclose(combined[:, :2].sum(axis=1), macro[:, 0])
    np.testing.assert_allclose(combined[:, 2:4].sum(axis=1), macro[:, 1])
    np.testing.assert_allclose(combined[:, 4:].sum(axis=1), macro[:, 2])


def test_hierarchical_pipeline_requires_both_subtypes_in_every_family():
    rng = np.random.default_rng(7)
    target = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    matrix = rng.normal(size=(len(target), 3))

    try:
        HierarchicalPipeline.fit(
            matrix,
            target,
            ["a", "b", "c"],
            _model_factory,
            _weights,
        )
    except ValueError as exc:
        assert "DOWN subtypes" in str(exc)
    else:
        raise AssertionError("missing UNILATERAL_DOWN must be rejected")
