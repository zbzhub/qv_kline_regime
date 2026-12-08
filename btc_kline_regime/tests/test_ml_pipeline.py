import numpy as np

from ml_v7_classifier.pipeline import FittedPipeline


def test_pipeline_keeps_all_missing_columns_during_feature_selection():
    from sklearn.linear_model import LogisticRegression

    matrix = np.array(
        [
            [0.0, np.nan, 1.0],
            [0.5, np.nan, 0.8],
            [1.0, np.nan, 0.2],
            [1.5, np.nan, 0.0],
        ]
    )
    target = np.array([0, 0, 1, 1])
    pipeline = FittedPipeline.fit(
        matrix,
        target,
        ["signal", "empty", "counter_signal"],
        LogisticRegression(random_state=42),
        selector_k=2,
        class_count=2,
    )

    assert len(pipeline.feature_names) == 2
    assert pipeline.transform(matrix).shape == (4, 2)
    np.testing.assert_allclose(pipeline.predict_proba(matrix).sum(axis=1), 1.0)
