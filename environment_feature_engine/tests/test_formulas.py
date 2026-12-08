import numpy as np
import pandas as pd

from environment_features.formulas import (
    directional_score,
    hhi,
    historical_percentile,
    normalized_entropy,
    robust_z,
    weighted_score,
)


def test_point_in_time_standardization_detects_current_extreme():
    baseline = pd.Series(np.linspace(10.0, 20.0, 120))
    series = pd.concat([baseline, pd.Series([50.0])], ignore_index=True)

    z_score = robust_z(series, window=120, min_history=90)
    percentile = historical_percentile(series, window=120, min_history=90)

    assert z_score is not None and z_score > 3
    assert percentile == 1.0
    assert directional_score(z_score) > 90


def test_concentration_entropy_and_weighted_scores():
    assert hhi([50, 50]) == 0.5
    assert normalized_entropy([0.5, 0.5]) == 100.0

    score, coverage = weighted_score(
        {"a": 100.0, "b": None, "c": -50.0},
        {"a": 0.5, "b": 0.25, "c": 0.25},
    )
    assert score == 50.0
    assert coverage == 0.75
