from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime_classifier.data import (
    assign_time_splits,
    attach_segments,
    build_delayed_inference_map,
    build_delayed_training_map,
    validate_stable_frame,
)
from regime_classifier.features import build_causal_features, feature_snapshot_is_causal
from regime_classifier.modeling import decode_probabilities, sample_weights


def _frame(rows: int = 500) -> pd.DataFrame:
    index = np.arange(rows, dtype=float)
    close = 100.0 * np.exp(index * 0.0005 + np.sin(index / 15.0) * 0.01)
    state = np.repeat(
        ["CHOPPY_UP", "WIDE_RANGE", "CHOPPY_DOWN", "NARROW_RANGE", "UNILATERAL_DOWN"],
        rows // 5,
    )
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=rows, freq="D", tz="UTC"),
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1000.0 + index,
            "state": state,
        }
    )


def test_features_are_strictly_causal() -> None:
    frame = _frame()
    assert feature_snapshot_is_causal(frame, 350)
    features = build_causal_features(frame)
    assert features.iloc[350].notna().all()


def test_time_split_rejects_a_boundary_inside_a_segment() -> None:
    frame = attach_segments(validate_stable_frame(_frame()))
    with pytest.raises(ValueError, match="cuts segment"):
        assign_time_splits(
            frame,
            validation_start="2024-09-01",
            test_start="2025-02-05",
            lookback=240,
        )


def test_segment_weights_do_not_let_long_blocks_dominate() -> None:
    frame = attach_segments(validate_stable_frame(_frame()))
    weights = sample_weights(frame)
    totals = pd.Series(weights).groupby(frame["segment_id"]).sum()
    assert totals.max() / totals.min() < 2.0


def test_decoder_confirmation_is_causal() -> None:
    probabilities = np.array(
        [
            [0.8, 0.2],
            [0.4, 0.6],
            [0.3, 0.7],
            [0.9, 0.1],
        ]
    )
    decoded, _ = decode_probabilities(
        probabilities,
        alpha=1.0,
        confirmation=2,
        margin=0.0,
    )
    assert decoded.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("observation_days", [2, 3, 5, 7])
def test_delayed_mapping_uses_future_observation_and_skips_tail(
    observation_days: int,
) -> None:
    frame = attach_segments(validate_stable_frame(_frame()))
    frame["split"] = "train"
    feature_valid = np.ones(len(frame), dtype=bool)
    mapping = build_delayed_training_map(
        frame,
        feature_valid=feature_valid,
        observation_days=observation_days,
    )
    delay = observation_days - 1
    assert np.all(mapping.observation_positions - mapping.target_positions == delay)
    assert mapping.unclassified_tail_rows == delay
    assert mapping.target_positions[-1] == len(frame) - observation_days


def test_delayed_mapping_purges_cross_split_observations() -> None:
    frame = attach_segments(validate_stable_frame(_frame()))
    frame["split"] = "train"
    frame.loc[300:, "split"] = "test"
    mapping = build_delayed_training_map(
        frame,
        feature_valid=np.ones(len(frame), dtype=bool),
        observation_days=7,
    )
    pairs = zip(mapping.target_positions, mapping.observation_positions)
    assert all(frame.iloc[target]["split"] == frame.iloc[observed]["split"] for target, observed in pairs)
    assert mapping.purged_cross_split_rows == 6


def test_delayed_inference_map_does_not_require_labels() -> None:
    targets, observations = build_delayed_inference_map(
        feature_valid=np.ones(10, dtype=bool),
        observation_days=3,
    )
    assert targets.tolist() == list(range(8))
    assert observations.tolist() == list(range(2, 10))
