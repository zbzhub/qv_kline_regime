from __future__ import annotations

import numpy as np
import pytest

from btc_kline_regime.experiments.v2_direction_study import (
    confirm_direction,
    direction_metrics,
    tolerant_direction_accuracy,
)


def test_direction_confirmation_requires_a_continuous_streak() -> None:
    raw = np.array(["RANGE", "UP", "DOWN", "UP", "UP"])

    stable = confirm_direction(raw, days=2)

    assert stable.tolist() == ["RANGE", "RANGE", "RANGE", "RANGE", "UP"]


def test_tolerant_accuracy_accepts_only_the_old_direction_after_a_boundary() -> None:
    reference = np.array(["UP", "UP", "DOWN", "DOWN", "DOWN", "DOWN"])
    delayed = np.array(["UP", "UP", "UP", "UP", "DOWN", "DOWN"])
    wrong_third_direction = np.array(["UP", "UP", "RANGE", "RANGE", "DOWN", "DOWN"])

    assert tolerant_direction_accuracy(reference, delayed, grace_days=2) == 1.0
    assert tolerant_direction_accuracy(
        reference, wrong_third_direction, grace_days=2
    ) == pytest.approx(4 / 6)


def test_direction_metrics_report_exact_and_delayed_accuracy_separately() -> None:
    reference = np.array(["UP", "UP", "DOWN", "DOWN", "DOWN", "DOWN"])
    predicted = np.array(["UP", "UP", "UP", "UP", "DOWN", "DOWN"])

    metrics = direction_metrics(reference, predicted)

    assert metrics["exact_accuracy"] == pytest.approx(4 / 6)
    assert metrics["tolerant_accuracy_2d"] == 1.0
    assert metrics["tolerant_accuracy_3d"] == 1.0
