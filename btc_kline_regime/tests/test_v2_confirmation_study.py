from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btc_kline_regime.calculation.config import RegimeConfig
from btc_kline_regime.experiments.v2_confirmation_study import (
    apply_confidence_calibrator,
    build_uniform_confirmation_config,
    fit_confidence_calibrator,
    stability_metrics,
)


@pytest.mark.parametrize("days", [2, 3, 4, 5])
def test_uniform_confirmation_config_applies_days_to_every_switch(days: int) -> None:
    config = build_uniform_confirmation_config(RegimeConfig(), days)

    state_machine = config.state_machine
    assert state_machine.confirmation_days == days
    assert state_machine.trend_exit_confirmation_days == days
    assert state_machine.opposite_confirmation_days == days
    assert state_machine.unilateral_promotion_confirmation_days == days
    assert state_machine.unilateral_downgrade_confirmation_days == days
    assert state_machine.protected_directional_confirmation_days == days
    assert state_machine.reentry_cooldown_days == days
    assert not state_machine.allow_strong_immediate_switch
    assert config.reversal.immediate_score_threshold == 1_000_000.0


def test_confidence_calibration_is_monotonic() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    correct = np.array([0, 1, 0, 1, 1, 0, 1, 1], dtype=bool)

    calibrator = fit_confidence_calibrator(scores, correct, bins=4)
    calibrated = apply_confidence_calibrator(scores, calibrator)

    assert np.all(np.diff(calibrated) >= 0)
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))


def test_stability_metrics_count_short_aba_whipsaw() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=7).date,
            "stable_state": [
                "CHOPPY_UP",
                "CHOPPY_UP",
                "WIDE_RANGE",
                "CHOPPY_UP",
                "CHOPPY_UP",
                "CHOPPY_DOWN",
                "CHOPPY_DOWN",
            ],
            "reference_state": [
                "CHOPPY_UP",
                "CHOPPY_UP",
                "CHOPPY_UP",
                "CHOPPY_DOWN",
                "CHOPPY_DOWN",
                "CHOPPY_DOWN",
                "CHOPPY_DOWN",
            ],
        }
    )

    metrics = stability_metrics(frame)

    assert metrics["switches"] == 3
    assert metrics["short_segments_2d"] == 4
    assert metrics["whipsaws_5d"] == 1
