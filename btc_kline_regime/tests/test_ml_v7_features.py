from __future__ import annotations

import numpy as np
import pandas as pd

from ml_v7_classifier.features import build_features
from ml_v7_classifier.train import (
    count_runs,
    estimate_transition_matrix,
    model_specs,
    select_smoothing_candidate,
    smooth_probabilities,
)


def synthetic_bars(rows: int = 260) -> pd.DataFrame:
    index = np.arange(rows, dtype=float)
    close = 30_000 * np.exp(0.0008 * index + 0.025 * np.sin(index / 11))
    open_price = close * (1 + 0.003 * np.sin(index / 3))
    high = np.maximum(open_price, close) * (1.01 + 0.002 * np.cos(index / 7))
    low = np.minimum(open_price, close) * (0.99 - 0.002 * np.sin(index / 5))
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=rows, freq="D", tz="UTC"),
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1_000 + 30 * np.sin(index / 9) + index,
            "quote_volume": (1_000 + index) * close,
            "trade_count": 10_000 + index * 7,
            "is_closed": True,
        }
    )


def test_v7_ml_features_are_prefix_invariant_and_strictly_trailing():
    bars = synthetic_bars()
    full = build_features(bars).frame
    prefix = build_features(bars.iloc[:190]).frame

    columns = [column for column in prefix.columns if column != "timestamp"]
    np.testing.assert_allclose(
        full.loc[189, columns].to_numpy(dtype=float),
        prefix.loc[189, columns].to_numpy(dtype=float),
        equal_nan=True,
        rtol=1e-12,
        atol=1e-12,
    )


def test_v7_ml_feature_sets_cover_price_activity_and_multiscale_windows():
    bundle = build_features(synthetic_bars())

    assert len(bundle.feature_sets["price_core"]) > 50
    assert len(bundle.feature_sets["price_multiscale"]) > len(bundle.feature_sets["price_core"])
    assert len(bundle.feature_sets["all_multiscale"]) > len(bundle.feature_sets["price_multiscale"])
    assert "return_3" in bundle.feature_sets["price_core"]
    assert "return_120" in bundle.feature_sets["price_multiscale"]
    assert "trade_count_z_90" in bundle.feature_sets["all_multiscale"]
    assert not any("segment" in name for name in bundle.feature_sets["all_multiscale"])


def test_v7_visual_feature_set_adds_causal_path_shape_measurements():
    bundle = build_features(synthetic_bars())

    assert len(bundle.feature_sets["v7_visual_core"]) > len(bundle.feature_sets["price_core"])
    assert len(bundle.feature_sets["v7_visual_multiscale"]) > len(
        bundle.feature_sets["price_multiscale"]
    )
    assert len(bundle.feature_sets["v7_visual_summary"]) < len(
        bundle.feature_sets["v7_visual_core"]
    )
    assert len(bundle.feature_sets["v7_visual_activity"]) > len(
        bundle.feature_sets["all_multiscale"]
    )
    assert "visual_choppiness_20" in bundle.feature_sets["v7_visual_core"]
    assert "visual_extreme_order_30" in bundle.feature_sets["v7_visual_core"]
    assert "visual_adx_14" in bundle.feature_sets["v7_visual_core"]
    assert "visual_width_rank_30_252" in bundle.feature_sets["v7_visual_core"]
    assert "visual_unilateral_down_score_max" in bundle.feature_sets["v7_visual_core"]
    assert "trade_count_z_90" in bundle.feature_sets["v7_visual_activity"]
    assert not any("segment" in name for name in bundle.feature_sets["v7_visual_activity"])


def test_causal_markov_filter_reduces_noisy_daily_switches():
    training_labels = np.array([0] * 30 + [1] * 30 + [0] * 30, dtype=int)
    transition = estimate_transition_matrix(training_labels, 2)
    probabilities = np.array(
        [[0.55, 0.45] if index % 2 == 0 else [0.45, 0.55] for index in range(40)]
    )

    raw, _ = smooth_probabilities(probabilities, alpha=1.0, confirmation_days=1)
    filtered, _ = smooth_probabilities(
        probabilities,
        alpha=1.0,
        confirmation_days=1,
        transition=transition,
        transition_weight=1.0,
    )

    np.testing.assert_allclose(transition.sum(axis=1), 1.0)
    assert count_runs(filtered) < count_runs(raw)


def test_price_only_model_grid_keeps_all_model_families_without_activity_features():
    specs = model_specs(quick=False, feature_policy="price-only")

    assert {spec.model_family for spec in specs} == {
        "LogisticRegression",
        "RandomForest",
        "ExtraTrees",
        "HistGradientBoosting",
        "XGBoost GPU",
        "CatBoost GPU",
    }
    assert all(spec.feature_set in {"price_core", "price_multiscale"} for spec in specs)


def test_v7_enhanced_grid_keeps_legacy_baseline_and_all_model_families():
    specs = model_specs(quick=False, feature_policy="v7-enhanced")

    assert {spec.model_family for spec in specs} == {
        "LogisticRegression",
        "RandomForest",
        "ExtraTrees",
        "HistGradientBoosting",
        "XGBoost GPU",
        "CatBoost GPU",
    }
    assert any(spec.experiment_id == "baseline_rf_core_leaf3" for spec in specs)
    assert any(spec.feature_set == "v7_visual_core" for spec in specs)
    assert any(spec.feature_set == "v7_visual_summary" for spec in specs)
    assert any(spec.feature_set == "v7_visual_multiscale" for spec in specs)
    assert any(spec.feature_set == "v7_visual_activity" for spec in specs)


def test_decoder_selection_prefers_stable_candidate_before_higher_fragmented_f1():
    selected = select_smoothing_candidate(
        [
            {
                "validation_macro_f1_mean": 0.31,
                "validation_macro_f1_std": 0.02,
                "validation_run_ratio_mean": 5.0,
            },
            {
                "validation_macro_f1_mean": 0.27,
                "validation_macro_f1_std": 0.03,
                "validation_run_ratio_mean": 1.6,
            },
        ]
    )

    assert selected["validation_run_ratio_mean"] == 1.6
