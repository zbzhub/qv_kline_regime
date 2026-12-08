from __future__ import annotations

from datetime import UTC, datetime

from btc_kline_regime.models import DataQuality, FeatureSnapshot


def feature_snapshot(**overrides) -> FeatureSnapshot:
    values = {
        "as_of_time": datetime(2026, 1, 1, tzinfo=UTC),
        "trend_score": 65.0,
        "ret_z_10": 1.5,
        "ret_z_20": 1.7,
        "ret_z_30": 1.9,
        "slope_30": 0.01,
        "slope_return_30": 0.33,
        "r2_30": 0.80,
        "er_30": 0.70,
        "atr_14": 1000.0,
        "natr_14": 0.03,
        "move_atr_30": 5.0,
        "adx_14": 35.0,
        "plus_di_14": 35.0,
        "minus_di_14": 12.0,
        "majority_direction": 1,
        "vote_agreement": 1.0,
        "reversal_count_30": 4.0,
        "reversal_rate_30": 4.0 / 28.0,
        "monotonic_score": 80.0,
        "range_pct_30": 0.20,
        "rv_30": 0.50,
        "range_rank": 0.60,
        "rv_rank": 0.60,
        "width_score": 60.0,
        "trend_score_delta": 2.0,
        "monotonic_score_delta": 1.0,
        "width_score_delta": 1.0,
        "adx_delta": 1.0,
        "v2_ready": True,
        "short_trend_score": 72.0,
        "medium_trend_score": 55.0,
        "long_trend_score": 35.0,
        "trend_evidence_score": 78.0,
        "adaptive_er": 0.52,
        "effective_move_atr": 3.2,
        "swing_direction_score": 45.0,
        "up_path_score": 76.0,
        "down_path_score": 10.0,
        "up_pullback_ratio": 0.25,
        "down_rebound_ratio": 0.80,
    }
    values.update(overrides)
    return FeatureSnapshot(**values)


def good_quality(**overrides) -> DataQuality:
    values = {
        "score": 1.0,
        "completeness": 1.0,
        "continuity": 1.0,
        "freshness": 1.0,
        "source_status_score": 1.0,
        "unrepaired_ratio": 1.0,
        "confidence_cap": 1.0,
        "usable_for_transition": True,
        "flags": (),
    }
    values.update(overrides)
    return DataQuality(**values)
