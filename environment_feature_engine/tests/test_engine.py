from dataclasses import replace

import pandas as pd

from environment_features.adapters import DataBundle
from environment_features.config import load_config
from environment_features.engine import StructuredFeatureEngine
from environment_features.registry import FEATURE_REGISTRY, STRUCTURED_SCORE_MAP


def test_engine_generates_complete_structured_snapshot(demo_bundle, demo_as_of):
    snapshot = StructuredFeatureEngine(load_config()).calculate(demo_bundle, demo_as_of)
    records = {record.feature_code: record for record in snapshot.features}

    assert len(records) == 109
    assert set(records) == set(FEATURE_REGISTRY)
    assert set(snapshot.structured_scores) == set(STRUCTURED_SCORE_MAP)
    assert records["SD18"].feature_score is not None
    assert records["SO18"].feature_score is not None
    assert records["SH14"].feature_score is not None
    assert records["SP06"].feature_score is not None
    assert records["SM17"].feature_score is not None
    assert records["SX20"].feature_score is not None
    assert records["DQ07"].feature_score == 100.0
    assert all("NOT_IMPLEMENTED" not in record.quality_flags for record in records.values())


def test_future_available_data_does_not_change_historical_result(demo_bundle, demo_as_of):
    engine = StructuredFeatureEngine(load_config())
    baseline = engine.calculate(demo_bundle, demo_as_of)
    future = demo_bundle.series.iloc[[-1]].copy()
    future["observed_at"] = demo_as_of + pd.Timedelta(days=1)
    future["available_at"] = demo_as_of + pd.Timedelta(days=2)
    future["metric"] = "total_oi_value"
    future["value"] = 1e20
    modified = replace(
        demo_bundle,
        series=pd.concat([demo_bundle.series, future], ignore_index=True),
    )
    replayed = engine.calculate(modified, demo_as_of)

    baseline_features = {item.feature_code: item for item in baseline.features}
    replayed_features = {item.feature_code: item for item in replayed.features}
    for code in ("SD01", "SD02", "SD04", "SD18", "DQ07"):
        assert replayed_features[code].to_dict() == baseline_features[code].to_dict()


def test_empty_bundle_degrades_without_fabricating_scores(demo_as_of):
    snapshot = StructuredFeatureEngine(load_config()).calculate(DataBundle.empty(), demo_as_of)
    records = {record.feature_code: record for record in snapshot.features}

    assert snapshot.structured_scores["data_quality"] == 0.0
    assert "DATA_QUALITY_LOW" in snapshot.labels
    assert "STRUCTURED_DATA_QUALITY_LOW" in snapshot.quality_flags
    assert records["SD18"].feature_score is None
    assert records["SD18"].confidence == 0.0


def test_daily_history_uses_configured_cutoff(demo_bundle):
    engine = StructuredFeatureEngine(load_config())
    snapshots = engine.calculate_history(demo_bundle, "2026-07-08", "2026-07-10")

    assert len(snapshots) == 3
    assert snapshots[0].as_of_time.isoformat() == "2026-07-08T00:15:00+00:00"
    assert snapshots[-1].snapshot_id.endswith("20260710")
