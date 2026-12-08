import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from btc_kline_regime.annotation import (
    ANNOTATION_START_DATE,
    AnnotationRevisionConflict,
    AnnotationStore,
    build_annotation_samples,
    build_history_samples,
    state_from_components,
)
from btc_kline_regime.config import load_config
from btc_kline_regime.demo import generate_demo_bars
from btc_kline_regime.engine import KlineRegimeEngine
from btc_kline_regime.models import RegimeState
from btc_kline_regime.storage.config import PostgresSettings
from btc_kline_regime.storage.postgres import RegimeSnapshot
from btc_kline_regime.webapp import RegimeAnnotationRuntime


def _database_settings() -> PostgresSettings:
    return PostgresSettings(
        host="postgres.test",
        port=5432,
        database="nextalpha",
        user="annotation",
        password="test-password",
    )


def _snapshots(bars: pd.DataFrame) -> list[RegimeSnapshot]:
    results = KlineRegimeEngine(load_config()).classify_history(bars)
    candles = bars.set_index("timestamp")
    return [
        RegimeSnapshot(
            result=result,
            open_price=float(candles.loc[result.as_of_time, "open"]),
            high_price=float(candles.loc[result.as_of_time, "high"]),
            low_price=float(candles.loc[result.as_of_time, "low"]),
            close_price=float(candles.loc[result.as_of_time, "close"]),
            volume=float(candles.loc[result.as_of_time, "volume"]),
            algorithm_version="v2",
        )
        for result in results
        if result.as_of_time >= pd.Timestamp(f"{ANNOTATION_START_DATE}T00:00:00Z")
    ]


def test_state_from_components_accepts_only_six_valid_combinations():
    assert state_from_components("UP", "UNILATERAL") == "UNILATERAL_UP"
    assert state_from_components("FLAT", "WIDE") == "WIDE_RANGE"
    assert state_from_components("DOWN", "CHOPPY") == "CHOPPY_DOWN"
    with pytest.raises(ValueError, match="valid six-state"):
        state_from_components("UP", "WIDE")


def test_annotation_ui_exposes_only_six_direct_state_choices():
    html = Path("src/btc_kline_regime/annotation_system/assets/annotation_ui.html").read_text(
        encoding="utf-8"
    )

    assert html.count("data-state=") == 6
    assert 'id="stateChoices"' in html
    assert 'id="reasonCodes"' not in html
    assert 'id="comment"' not in html
    assert 'id="confidenceChoices"' not in html
    assert 'id="transitionStart"' not in html
    assert 'id="tracks"' in html
    assert 'id="saveDraft"' in html
    assert 'id="addBlock"' in html
    assert 'id="versionPicker"' in html
    assert 'data-version="v3"' in html
    assert 'data-version="v7"' in html
    assert 'id="resetSystem"' in html
    assert 'id="copySource"' in html
    assert 'id="copyUser"' in html
    assert 'id="deleteRecord"' in html
    assert 'class="handle left"' in html
    assert 'class="handle right"' in html
    assert "fetch(`/api/segment-annotations?annotator=" in html
    assert "algorithm_version=${encodeURIComponent(selectedAlgorithmVersion)}" in html
    assert 'fetch("/api/segment-annotations"' in html
    assert 'fetch("/api/segment-annotations/copy"' in html
    assert 'method:"DELETE"' in html
    assert 'fetch("/api/status")' in html
    assert "cloneSystemSegments" in html
    assert "other users" not in html
    assert 'dragmode:"pan"' in html
    assert 'chart.on("plotly_click"' not in html
    assert "--chart-left:154px" in html
    assert "var(--track-left,var(--chart-left)) minmax(0,1fr)" in html
    assert "var(--track-right,var(--chart-right))" in html
    assert "margin:{l:chartLeft,r:chartRight" in html
    assert "function syncTrackGeometry()" in html
    assert "querySelector('.nsewdrag[data-subplot=\"xy\"]')" in html
    assert "HALF_DAY_MS=DAY_MS/2" in html
    assert "toMs(segment.start_date)-HALF_DAY_MS" in html
    assert "toMs(segment.end_date)+HALF_DAY_MS" in html
    assert 'event.key==="ArrowLeft"' in html
    assert 'event.key==="ArrowRight"' in html
    assert "isEditableTarget(event.target)" in html
    assert 'data-days="183">半年</button>' in html
    assert 'data-days="365">1年</button>' in html
    assert 'data-days="730" class="selected">2年</button>' in html
    assert 'data-days="1095">3年</button>' in html
    assert "rangeDays=730" in html
    assert ">30天</button>" not in html
    assert ">90天</button>" not in html
    assert ">180天</button>" not in html


def test_segment_annotation_store_saves_blocks_and_rejects_stale_revisions(tmp_path):
    store = AnnotationStore(tmp_path / "labels.sqlite")
    first = store.save_segment_annotation_set(
        annotator="buzhan",
        expected_revision=0,
        base_algorithm_version="v7",
        base_calculation_version="v7.6.0",
        segments=[
            {
                "start_date": "2021-01-01",
                "end_date": "2021-01-10",
                "state": "CHOPPY_UP",
                "source": "SYSTEM_COPY",
            },
            {
                "start_date": "2021-01-13",
                "end_date": "2021-01-20",
                "state": "WIDE_RANGE",
                "source": "HUMAN_NEW",
            },
        ],
    )

    assert first["revision"] == 1
    assert [item["start_date"] for item in first["segments"]] == [
        "2021-01-01",
        "2021-01-13",
    ]
    assert store.other_segment_annotation_sets("rayer")[0]["annotator"] == "buzhan"
    with pytest.raises(AnnotationRevisionConflict, match="修订号"):
        store.save_segment_annotation_set(
            annotator="buzhan",
            expected_revision=0,
            base_algorithm_version="v7",
            base_calculation_version="v7.6.0",
            segments=first["segments"],
        )
    with pytest.raises(ValueError, match="overlap"):
        store.save_segment_annotation_set(
            annotator="rayer",
            expected_revision=0,
            base_algorithm_version="v7",
            base_calculation_version="v7.6.0",
            segments=[
                {
                    "start_date": "2021-01-01",
                    "end_date": "2021-01-10",
                    "state": "CHOPPY_UP",
                },
                {
                    "start_date": "2021-01-10",
                    "end_date": "2021-01-20",
                    "state": "WIDE_RANGE",
                },
            ],
        )
    v3 = store.save_segment_annotation_set(
        annotator="alice",
        expected_revision=0,
        base_algorithm_version="v3",
        base_calculation_version="v3.4.0",
        segments=first["segments"],
    )
    assert v3["base_algorithm_version"] == "v3"
    with pytest.raises(ValueError, match="V3 or V7"):
        store.save_segment_annotation_set(
            annotator="charlie",
            expected_revision=0,
            base_algorithm_version="v2",
            base_calculation_version="v2.3.3",
            segments=first["segments"],
        )

    with pytest.raises(AnnotationRevisionConflict, match="修订号"):
        store.delete_segment_annotation_set(annotator="buzhan", expected_revision=0)
    deleted = store.delete_segment_annotation_set(annotator="buzhan", expected_revision=1)
    assert deleted == {
        "annotator": "buzhan",
        "deleted_revision": 1,
        "deleted_segments": 2,
    }
    assert store.segment_annotation_set("buzhan") is None
    with pytest.raises(ValueError, match="does not exist"):
        store.delete_segment_annotation_set(annotator="buzhan", expected_revision=1)


def test_compare_ui_supports_multi_version_comparison():
    html = Path("src/btc_kline_regime/annotation_system/assets/compare_ui.html").read_text(
        encoding="utf-8"
    )

    assert 'id="versionPicker"' in html
    assert 'id="versionResults"' in html
    assert "fetch(`/api/compare${query}`)" in html
    assert 'dash:"dot"' in html
    assert 'type:"candlestick"' in html
    assert 'type:"bar"' in html
    assert "function buildSegments(versionId)" in html
    assert 'meta:{role:"regime-segment"}' in html
    assert 'id="segmentSelection"' in html
    assert "toggleSegment" in html
    assert "function moveSegment(offset)" in html
    assert "selectedSegment?moveSegment(-1):moveDay(-1)" in html
    assert "selectedSegment?moveSegment(1):moveDay(1)" in html
    assert "STATE_TINT[selectedSegment.state]" in html
    assert 'dragmode:"pan"' in html
    assert "if(point?.x)setSelectedDate" not in html
    assert "function bindSegmentClicks(chart)" in html
    assert 'ancestor.style.pointerEvents="all"' in html
    assert 'node.style.pointerEvents="none"' in html
    assert "Promise.resolve(renderTask).then(()=>bindSegmentClicks(chart))" in html
    assert 'event.key==="Escape"' in html
    assert 'event.key==="ArrowLeft"' in html
    assert 'event.key==="ArrowRight"' in html
    assert "isEditableTarget(event.target)" in html
    assert 'data-days="183">半年</button>' in html
    assert 'data-days="365">1年</button>' in html
    assert 'data-days="730" class="selected">2年</button>' in html
    assert 'data-days="1095">3年</button>' in html
    assert "rangeDays=730" in html
    assert ">30天</button>" not in html
    assert ">90天</button>" not in html
    assert ">180天</button>" not in html


def test_blind_labels_stay_hidden_until_submission_and_export_as_gold(tmp_path):
    engine = KlineRegimeEngine(load_config())
    samples = build_annotation_samples(
        engine.classify_history(generate_demo_bars(900, seed=11)), total=24
    )
    store = AnnotationStore(tmp_path / "labels.sqlite")
    store.initialize(samples)

    task = store.next_blind_task("rayer")
    assert task is not None
    assert "model_stable_state" not in task
    payload = {
        "sample_id": task["sample_id"],
        "direction": "UP",
        "style": "UNILATERAL",
        "human_confidence": "CLEAR",
        "reason_codes": ["DIRECTION_CLEAR"],
        "is_transition": False,
        "data_issue": False,
    }
    store.record_blind_annotation({**payload, "annotator": "rayer"})
    store.record_blind_annotation({**payload, "annotator": "buzhan"})

    review = store.review_after_submission(task["sample_id"], "rayer")
    assert review["human_annotation"]["final_state"] == "UNILATERAL_UP"
    assert review["other_annotations"][0]["annotator"] == "buzhan"
    assert review["model"]["stable_state"] in {
        "UNILATERAL_UP",
        "CHOPPY_UP",
        "NARROW_RANGE",
        "WIDE_RANGE",
        "UNILATERAL_DOWN",
        "CHOPPY_DOWN",
    }
    exported = store.export_frame()
    assert len(exported) == 25
    assert json.loads(exported.loc[0, "model_payload"])["stable_state"]
    assert store.evaluate()["golden_samples"] == 1


def test_runtime_reads_postgres_snapshots_and_keeps_chart_point_in_time(tmp_path):
    bars = generate_demo_bars(900, seed=17)
    snapshots = _snapshots(bars)
    loader_calls = []
    runtime = RegimeAnnotationRuntime(
        runtime_dir=tmp_path / "runtime",
        database=_database_settings(),
        visible_days=90,
        snapshot_loader=lambda database, start: loader_calls.append((database, start)) or snapshots,
    )
    status = runtime.bootstrap()
    assert status["status"] == "ok"
    assert status["data_mode"] == "postgres_read_only"
    assert status["default_algorithm_version"] == "v2"
    assert status["available_versions"][0]["id"] == "v2"
    assert loader_calls == [(_database_settings(), ANNOTATION_START_DATE)]
    task = runtime.store.next_blind_task("buzhan")
    assert task is not None
    payload = runtime.task_payload(task)
    shown = pd.to_datetime([item["timestamp"] for item in payload["candles"]], utc=True)
    assert len(shown) <= 90
    assert shown.max() == pd.Timestamp(payload["sample"]["as_of_time"])
    assert shown.min() >= pd.Timestamp(f"{ANNOTATION_START_DATE}T00:00:00Z")
    history = runtime.history_payload("buzhan")
    assert history["annotation_start_date"] == ANNOTATION_START_DATE
    assert history["selected_algorithm_version"] == "v2"
    assert history["days"]
    assert history["days"][0]["timestamp"][:10] >= ANNOTATION_START_DATE
    assert history["days"][0]["model_stable_state"]


def test_runtime_refreshes_new_postgres_day_without_calculating_regimes(tmp_path):
    bars = generate_demo_bars(650, seed=19)
    initial = bars.iloc[:-1].copy()
    snapshots = iter([_snapshots(initial), _snapshots(bars)])
    runtime = RegimeAnnotationRuntime(
        runtime_dir=tmp_path / "runtime",
        database=_database_settings(),
        visible_days=90,
        snapshot_loader=lambda *_: next(snapshots),
    )

    runtime.bootstrap()
    before = runtime.store.history_overview("buzhan")
    refreshed = runtime.refresh()
    after = runtime.store.history_overview("buzhan")

    assert refreshed[-1].result.as_of_time == pd.Timestamp(bars["timestamp"].iloc[-1])
    assert len(after) == len(before) + 1


def test_historical_tasks_are_available_only_from_2016_and_can_be_loaded_by_date(tmp_path):
    engine = KlineRegimeEngine(load_config())
    results = engine.classify_history(generate_demo_bars(900, seed=23))
    samples = build_history_samples(results)
    assert samples
    assert min(sample["as_of_time"][:10] for sample in samples) >= ANNOTATION_START_DATE

    store = AnnotationStore(tmp_path / "labels.sqlite")
    store.initialize(samples)
    date_text = samples[10]["as_of_time"][:10]
    task = store.task_for_date("rayer", date_text)
    assert task["task_kind"] == "historical_direct"
    assert task["as_of_time"][:10] == date_text
    assert task["already_labeled"] is False
    with pytest.raises(ValueError, match="2016-01-01"):
        store.task_for_date("rayer", "2015-12-31")


def test_runtime_switches_algorithm_results_without_splitting_human_labels(tmp_path):
    bars = generate_demo_bars(900, seed=27)
    v2_snapshots = _snapshots(bars)
    v3_snapshots = [
        replace(
            snapshot,
            result=replace(
                snapshot.result,
                calculation_version="v3.0.0",
                stable_state=RegimeState.WIDE_RANGE,
            ),
            algorithm_version="v3",
        )
        for snapshot in v2_snapshots
    ]
    runtime = RegimeAnnotationRuntime(
        runtime_dir=tmp_path / "runtime",
        database=_database_settings(),
        visible_days=90,
        snapshot_loader=lambda *_: [*v2_snapshots, *v3_snapshots],
    )
    runtime.bootstrap()

    v2_history = runtime.history_payload("buzhan", "v2")
    sample = v2_history["days"][10]
    runtime.store.record_blind_annotation(
        {
            "sample_id": sample["sample_id"],
            "annotator": "rayer",
            "direction": "UP",
            "style": "CHOPPY",
            "human_confidence": "CLEAR",
            "reason_codes": ["DIRECTION_CLEAR"],
            "is_transition": False,
            "data_issue": False,
        }
    )

    v2_history = runtime.history_payload("buzhan", "v2")
    v3_history = runtime.history_payload("buzhan", "v3")
    v2_day = v2_history["days"][10]
    v3_day = v3_history["days"][10]
    assert v2_history["default_algorithm_version"] == "v2"
    assert [item["id"] for item in v3_history["available_versions"]] == ["v2", "v3"]
    assert v2_day["calculation_version"] == "v2.3.3"
    assert v3_day["calculation_version"] == "v3.0.0"
    assert v3_day["model_stable_state"] == "WIDE_RANGE"
    assert v2_day["annotation_count"] == v3_day["annotation_count"] == 1
    assert v2_day["human_states"] == v3_day["human_states"] == ["CHOPPY_UP"]
    comparison = runtime.compare_payload(["v2", "v3"])
    compared_day = comparison["days"][10]
    assert comparison["selected_versions"] == ["v2", "v3"]
    assert compared_day["versions"]["v2"]["calculation_version"] == "v2.3.3"
    assert compared_day["versions"]["v3"]["calculation_version"] == "v3.0.0"
    assert compared_day["versions"]["v3"]["stable_state"] == "WIDE_RANGE"
    assert compared_day["open"] == v2_snapshots[10].open_price
    with pytest.raises(ValueError, match="unavailable"):
        runtime.history_payload("buzhan", "v4")
    with pytest.raises(ValueError, match="unavailable"):
        runtime.compare_payload(["v4"])


def test_runtime_switches_v3_v7_block_drafts_and_exposes_saved_peer_tracks(tmp_path):
    bars = generate_demo_bars(900, seed=28)
    v2_snapshots = _snapshots(bars)
    v7_snapshots = [
        replace(
            snapshot,
            result=replace(snapshot.result, calculation_version="v7.7.0"),
            algorithm_version="v7",
        )
        for snapshot in v2_snapshots
    ]
    v3_snapshots = [
        replace(
            snapshot,
            result=replace(snapshot.result, calculation_version="v3.4.0"),
            algorithm_version="v3",
        )
        for snapshot in v2_snapshots
    ]
    runtime = RegimeAnnotationRuntime(
        runtime_dir=tmp_path / "runtime",
        database=_database_settings(),
        visible_days=90,
        snapshot_loader=lambda *_: [*v2_snapshots, *v3_snapshots, *v7_snapshots],
    )
    status = runtime.bootstrap()

    assert status["default_algorithm_version"] == "v7"
    initial = runtime.segment_annotation_payload("buzhan")
    assert initial["system"]["algorithm_version"] == "v7"
    assert initial["system"]["calculation_version"] == "v7.7.0"
    assert initial["mine"]["revision"] == 0
    assert initial["mine"]["persisted"] is False
    assert initial["mine"]["segments"][0]["source"] == "SYSTEM_COPY"
    assert initial["days"][0]["timestamp"][:10] >= ANNOTATION_START_DATE
    assert [item["id"] for item in initial["available_versions"]] == ["v3", "v7"]

    v3_view = runtime.segment_annotation_payload("buzhan", "v3")
    assert v3_view["system"]["algorithm_version"] == "v3"
    assert v3_view["system"]["calculation_version"] == "v3.4.0"
    assert v3_view["mine"]["base_algorithm_version"] == "v3"
    with pytest.raises(ValueError, match="only V3 and V7"):
        runtime.segment_annotation_payload("buzhan", "v2")

    saved = runtime.save_segment_annotations(
        {
            "annotator": "buzhan",
            "algorithm_version": "v3",
            "expected_revision": 0,
            "segments": v3_view["mine"]["segments"],
        }
    )
    assert saved["revision"] == 1
    assert saved["base_algorithm_version"] == "v3"
    peer_view = runtime.segment_annotation_payload("rayer")
    assert peer_view["peers"][0]["annotator"] == "buzhan"
    assert peer_view["peers"][0]["base_algorithm_version"] == "v3"
    assert peer_view["peers"][0]["segments"] == saved["segments"]

    copied = runtime.copy_segment_annotations(
        {
            "source_annotator": "buzhan",
            "target_annotator": "rayer",
            "expected_revision": 0,
        }
    )
    assert copied["annotator"] == "rayer"
    assert copied["revision"] == 1
    assert copied["base_algorithm_version"] == "v3"
    assert [
        (item["start_date"], item["end_date"], item["state"], item["source"])
        for item in copied["segments"]
    ] == [
        (item["start_date"], item["end_date"], item["state"], item["source"])
        for item in saved["segments"]
    ]
    with pytest.raises(AnnotationRevisionConflict, match="修订号"):
        runtime.copy_segment_annotations(
            {
                "source_annotator": "buzhan",
                "target_annotator": "rayer",
                "expected_revision": 0,
            }
        )
    deleted = runtime.delete_segment_annotations(
        {"annotator": "rayer", "expected_revision": copied["revision"]}
    )
    assert deleted["deleted_segments"] == len(copied["segments"])
    assert runtime.store.segment_annotation_set("rayer") is None


def test_history_overview_and_selected_day_annotations_share_human_label_state(tmp_path):
    engine = KlineRegimeEngine(load_config())
    samples = build_history_samples(engine.classify_history(generate_demo_bars(900, seed=29)))
    store = AnnotationStore(tmp_path / "labels.sqlite")
    store.initialize(samples)
    sample = samples[15]
    store.record_blind_annotation(
        {
            "sample_id": sample["sample_id"],
            "annotator": "rayer",
            "direction": "UP",
            "style": "UNILATERAL",
            "human_confidence": "CLEAR",
            "reason_codes": ["DIRECTION_CLEAR"],
            "is_transition": False,
            "data_issue": False,
        }
    )

    overview = store.history_overview("buzhan")
    selected = next(item for item in overview if item["sample_id"] == sample["sample_id"])
    assert len(overview) == len(samples)
    assert selected["annotation_count"] == 1
    assert selected["human_states"] == ["UNILATERAL_UP"]
    assert selected["my_state"] is None
    assert selected["model_raw_state"]
    assert "model_pending_state" in selected
    assert "model_change_reason" in selected

    annotations = store.sample_annotations(sample["sample_id"])
    assert annotations["annotations"][0]["annotator"] == "rayer"
    assert annotations["annotations"][0]["final_state"] == "UNILATERAL_UP"


def test_history_refresh_updates_model_snapshot_without_changing_human_annotation(tmp_path):
    engine = KlineRegimeEngine(load_config())
    results = engine.classify_history(generate_demo_bars(900, seed=31))
    samples = build_history_samples(results)
    store = AnnotationStore(tmp_path / "labels.sqlite")
    store.initialize(samples)
    sample = samples[12]
    store.record_blind_annotation(
        {
            "sample_id": sample["sample_id"],
            "annotator": "rayer",
            "direction": "DOWN",
            "style": "CHOPPY",
            "human_confidence": "CLEAR",
            "reason_codes": ["DIRECTION_CLEAR"],
            "is_transition": False,
            "data_issue": False,
        }
    )
    original = next(
        result
        for result in results
        if result.as_of_time.isoformat().replace("+00:00", "Z") == sample["as_of_time"]
    )
    refreshed = replace(original, stable_state=RegimeState.NARROW_RANGE)

    store.add_history_samples([refreshed], visible_days=90)

    overview = store.history_overview("buzhan")
    selected = next(item for item in overview if item["sample_id"] == sample["sample_id"])
    assert selected["model_stable_state"] == "NARROW_RANGE"
    assert selected["annotation_count"] == 1
    assert selected["human_states"] == ["CHOPPY_DOWN"]
