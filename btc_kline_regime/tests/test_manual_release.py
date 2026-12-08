import pandas as pd
import pytest

from btc_kline_regime.manual_release import build_release_manifest


def _annotation_set(revision: int = 15):
    return {
        "annotator": "buzhan",
        "persisted": True,
        "revision": revision,
        "segments": [
            {
                "start_date": "2020-12-20",
                "end_date": "2021-01-07",
                "state": "UNILATERAL_UP",
                "source": "HUMAN_EDIT",
            },
            {
                "start_date": "2021-01-08",
                "end_date": "2021-01-20",
                "state": "WIDE_RANGE",
                "source": "HUMAN_NEW",
            },
        ],
    }


def test_build_release_manifest_clips_and_renumbers_saved_annotation():
    manifest = build_release_manifest(
        _annotation_set(), start_date="2021-01-01", expected_revision=15
    )

    assert manifest["segment_id"].tolist() == [1, 2]
    assert manifest["start_date"].tolist() == ["2021-01-01", "2021-01-08"]
    assert manifest["end_date"].tolist() == ["2021-01-07", "2021-01-20"]
    assert manifest["confidence"].tolist() == [1.0, 1.0]
    assert "annotator=buzhan" in manifest.loc[0, "visual_rationale"]
    assert "revision=15" in manifest.loc[0, "visual_rationale"]


def test_build_release_manifest_rejects_changed_revision():
    with pytest.raises(ValueError, match="revision changed"):
        build_release_manifest(
            _annotation_set(revision=16),
            start_date=pd.Timestamp("2021-01-01", tz="UTC"),
            expected_revision=15,
        )


def test_build_release_manifest_can_fill_a_bounded_gap_from_previous_state():
    annotation_set = _annotation_set()
    annotation_set["segments"][0]["end_date"] = "2021-01-06"

    manifest = build_release_manifest(
        annotation_set,
        start_date="2021-01-01",
        expected_revision=15,
        gap_policy="extend_previous",
        max_gap_days=1,
    )

    assert manifest.loc[0, "end_date"] == "2021-01-07"
    assert "EXTEND_PREVIOUS_1D_GAP" in manifest.loc[0, "visual_rationale"]


def test_build_release_manifest_rejects_gap_above_release_limit():
    annotation_set = _annotation_set()
    annotation_set["segments"][0]["end_date"] = "2021-01-05"

    with pytest.raises(ValueError, match="not contiguous"):
        build_release_manifest(
            annotation_set,
            start_date="2021-01-01",
            expected_revision=15,
            gap_policy="extend_previous",
            max_gap_days=1,
        )
