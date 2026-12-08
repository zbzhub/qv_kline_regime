from pathlib import Path

import pandas as pd
import pytest

from btc_kline_regime.manual_v6 import build_manual_history, load_manual_segments


def _bars() -> pd.DataFrame:
    close = [100.0, 104.0, 108.0, 106.0, 102.0, 99.0]
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-01", periods=6, tz="UTC"),
            "open": close,
            "high": [value * 1.02 for value in close],
            "low": [value * 0.98 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )


def _write_manifest(path: Path, *, second_start: str = "2021-01-04") -> None:
    path.write_text(
        "segment_id,start_date,end_date,state,confidence,visual_rationale\n"
        "1,2021-01-01,2021-01-03,UNILATERAL_UP,0.95,manual up\n"
        f"2,{second_start},2021-01-06,CHOPPY_DOWN,0.88,manual down\n",
        encoding="utf-8",
    )


def test_v6_materializes_only_human_authored_segments(tmp_path):
    manifest = tmp_path / "segments.csv"
    _write_manifest(manifest)
    segments, digest = load_manual_segments(manifest)

    run = build_manual_history(_bars(), segments, manifest_digest=digest)

    assert len(run.daily_results) == 6
    assert [result.stable_state.value for result in run.daily_results] == [
        "UNILATERAL_UP",
        "UNILATERAL_UP",
        "UNILATERAL_UP",
        "CHOPPY_DOWN",
        "CHOPPY_DOWN",
        "CHOPPY_DOWN",
    ]
    assert run.daily_results[3].state_changed
    assert run.daily_results[0].features.trend_score == 0.0
    assert run.daily_results[0].features.adx_14 == 0.0
    assert "NO_CLASSIFIER_OR_INDICATORS" in run.daily_results[0].reason_codes
    assert run.daily_results[0].calculation_version == "v6.0.0"


def test_v6_manifest_rejects_date_gaps(tmp_path):
    manifest = tmp_path / "segments.csv"
    _write_manifest(manifest, second_start="2021-01-05")

    with pytest.raises(ValueError, match="not contiguous"):
        load_manual_segments(manifest)


def test_published_v6_manifest_is_complete_and_uses_all_six_states():
    manifest = Path("manual_labels/v6_manual_segments_2021.csv")
    if not manifest.is_file():
        pytest.skip("requires the separately supplied V6 release manifest")
    segments, digest = load_manual_segments(manifest)

    assert len(segments) == 82
    assert segments["start_date"].iloc[0].date().isoformat() == "2021-01-01"
    assert segments["end_date"].iloc[-1].date().isoformat() == "2026-08-06"
    assert set(segments["state"]) == {
        "UNILATERAL_UP",
        "CHOPPY_UP",
        "NARROW_RANGE",
        "WIDE_RANGE",
        "UNILATERAL_DOWN",
        "CHOPPY_DOWN",
    }
    assert len(digest) == 64
