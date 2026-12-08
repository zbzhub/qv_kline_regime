from pathlib import Path

import pandas as pd
import pytest

from btc_kline_regime.cli import build_parser
from btc_kline_regime.manual_v7 import (
    audit_v7_segments,
    build_manual_history,
    flagged_segments,
    load_manual_segments,
)


def test_v7_cli_defaults_to_the_2016_release_manifest():
    parser = build_parser()
    manual = parser.parse_args(
        [
            "v7-manual",
            "--input",
            "bars.csv",
            "--output",
            "daily.csv",
            "--segments-output",
            "segments.csv",
        ]
    )
    audit = parser.parse_args(["v7-audit", "--input", "bars.csv", "--output", "audit.csv"])

    assert manual.segments == "manual_labels/v7_manual_segments_2016.csv"
    assert audit.segments == "manual_labels/v7_manual_segments_2016.csv"


def _bars() -> pd.DataFrame:
    close = [100.0, 98.0, 96.0, 93.0, 91.0, 94.0, 92.0, 89.0, 87.0, 84.0]
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2016-01-01", periods=len(close), tz="UTC"),
            "open": close,
            "high": [value * 1.02 for value in close],
            "low": [value * 0.98 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )


def test_v7_materializes_versioned_human_visual_results(tmp_path: Path):
    manifest = tmp_path / "segments.csv"
    manifest.write_text(
        "segment_id,start_date,end_date,state,confidence,visual_rationale\n"
        "1,2016-01-01,2016-01-05,UNILATERAL_DOWN,0.95,large visual decline\n"
        "2,2016-01-06,2016-01-10,CHOPPY_DOWN,0.88,decline with rebound\n",
        encoding="utf-8",
    )
    segments, digest = load_manual_segments(manifest)

    run = build_manual_history(_bars(), segments, manifest_digest=digest)
    daily = run.daily_frame()
    segment_frame = run.segment_frame()

    assert len(run.daily_results) == 10
    assert run.model_algorithm == "v7"
    assert run.daily_results[0].calculation_version == "v7.7.0"
    assert run.daily_results[0].transition_rule == "HUMAN_VISUAL_SEGMENT_V7"
    assert run.daily_results[0].data_validation_version == "v7_manual_visual_v7"
    assert set(daily["model_algorithm"]) == {"v7"}
    assert set(segment_frame["calculation_version"]) == {"v7.7.0"}


def test_v7_rejects_manual_segment_under_five_days(tmp_path: Path):
    manifest = tmp_path / "segments.csv"
    manifest.write_text(
        "segment_id,start_date,end_date,state,confidence,visual_rationale\n"
        "1,2016-01-01,2016-01-04,WIDE_RANGE,0.90,too short\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="at least 5 days"):
        load_manual_segments(manifest)


def test_published_v7_manifest_applies_consistency_review_rules():
    manifest = Path("manual_labels/v7_manual_segments_2016.csv")
    if not manifest.is_file():
        pytest.skip("requires the separately supplied V7 release manifest")
    segments, digest = load_manual_segments(manifest)

    assert len(segments) == 108
    assert segments["start_date"].iloc[0].date().isoformat() == "2016-01-01"
    assert segments["end_date"].iloc[-1].date().isoformat() == "2026-08-07"
    assert set(segments["state"]) == {
        "UNILATERAL_UP",
        "CHOPPY_UP",
        "NARROW_RANGE",
        "WIDE_RANGE",
        "UNILATERAL_DOWN",
        "CHOPPY_DOWN",
    }
    assert len(digest) == 64
    durations = (segments["end_date"] - segments["start_date"]).dt.days + 1
    assert durations.min() >= 5

    labels = segments.set_index("start_date")["state"]
    assert labels.loc[pd.Timestamp("2016-01-01", tz="UTC")] == "WIDE_RANGE"
    assert labels.loc[pd.Timestamp("2016-05-20", tz="UTC")] == "UNILATERAL_UP"
    assert labels.loc[pd.Timestamp("2017-09-15", tz="UTC")] == "UNILATERAL_UP"
    assert labels.loc[pd.Timestamp("2018-09-26", tz="UTC")] == "NARROW_RANGE"
    assert labels.loc[pd.Timestamp("2019-04-02", tz="UTC")] == "UNILATERAL_UP"
    assert labels.loc[pd.Timestamp("2020-02-15", tz="UTC")] == "UNILATERAL_DOWN"
    assert labels.loc[pd.Timestamp("2021-01-09", tz="UTC")] == "WIDE_RANGE"
    assert labels.loc[pd.Timestamp("2021-03-01", tz="UTC")] == "CHOPPY_UP"
    assert labels.loc[pd.Timestamp("2021-09-07", tz="UTC")] == "WIDE_RANGE"
    assert labels.loc[pd.Timestamp("2022-01-01", tz="UTC")] == "CHOPPY_DOWN"
    assert labels.loc[pd.Timestamp("2022-03-29", tz="UTC")] == "UNILATERAL_DOWN"
    assert labels.loc[pd.Timestamp("2022-11-06", tz="UTC")] == "CHOPPY_DOWN"
    assert labels.loc[pd.Timestamp("2023-01-09", tz="UTC")] == "CHOPPY_UP"
    assert labels.loc[pd.Timestamp("2023-04-15", tz="UTC")] == "WIDE_RANGE"
    assert labels.loc[pd.Timestamp("2023-06-19", tz="UTC")] == "CHOPPY_UP"
    assert labels.loc[pd.Timestamp("2023-06-24", tz="UTC")] == "NARROW_RANGE"
    assert labels.loc[pd.Timestamp("2024-05-22", tz="UTC")] == "NARROW_RANGE"
    assert labels.loc[pd.Timestamp("2024-06-06", tz="UTC")] == "CHOPPY_DOWN"
    assert labels.loc[pd.Timestamp("2024-07-29", tz="UTC")] == "CHOPPY_DOWN"
    assert labels.loc[pd.Timestamp("2024-09-07", tz="UTC")] == "CHOPPY_UP"
    assert pd.Timestamp("2024-10-30", tz="UTC") not in labels.index
    assert pd.Timestamp("2024-11-06", tz="UTC") not in labels.index
    assert labels.loc[pd.Timestamp("2025-05-14", tz="UTC")] == "NARROW_RANGE"
    assert labels.loc[pd.Timestamp("2025-01-01", tz="UTC")] == "WIDE_RANGE"
    assert labels.loc[pd.Timestamp("2025-07-10", tz="UTC")] == "CHOPPY_UP"
    assert labels.loc[pd.Timestamp("2025-07-15", tz="UTC")] == "NARROW_RANGE"
    assert labels.loc[pd.Timestamp("2025-10-07", tz="UTC")] == "UNILATERAL_DOWN"
    assert labels.loc[pd.Timestamp("2026-02-06", tz="UTC")] == "WIDE_RANGE"
    assert labels.loc[pd.Timestamp("2026-04-03", tz="UTC")] == "CHOPPY_UP"
    assert labels.loc[pd.Timestamp("2026-07-01", tz="UTC")] == "CHOPPY_UP"
    assert labels.loc[pd.Timestamp("2026-07-07", tz="UTC")] == "NARROW_RANGE"


def test_published_v7_unilateral_amplitude_meets_strong_trend_floor():
    bars_path = Path("outputs/BTCUSD_1d_composite_2015_latest.csv")
    manifest = Path("manual_labels/v7_manual_segments_2016.csv")
    if not bars_path.is_file() or not manifest.is_file():
        pytest.skip("requires the separately supplied V7 release manifest and composite bars")
    bars = pd.read_csv(bars_path)
    segments, _ = load_manual_segments(manifest)

    audit = audit_v7_segments(bars, segments)
    unilateral = audit[audit["state"].str.startswith("UNILATERAL_")]

    assert unilateral["directional_excursion"].min() >= 0.45
    assert flagged_segments(audit).empty


def test_v7_audit_flags_countertrend_and_width_inconsistency():
    timestamps = pd.date_range("2020-12-31", periods=25, tz="UTC")
    close = [100.0, 80.0, 98.0, 90.0, 70.0, *([70.0, 70.5] * 10)]
    bars = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": close,
            "high": [value * 1.01 for value in close],
            "low": [value * 0.99 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )
    segments = pd.DataFrame(
        [
            {
                "segment_id": 1,
                "start_date": pd.Timestamp("2021-01-01", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-04", tz="UTC"),
                "state": "CHOPPY_DOWN",
                "confidence": 0.8,
                "visual_rationale": "down with sharp recovery",
            },
            {
                "segment_id": 2,
                "start_date": pd.Timestamp("2021-01-05", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-24", tz="UTC"),
                "state": "WIDE_RANGE",
                "confidence": 0.8,
                "visual_rationale": "range review",
            },
        ]
    )

    audit = audit_v7_segments(bars, segments)
    candidates = flagged_segments(audit)

    assert "CHOPPY_STRONG_COUNTERTREND" in audit.loc[0, "review_flags"]
    assert "WIDE_TOO_NARROW" in audit.loc[1, "review_flags"]
    assert "RANGE_TOO_FEW_SWINGS" in audit.loc[1, "review_flags"]
    assert set(candidates["segment_id"]) == {1, 2}
    assert candidates["review_score"].is_monotonic_decreasing


def test_v7_audit_rejects_visually_salient_segment_under_five_days():
    close = [100.0, 135.0, 155.0]
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-12-31", periods=3, tz="UTC"),
            "open": close,
            "high": [value * 1.01 for value in close],
            "low": [value * 0.99 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )
    segments = pd.DataFrame(
        [
            {
                "segment_id": 1,
                "start_date": pd.Timestamp("2021-01-01", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-02", tz="UTC"),
                "state": "UNILATERAL_UP",
                "confidence": 0.9,
                "visual_rationale": "two-day high-efficiency impulse",
            }
        ]
    )

    audit = audit_v7_segments(bars, segments)

    assert "SEGMENT_TOO_SHORT" in audit.loc[0, "review_flags"]


def test_v7_audit_accepts_five_day_visually_salient_impulse():
    close = [100.0, 110.0, 120.0, 132.0, 145.0, 155.0]
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-12-31", periods=6, tz="UTC"),
            "open": close,
            "high": [value * 1.01 for value in close],
            "low": [value * 0.99 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )
    segments = pd.DataFrame(
        [
            {
                "segment_id": 1,
                "start_date": pd.Timestamp("2021-01-01", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-05", tz="UTC"),
                "state": "UNILATERAL_UP",
                "confidence": 0.9,
                "visual_rationale": "five-day high-efficiency impulse",
            }
        ]
    )

    audit = audit_v7_segments(bars, segments)

    assert audit.loc[0, "review_flags"] == ""


def test_v7_audit_flags_short_segment_between_matching_long_regimes():
    close = [100.0]
    close.extend(100.0 + 0.5 * day for day in range(1, 15))
    close.extend([107.2, 106.9, 107.3, 107.0, 107.4, 107.1, 107.2])
    close.extend(107.2 + 0.5 * day for day in range(1, 15))
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-12-31", periods=len(close), tz="UTC"),
            "open": close,
            "high": [value * 1.01 for value in close],
            "low": [value * 0.99 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )
    segments = pd.DataFrame(
        [
            {
                "segment_id": 1,
                "start_date": pd.Timestamp("2021-01-01", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-14", tz="UTC"),
                "state": "CHOPPY_UP",
                "confidence": 0.9,
                "visual_rationale": "long rise before pause",
            },
            {
                "segment_id": 2,
                "start_date": pd.Timestamp("2021-01-15", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-21", tz="UTC"),
                "state": "NARROW_RANGE",
                "confidence": 0.9,
                "visual_rationale": "brief pause",
            },
            {
                "segment_id": 3,
                "start_date": pd.Timestamp("2021-01-22", tz="UTC"),
                "end_date": pd.Timestamp("2021-02-04", tz="UTC"),
                "state": "CHOPPY_UP",
                "confidence": 0.9,
                "visual_rationale": "long rise after pause",
            },
        ]
    )

    audit = audit_v7_segments(bars, segments)

    assert "SHORT_SANDWICH_SEGMENT" in audit.loc[1, "review_flags"]


def test_v7_audit_keeps_structural_bridge_between_matching_ranges():
    close = [100.0]
    close.extend([100.0, 101.0] * 7)
    close.extend([104.0, 107.0, 110.0, 113.0, 116.0])
    close.extend([116.0, 117.0] * 7)
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-12-31", periods=len(close), tz="UTC"),
            "open": close,
            "high": [value * 1.01 for value in close],
            "low": [value * 0.99 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )
    segments = pd.DataFrame(
        [
            {
                "segment_id": 1,
                "start_date": pd.Timestamp("2021-01-01", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-14", tz="UTC"),
                "state": "NARROW_RANGE",
                "confidence": 0.9,
                "visual_rationale": "lower platform",
            },
            {
                "segment_id": 2,
                "start_date": pd.Timestamp("2021-01-15", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-19", tz="UTC"),
                "state": "CHOPPY_UP",
                "confidence": 0.9,
                "visual_rationale": "structural level shift",
            },
            {
                "segment_id": 3,
                "start_date": pd.Timestamp("2021-01-20", tz="UTC"),
                "end_date": pd.Timestamp("2021-02-02", tz="UTC"),
                "state": "NARROW_RANGE",
                "confidence": 0.9,
                "visual_rationale": "higher platform",
            },
        ]
    )

    audit = audit_v7_segments(bars, segments)

    assert "SHORT_SANDWICH_SEGMENT" not in audit.loc[1, "review_flags"]


def test_v7_audit_flags_unilateral_amplitude_below_wide_range_band():
    close = [100.0, 108.0, 116.0]
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-12-31", periods=3, tz="UTC"),
            "open": close,
            "high": [value * 1.01 for value in close],
            "low": [value * 0.99 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )
    segments = pd.DataFrame(
        [
            {
                "segment_id": 1,
                "start_date": pd.Timestamp("2021-01-01", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-02", tz="UTC"),
                "state": "UNILATERAL_UP",
                "confidence": 0.9,
                "visual_rationale": "low-amplitude directional move",
            }
        ]
    )

    audit = audit_v7_segments(bars, segments)

    assert "UNILATERAL_AMPLITUDE_TOO_SMALL" in audit.loc[0, "review_flags"]


def test_v7_audit_accepts_dominant_choppy_trend_with_many_swings():
    close = [100.0, 110.0, 102.0, 118.0, 106.0, 124.0, 112.0, 130.0, 128.0, 131.0, 130.0]
    bars = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-12-31", periods=11, tz="UTC"),
            "open": close,
            "high": [value * 1.01 for value in close],
            "low": [value * 0.99 for value in close],
            "close": close,
            "volume": 1000.0,
            "is_closed": True,
        }
    )
    segments = pd.DataFrame(
        [
            {
                "segment_id": 1,
                "start_date": pd.Timestamp("2021-01-01", tz="UTC"),
                "end_date": pd.Timestamp("2021-01-10", tz="UTC"),
                "state": "CHOPPY_UP",
                "confidence": 0.9,
                "visual_rationale": "large net rise with repeated pullbacks",
            }
        ]
    )

    audit = audit_v7_segments(bars, segments)

    assert audit.loc[0, "countertrend_move"] >= 0.08
    assert audit.loc[0, "swing_legs_5pct"] >= 5
    assert audit.loc[0, "review_flags"] == ""
