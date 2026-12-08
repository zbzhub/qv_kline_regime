import runpy
from datetime import datetime
from pathlib import Path

import pytest

check_status = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_preview_sync_health.py")
)["check_status"]
SCHEDULE = {"timezone": "Asia/Shanghai", "daily_time": "08:30"}
PAYLOAD = {
    "status": "ok",
    "target_date": "2026-10-25",
    "finished_at": "2026-10-26T01:00:05Z",
}


@pytest.mark.parametrize("time_text", ["08:00:00", "08:29:59", "08:30:00", "10:29:59"])
def test_schedule_shift_does_not_report_stale_before_next_deadline(time_text):
    now = datetime.fromisoformat(f"2026-10-27T{time_text}+08:00")
    check_status(PAYLOAD, now=now, schedule=SCHEDULE)


def test_missing_next_target_is_unhealthy_after_grace_period():
    now = datetime.fromisoformat("2026-10-27T10:30:00+08:00")
    with pytest.raises(ValueError, match="stale"):
        check_status(PAYLOAD, now=now, schedule=SCHEDULE)


def test_new_target_passes_after_deadline():
    payload = dict(PAYLOAD, target_date="2026-10-26", finished_at="2026-10-27T06:30:05Z")
    check_status(
        payload, now=datetime.fromisoformat("2026-10-27T17:00:00+08:00"), schedule=SCHEDULE
    )


def test_legacy_max_age_check_is_preserved():
    with pytest.raises(ValueError, match="stale"):
        check_status(PAYLOAD, now=datetime.fromisoformat("2026-10-27T13:00:00+08:00"))


def test_error_status_is_never_healthy_during_grace():
    with pytest.raises(ValueError, match="successfully"):
        check_status(
            dict(PAYLOAD, status="error"),
            now=datetime.fromisoformat("2026-10-27T13:00:00+08:00"),
            schedule=SCHEDULE,
        )
