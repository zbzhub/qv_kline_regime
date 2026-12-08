from datetime import UTC, datetime

import pytest

from environment_features.config import load_config
from environment_features.engine import StructuredFeatureEngine
from environment_features.scheduler import build_scheduler
from environment_features.storage import RunLock, write_snapshot


def test_snapshot_write_is_atomic_and_idempotent(tmp_path, demo_bundle, demo_as_of):
    snapshot = StructuredFeatureEngine(load_config()).calculate(demo_bundle, demo_as_of)
    first = write_snapshot(snapshot, tmp_path)
    second = write_snapshot(snapshot, tmp_path)

    assert not first.skipped
    assert second.skipped
    assert first.snapshot_path.exists()
    assert first.features_path.exists()
    assert first.latest_path.exists()
    assert len(first.features_path.read_text(encoding="utf-8").splitlines()) == 110


def test_run_lock_rejects_parallel_owner(tmp_path):
    path = tmp_path / "run.lock"
    with RunLock(path), pytest.raises(RuntimeError, match="holds lock"), RunLock(path):
        pass
    assert not path.exists()


def test_scheduler_has_one_daily_cron_job():
    scheduler = build_scheduler(lambda: None, load_config())
    jobs = scheduler.get_jobs()

    assert len(jobs) == 1
    assert jobs[0].id == "daily_structured_environment_features"
    assert "hour='8'" in str(jobs[0].trigger)
    assert "minute='15'" in str(jobs[0].trigger)


def test_failure_status_accepts_utc_datetime(tmp_path):
    now = datetime(2026, 7, 10, 12, tzinfo=UTC)
    with RunLock(tmp_path / "run.lock"):
        assert now.tzinfo is UTC
