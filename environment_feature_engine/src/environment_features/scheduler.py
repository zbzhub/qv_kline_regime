from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from .adapters import load_data_bundle
from .config import FeatureConfig
from .engine import StructuredFeatureEngine
from .storage import (
    RunLock,
    RunLockedError,
    WriteResult,
    write_failure_status,
    write_snapshot,
)


def calculate_once(
    config: FeatureConfig,
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    as_of_time: datetime | None = None,
    force: bool = False,
) -> WriteResult:
    cutoff = as_of_time or datetime.now(UTC)
    output = Path(output_dir)
    lock_path = output / ".daily_run.lock"
    try:
        with RunLock(lock_path, stale_hours=config.schedule.lock_stale_hours):
            bundle = load_data_bundle(input_dir)
            snapshot = StructuredFeatureEngine(config).calculate(bundle, cutoff)
            return write_snapshot(snapshot, output, force=force)
    except RunLockedError:
        raise
    except Exception as exc:
        write_failure_status(output, cutoff, exc)
        raise


def build_scheduler(
    job: Callable[[], object],
    config: FeatureConfig,
    *,
    time_override: str | None = None,
    timezone_override: str | None = None,
) -> BlockingScheduler:
    clock = time_override or config.schedule.time
    hour, minute = (int(part) for part in clock.split(":"))
    timezone = ZoneInfo(timezone_override or config.schedule.timezone)
    scheduler = BlockingScheduler(timezone=timezone)
    scheduler.add_job(
        job,
        CronTrigger(hour=hour, minute=minute, timezone=timezone),
        id="daily_structured_environment_features",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
        misfire_grace_time=config.schedule.misfire_grace_seconds,
    )
    return scheduler


def run_scheduler(
    config: FeatureConfig,
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    time_override: str | None = None,
    timezone_override: str | None = None,
    run_now: bool = False,
) -> None:
    def job() -> WriteResult:
        return calculate_once(config, input_dir, output_dir)

    if run_now:
        job()
    scheduler = build_scheduler(
        job,
        config,
        time_override=time_override,
        timezone_override=timezone_override,
    )
    scheduler.start()
