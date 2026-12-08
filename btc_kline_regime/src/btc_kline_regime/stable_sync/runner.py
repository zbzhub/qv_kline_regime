from __future__ import annotations

import json
import logging
import time as clock
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..calculation.binance import download_spot_daily_klines
from ..storage.config import PostgresSettings
from ..storage.postgres import connect_postgres
from ..storage.stable import (
    apply_stable_schema_migration,
    insert_missing_stable_bars,
    stable_sync_start_date,
)
from ..sync_service.runner import (
    SourceFreshnessError,
    SyncScheduleSettings,
    next_schedule_time,
)

LOGGER = logging.getLogger(__name__)


class StableKlineSyncRunner:
    """Insert missing closed BTC daily K-lines without assigning or changing labels."""

    def __init__(
        self,
        *,
        runtime_dir: str | Path,
        database: PostgresSettings,
        default_start: date = date(2021, 1, 1),
        downloader: Callable[..., pd.DataFrame] = download_spot_daily_klines,
        connection_factory: Callable[[PostgresSettings], Any] = connect_postgres,
        schema_applier: Callable[[Any], None] = apply_stable_schema_migration,
        start_date_loader: Callable[..., date] = stable_sync_start_date,
        bar_writer: Callable[[Any, pd.DataFrame], int] = insert_missing_stable_bars,
        now_factory: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.runtime_dir = Path(runtime_dir)
        self.database = database
        self.default_start = default_start
        self.downloader = downloader
        self.connection_factory = connection_factory
        self.schema_applier = schema_applier
        self.start_date_loader = start_date_loader
        self.bar_writer = bar_writer
        self.now_factory = now_factory
        self.status_path = self.runtime_dir / "sync_status.json"

    def sync_once(self) -> dict[str, Any]:
        started_at = _utc_text(self.now_factory())
        connection = self.connection_factory(self.database)
        try:
            self.schema_applier(connection)
            sync_start = self.start_date_loader(connection, default_start=self.default_start)
            expected_date = _last_closed_date(self.now_factory())
            if sync_start > expected_date:
                connection.commit()
                payload = {
                    "status": "ok",
                    "started_at": started_at,
                    "finished_at": _utc_text(self.now_factory()),
                    "calculation_mode": "unchanged",
                    "written_rows": 0,
                    "requested_start_date": sync_start.isoformat(),
                    "source_last_date": expected_date.isoformat(),
                    "labels_assigned": 0,
                }
                _write_status(self.status_path, payload)
                return payload

            downloaded = self.downloader(
                symbol="BTCUSDT",
                start=sync_start.isoformat(),
                end=expected_date.isoformat(),
            )
            timestamps = pd.to_datetime(downloaded["timestamp"], utc=True, errors="raise")
            selected = downloaded.loc[
                (timestamps.dt.date >= sync_start) & (timestamps.dt.date <= expected_date)
            ].copy()
            if selected.empty:
                raise SourceFreshnessError("Binance returned no missing closed BTC daily K-lines")
            source_last_date = pd.Timestamp(selected["timestamp"].iloc[-1]).date()
            if source_last_date < expected_date:
                raise SourceFreshnessError(
                    "source daily K-line is stale: "
                    f"latest={source_last_date.isoformat()}, "
                    f"expected={expected_date.isoformat()}"
                )
            written_rows = self.bar_writer(connection, selected)
            connection.commit()
            payload = {
                "status": "ok",
                "started_at": started_at,
                "finished_at": _utc_text(self.now_factory()),
                "calculation_mode": "stable_kline_incremental",
                "written_rows": written_rows,
                "requested_start_date": sync_start.isoformat(),
                "source_last_date": source_last_date.isoformat(),
                "labels_assigned": 0,
            }
            _write_status(self.status_path, payload)
            return payload
        except Exception as exc:
            connection.rollback()
            payload = {
                "status": "error",
                "started_at": started_at,
                "finished_at": _utc_text(self.now_factory()),
                "error": str(exc),
            }
            _write_status(self.status_path, payload)
            raise
        finally:
            connection.close()


def run_stable_sync_scheduler(
    runner: StableKlineSyncRunner, schedule: SyncScheduleSettings
) -> None:
    schedule.validate()
    if schedule.run_on_start:
        _run_with_retry(runner, schedule.retry_seconds)
    while True:
        next_run = next_schedule_time(schedule)
        delay = max((next_run - datetime.now(next_run.tzinfo)).total_seconds(), 1.0)
        LOGGER.info("next stable BTC K-line sync scheduled for %s", next_run.isoformat())
        clock.sleep(delay)
        _run_with_retry(runner, schedule.retry_seconds)


def _run_with_retry(runner: StableKlineSyncRunner, retry_seconds: int) -> None:
    while True:
        try:
            result = runner.sync_once()
            LOGGER.info(
                "stable BTC K-line sync completed: rows=%s latest=%s",
                result["written_rows"],
                result["source_last_date"],
            )
            return
        except Exception:
            LOGGER.exception("stable BTC K-line sync failed; retrying in %s seconds", retry_seconds)
            clock.sleep(retry_seconds)


def _last_closed_date(now: datetime) -> date:
    timestamp = pd.Timestamp(now)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return (timestamp.normalize() - pd.Timedelta(days=1)).date()


def _utc_text(value: datetime) -> str:
    timestamp = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
