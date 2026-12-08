from __future__ import annotations

import json
import logging
import time as clock
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from ..calculation.binance import download_spot_daily_klines
from ..calculation.config import RegimeConfig
from ..calculation.engine import IncrementalUpdateError, KlineRegimeEngine
from ..calculation.io import load_daily_bars
from ..calculation.models import IncrementalState, RegimeResult
from ..storage.config import PostgresSettings
from ..storage.postgres import (
    build_regime_records,
    connect_postgres,
    insert_missing_regime_records,
    upsert_regime_records,
)

LOGGER = logging.getLogger(__name__)


class SourceFreshnessError(RuntimeError):
    """Raised when the source has not supplied the latest closed UTC daily bar yet."""


@dataclass(frozen=True)
class SyncScheduleSettings:
    timezone: str = "Asia/Shanghai"
    daily_time: str = "08:10"
    run_on_start: bool = False
    retry_seconds: int = 300
    freshness_retry_seconds: int = 5

    def validate(self) -> None:
        try:
            ZoneInfo(self.timezone)
            _parse_daily_time(self.daily_time)
        except (ValueError, KeyError) as exc:
            raise ValueError("invalid sync schedule configuration") from exc
        if self.retry_seconds < 30:
            raise ValueError("sync.retry_seconds must be at least 30")
        if self.freshness_retry_seconds < 1:
            raise ValueError("sync.freshness_retry_seconds must be at least 1")


def load_sync_schedule(path: str | Path) -> SyncScheduleSettings:
    source = Path(path)
    with source.open("rb") as handle:
        raw = tomllib.load(handle)
    section = raw.get("schedule")
    if not isinstance(section, dict):
        raise ValueError("sync config must contain a [schedule] section")
    settings = SyncScheduleSettings(
        timezone=str(section.get("timezone", "Asia/Shanghai")),
        daily_time=str(section.get("daily_time", "08:10")),
        run_on_start=bool(section.get("run_on_start", False)),
        retry_seconds=int(section.get("retry_seconds", 300)),
        freshness_retry_seconds=int(section.get("freshness_retry_seconds", 5)),
    )
    settings.validate()
    return settings


class RegimeSyncRunner:
    """Download, calculate, and persist V2 BTC daily regimes without the annotation UI."""

    def __init__(
        self,
        *,
        runtime_dir: str | Path,
        config: RegimeConfig,
        database: PostgresSettings,
        downloader: Callable[..., pd.DataFrame] = download_spot_daily_klines,
        connection_factory: Callable[[PostgresSettings], Any] = connect_postgres,
        now_factory: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.runtime_dir = Path(runtime_dir)
        self.config = config
        self.database = database
        self.engine = KlineRegimeEngine(config)
        self.downloader = downloader
        self.connection_factory = connection_factory
        self.now_factory = now_factory
        self.data_path = self.runtime_dir / "data" / "BTCUSDT_1d_binance_spot.csv"
        self.state_path = self.runtime_dir / "outputs" / "calculation_state.json"
        self.latest_path = self.runtime_dir / "outputs" / "latest.json"
        self.status_path = self.runtime_dir / "outputs" / "sync_status.json"

    def sync_once(self) -> dict[str, Any]:
        """Run one idempotent sync cycle and persist state only after database commit."""
        started_at = _utc_text(self.now_factory())
        try:
            bars = self._download_merged_bars()
            self._assert_latest_closed_bar_is_fresh(bars)
            results, state, calculation_mode, processed_new_bar = self._calculate(bars)
            written = self._write_database(bars, results, calculation_mode)
            _atomic_csv(bars, self.data_path)
            _atomic_text(
                json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n", self.state_path
            )
            _atomic_text(
                json.dumps(state.latest_result.to_dict(), ensure_ascii=False, indent=2) + "\n",
                self.latest_path,
            )
            payload = {
                "status": "ok",
                "started_at": started_at,
                "finished_at": _utc_text(self.now_factory()),
                "calculation_mode": calculation_mode,
                "processed_new_bar": processed_new_bar,
                "written_rows": written,
                "source_rows": len(bars),
                "source_last_date": _date_text(bars["timestamp"].iloc[-1]),
                "latest": state.latest_result.to_dict(),
            }
            _atomic_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", self.status_path)
            return payload
        except Exception as exc:
            payload = {
                "status": "error",
                "started_at": started_at,
                "finished_at": _utc_text(self.now_factory()),
                "error": str(exc),
            }
            _atomic_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", self.status_path)
            raise

    def recompute_history(self) -> dict[str, Any]:
        """Explicitly rebuild and replace the V2 history after an approved model upgrade."""
        started_at = _utc_text(self.now_factory())
        try:
            bars = self._download_full_history()
            self._assert_latest_closed_bar_is_fresh(bars)
            all_results, state = self.engine.bootstrap_incremental(
                bars,
                symbol=self.config.data.symbol,
                market=self.config.data.market,
                source=self.config.data.source,
            )
            results = self._output_results(all_results)
            written = self._write_database(
                bars,
                results,
                "manual_recompute",
                replace_existing=True,
            )
            _atomic_csv(bars, self.data_path)
            _atomic_text(
                json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n", self.state_path
            )
            _atomic_text(
                json.dumps(state.latest_result.to_dict(), ensure_ascii=False, indent=2) + "\n",
                self.latest_path,
            )
            payload = {
                "status": "ok",
                "started_at": started_at,
                "finished_at": _utc_text(self.now_factory()),
                "calculation_mode": "manual_recompute",
                "processed_new_bar": True,
                "written_rows": written,
                "source_rows": len(bars),
                "source_last_date": _date_text(bars["timestamp"].iloc[-1]),
                "latest": state.latest_result.to_dict(),
            }
            _atomic_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", self.status_path)
            return payload
        except Exception as exc:
            payload = {
                "status": "error",
                "started_at": started_at,
                "finished_at": _utc_text(self.now_factory()),
                "error": str(exc),
            }
            _atomic_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", self.status_path)
            raise

    def _download_merged_bars(self) -> pd.DataFrame:
        if not self.data_path.exists():
            return self._download_full_history()
        existing = load_daily_bars(self.data_path, input_frequency="1d")
        last_cached = pd.Timestamp(existing["timestamp"].iloc[-1]).tz_convert("UTC")
        last_closed = pd.Timestamp(self.now_factory()).tz_convert("UTC").normalize() - pd.Timedelta(
            days=1
        )
        if last_cached >= last_closed:
            return existing

        start = (last_cached + pd.Timedelta(days=1)).date().isoformat()
        refreshed = self.downloader(
            symbol=self.config.data.symbol,
            start=start,
            end=last_closed.isoformat(),
        )
        new_bars = refreshed.loc[
            pd.to_datetime(refreshed["timestamp"], utc=True) > last_cached
        ].copy()
        return pd.concat([existing, new_bars], ignore_index=True).reset_index(drop=True)

    def _download_full_history(self) -> pd.DataFrame:
        warmup_start = (
            pd.Timestamp(self.config.data.default_start_date)
            - pd.Timedelta(days=self.config.data.recommended_bars)
        ).date()
        return self.downloader(symbol=self.config.data.symbol, start=warmup_start.isoformat())

    def _assert_latest_closed_bar_is_fresh(self, bars: pd.DataFrame) -> None:
        latest = _utc_day(bars["timestamp"].iloc[-1])
        expected = _utc_day(self.now_factory()) - pd.Timedelta(days=1)
        if latest < expected:
            raise SourceFreshnessError(
                "source daily K-line is stale: "
                f"latest={latest.date().isoformat()}, expected={expected.date().isoformat()}"
            )

    def _calculate(
        self, bars: pd.DataFrame
    ) -> tuple[list[RegimeResult], IncrementalState, str, bool]:
        state = _load_incremental_state(self.state_path)
        if state is None:
            results, rebuilt = self.engine.bootstrap_incremental(
                bars,
                symbol=self.config.data.symbol,
                market=self.config.data.market,
                source=self.config.data.source,
            )
            return self._output_results(results), rebuilt, "historical_backfill", True
        try:
            timestamps = pd.to_datetime(bars["timestamp"], utc=True)
            state_time = pd.Timestamp(state.as_of_time)
            new_times = timestamps.loc[timestamps > state_time].drop_duplicates().tolist()
            if not new_times:
                update = self.engine.classify_incremental(
                    bars,
                    state,
                    symbol=self.config.data.symbol,
                    market=self.config.data.market,
                    source=self.config.data.source,
                )
                return [], update.state, "unchanged", False

            next_state = state
            results: list[RegimeResult] = []
            for as_of_time in new_times:
                incremental_bars = bars.loc[timestamps <= as_of_time]
                update = self.engine.classify_incremental(
                    incremental_bars,
                    next_state,
                    symbol=self.config.data.symbol,
                    market=self.config.data.market,
                    source=self.config.data.source,
                )
                if not update.processed_new_bar:
                    raise IncrementalUpdateError("incremental input did not advance the state")
                results.append(update.result)
                next_state = update.state
        except IncrementalUpdateError as exc:
            raise IncrementalUpdateError(
                "automatic historical rebuild is disabled; resolve the state issue and run an "
                f"explicit manual backfill if required: {exc}"
            ) from exc
        return results, next_state, "daily_incremental", True

    def _output_results(self, results: list[RegimeResult]) -> list[RegimeResult]:
        start = pd.Timestamp(self.config.data.default_start_date, tz="UTC")
        return [result for result in results if pd.Timestamp(result.as_of_time) >= start]

    def _write_database(
        self,
        bars: pd.DataFrame,
        results: list[RegimeResult],
        calculation_mode: str,
        *,
        replace_existing: bool = False,
    ) -> int:
        if not results:
            return 0
        records = build_regime_records(
            bars,
            results,
            self.config,
            calculation_mode=calculation_mode,
        )
        connection = self.connection_factory(self.database)
        try:
            write = upsert_regime_records if replace_existing else insert_missing_regime_records
            written = write(connection, records)
            connection.commit()
            return written
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()


def run_sync_scheduler(runner: RegimeSyncRunner, schedule: SyncScheduleSettings) -> None:
    """Run the independent sync process at the configured Beijing-time schedule."""
    schedule.validate()
    if schedule.run_on_start:
        _run_with_retry(runner, schedule.retry_seconds)
    while True:
        next_run = next_schedule_time(schedule)
        delay = max((next_run - datetime.now(next_run.tzinfo)).total_seconds(), 1.0)
        LOGGER.info("next BTC regime sync scheduled for %s", next_run.isoformat())
        clock.sleep(delay)
        _run_with_retry(runner, schedule.retry_seconds)


def next_schedule_time(schedule: SyncScheduleSettings, *, now: datetime | None = None) -> datetime:
    timezone = ZoneInfo(schedule.timezone)
    current = (now or datetime.now(timezone)).astimezone(timezone)
    daily_time = _parse_daily_time(schedule.daily_time)
    candidate = datetime.combine(current.date(), daily_time, tzinfo=timezone)
    return candidate if candidate > current else candidate + timedelta(days=1)


def _run_with_retry(runner: RegimeSyncRunner, retry_seconds: int) -> None:
    while True:
        try:
            result = runner.sync_once()
            LOGGER.info(
                "BTC regime sync completed: mode=%s rows=%s latest=%s",
                result["calculation_mode"],
                result["written_rows"],
                result["source_last_date"],
            )
            return
        except IncrementalUpdateError:
            LOGGER.exception(
                "BTC regime incremental sync blocked; no historical records were modified"
            )
            return
        except Exception:
            LOGGER.exception("BTC regime sync failed; retrying in %s seconds", retry_seconds)
            clock.sleep(retry_seconds)


def _parse_daily_time(value: str) -> time:
    try:
        hour, minute = (int(item) for item in value.split(":"))
        return time(hour=hour, minute=minute)
    except (TypeError, ValueError) as exc:
        raise ValueError("schedule.daily_time must use HH:MM, for example 08:10") from exc


def _load_incremental_state(path: Path) -> IncrementalState | None:
    if not path.exists():
        return None
    try:
        return IncrementalState.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        LOGGER.warning("ignoring invalid incremental state at %s: %s", path, exc)
        return None


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    temporary.replace(path)


def _atomic_text(content: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _utc_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _date_text(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def _utc_day(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    timestamp = (
        timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    )
    return timestamp.normalize()
