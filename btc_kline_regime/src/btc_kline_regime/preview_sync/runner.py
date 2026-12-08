from __future__ import annotations

import json
import logging
import time as clock
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from ..algorithms.v2_5 import PreviewKlineRegimeEngine
from ..algorithms.v2_5.storage import (
    apply_v25_schema_migration,
    build_v25_regime_record,
)
from ..calculation.binance import download_spot_hourly_klines
from ..calculation.config import RegimeConfig
from ..calculation.engine import KlineRegimeEngine
from ..calculation.models import IncrementalState
from ..storage.config import PostgresSettings
from ..storage.postgres import (
    connect_postgres,
    insert_missing_regime_records,
    upsert_regime_records,
)
from ..storage.stable import (
    fetch_stable_algorithm_label,
    fetch_stable_bars_frame,
    insert_stable_algorithm_label,
)
from ..sync_service.runner import SyncScheduleSettings, next_schedule_time
from .lark import LarkAlgorithmNotifier

LOGGER = logging.getLogger(__name__)


class PreviewSourceFreshnessError(RuntimeError):
    pass


class AlgorithmLabelConflictError(RuntimeError):
    pass


class PreviewRegimeSyncRunner:
    """Publish the previous closed UTC daily candle using the configured data cutoff."""

    def __init__(
        self,
        *,
        runtime_dir: str | Path,
        config: RegimeConfig,
        database: PostgresSettings,
        algorithm_column: str = "regime_algorithm_1",
        notifier: LarkAlgorithmNotifier | None = None,
        downloader: Callable[..., pd.DataFrame] = download_spot_hourly_klines,
        connection_factory: Callable[[PostgresSettings], Any] = connect_postgres,
        now_factory: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.runtime_dir = Path(runtime_dir)
        self.config = config
        self.database = database
        self.algorithm_column = algorithm_column
        self.notifier = notifier
        self.downloader = downloader
        self.connection_factory = connection_factory
        self.now_factory = now_factory
        self.engine = (
            PreviewKlineRegimeEngine(config)
            if config.preview.enabled else KlineRegimeEngine(config)
        )
        self._schema_ready = False
        self.hourly_path = self.runtime_dir / "data" / "BTCUSDT_1h_binance_spot.csv"
        self.status_path = self.runtime_dir / "outputs" / "preview_sync_status.json"
        self.state_path = self.runtime_dir / "outputs" / "closed_daily_state.json"
        self.notification_path = (
            self.runtime_dir / "outputs" / "preview_notification_state.json"
        )
        if algorithm_column not in {"regime_algorithm_1", "regime_algorithm_2"}:
            raise ValueError("algorithm_column must be regime_algorithm_1 or regime_algorithm_2")

    def sync_once(self, *, target_date: date | None = None) -> dict[str, Any]:
        now = self.now_factory().astimezone(ZoneInfo("Asia/Shanghai"))
        resolved_target_date = target_date or (now.date() - timedelta(days=1))
        started_at = datetime.now(UTC)
        connection = self.connection_factory(self.database)
        try:
            if pd.Timestamp(resolved_target_date, tz="UTC") + pd.Timedelta(days=1) > now:
                raise PreviewSourceFreshnessError("target daily candle has not closed")
            if not self._schema_ready:
                apply_v25_schema_migration(connection)
            daily = fetch_stable_bars_frame(connection, through_date=resolved_target_date)
            last_daily = pd.Timestamp(daily["timestamp"].iloc[-1]).date()
            if last_daily != resolved_target_date:
                raise PreviewSourceFreshnessError(
                    f"stable daily K-line ends at {last_daily}, expected {resolved_target_date}"
                )
            if self.config.preview.enabled:
                next_state = None
                hourly = self._download_merged_hourly(now.astimezone(UTC), resolved_target_date)
                result = self.engine.classify_latest(
                    daily, hourly, source="binance_spot_1d_plus_preview11h",
                )
            else:
                hourly = pd.DataFrame()
                result, next_state = self._calculate_closed_daily(daily)
            result_date = result.as_of_time.date()
            if result_date != resolved_target_date:
                raise PreviewSourceFreshnessError(
                    f"preview result ends at {result_date}, expected {resolved_target_date}"
                )
            existing = fetch_stable_algorithm_label(
                connection,
                as_of_date=resolved_target_date,
                column=self.algorithm_column,
            )
            if existing not in {None, result.stable_state.value}:
                raise AlgorithmLabelConflictError(
                    f"{self.algorithm_column} already contains {existing} for "
                    f"{resolved_target_date.isoformat()}, calculated {result.stable_state.value}"
                )
            detailed_record = build_v25_regime_record(
                daily,
                hourly,
                result,
                self.config,
                decision_time=now,
            )
            if self.config.preview.enabled:
                detailed_written = upsert_regime_records(connection, [detailed_record])
            else:
                detailed_written = insert_missing_regime_records(connection, [detailed_record])
                if not detailed_written:
                    with connection.cursor() as cursor:
                        cursor.execute(
                            """SELECT calculation_version, config_digest, stable_state,
                                      input_data_digest
                               FROM public.quant_btc_kline_regime
                               WHERE as_of_date = %s AND model_algorithm = 'v2'""",
                            (resolved_target_date,),
                        )
                        stored = cursor.fetchone()
                    expected = tuple(detailed_record[key] for key in (
                        "calculation_version", "config_digest", "stable_state", "input_data_digest"
                    ))
                    if stored is None or tuple(stored) != expected:
                        raise AlgorithmLabelConflictError(
                            "existing detailed result differs; historical data was not overwritten"
                        )
            inserted = False
            if existing is None:
                inserted = insert_stable_algorithm_label(
                    connection,
                    as_of_date=resolved_target_date,
                    state=result.stable_state,
                    column=self.algorithm_column,
                )
                if not inserted:
                    concurrent = fetch_stable_algorithm_label(
                        connection,
                        as_of_date=resolved_target_date,
                        column=self.algorithm_column,
                    )
                    if concurrent != result.stable_state.value:
                        raise AlgorithmLabelConflictError(
                            f"concurrent {self.algorithm_column} update contains {concurrent} for "
                            f"{resolved_target_date.isoformat()}"
                        )
            connection.commit()
            self._schema_ready = True
            if self.config.preview.enabled:
                self._save_hourly(hourly)
            elif next_state is not None:
                self.state_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.state_path.with_suffix(".tmp")
                temporary.write_text(
                    json.dumps(next_state.to_dict(), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                temporary.replace(self.state_path)
            latest_bar = daily.iloc[-1]
            payload = {
                "status": "ok",
                "started_at": _utc_text(started_at),
                "finished_at": _utc_text(datetime.now(UTC)),
                "decision_time": now.isoformat(),
                "target_date": resolved_target_date.isoformat(),
                "preview_hours": result.features.preview_hours,
                "data_cutoff": (
                    pd.Timestamp(resolved_target_date, tz="UTC") + pd.Timedelta(days=1)
                ).isoformat(),
                "closed_daily_only": not self.config.preview.enabled,
                "range_mean_window": result.features.range_mean_window,
                "range_mean_pct": result.features.range_mean_pct,
                "range_absolute_split": self.config.range.absolute_split,
                "preview_direction_score": result.features.preview_direction_score,
                "preview_move_atr": result.features.preview_move_atr,
                "stable_state": result.stable_state.value,
                "raw_state": result.raw_state.value,
                "previous_stable_state": (
                    result.previous_stable_state.value if result.previous_stable_state else None
                ),
                "pending_state": result.pending_state.value if result.pending_state else None,
                "pending_days": result.pending_days,
                "transition_rule": result.transition_rule,
                "confidence": result.confidence,
                "algorithm_column": self.algorithm_column,
                "inserted": inserted,
                "detailed_table": "quant_btc_kline_regime",
                "detailed_written": detailed_written,
                "stable_table": "quant_btc_kline_regime_stable",
                "calculation_version": result.calculation_version,
                "open": float(latest_bar["open"]),
                "high": float(latest_bar["high"]),
                "low": float(latest_bar["low"]),
                "close": float(latest_bar["close"]),
                "daily_change_pct": (
                    float(latest_bar["close"] / latest_bar["open"] - 1.0) * 100.0
                ),
            }
            payload["notification"] = self._notify_if_needed(payload)
            self._write_status(payload)
            return payload
        except Exception as exc:
            connection.rollback()
            self._write_status(
                {
                    "status": "error",
                    "started_at": _utc_text(started_at),
                    "finished_at": _utc_text(datetime.now(UTC)),
                    "target_date": resolved_target_date.isoformat(),
                    "error": str(exc),
                }
            )
            raise
        finally:
            connection.close()

    def _calculate_closed_daily(self, daily: pd.DataFrame):
        source = "binance_spot_1d_closed_only"
        if self.state_path.exists():
            state = IncrementalState.from_dict(json.loads(self.state_path.read_text("utf-8")))
            update = self.engine.classify_incremental(daily, state, source=source)
            return update.result, update.state
        results, state = self.engine.bootstrap_incremental(daily, source=source)
        return results[-1], state

    def _download_merged_hourly(
        self,
        now_utc: datetime,
        target_date: date,
    ) -> pd.DataFrame:
        cached = self._load_hourly_cache()
        if cached.empty:
            start: str | datetime = self.config.data.default_start_date
        else:
            start = pd.Timestamp(cached["timestamp"].iloc[-1]).to_pydatetime() + timedelta(hours=1)
        try:
            fresh = self.downloader(
                symbol=self.config.data.symbol,
                start=start,
                end=now_utc,
            )
        except Exception:
            if cached.empty:
                raise
            LOGGER.exception("hourly incremental download failed")
            raise
        merged = pd.concat([cached, fresh], ignore_index=True)
        merged["timestamp"] = pd.to_datetime(merged["timestamp"], utc=True)
        merged = merged.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        preview_last_hour = pd.Timestamp(target_date, tz="UTC") + pd.Timedelta(
            days=1, hours=self.config.preview.required_hours - 1
        )
        if preview_last_hour not in set(merged["timestamp"]):
            raise PreviewSourceFreshnessError(
                f"hourly preview is incomplete; expected closed bar {preview_last_hour.isoformat()}"
            )
        return merged.reset_index(drop=True)

    def _load_hourly_cache(self) -> pd.DataFrame:
        if not self.hourly_path.exists():
            return pd.DataFrame()
        frame = pd.read_csv(self.hourly_path, float_precision="round_trip")
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame

    def _save_hourly(self, hourly: pd.DataFrame) -> None:
        self.hourly_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.hourly_path.with_suffix(".tmp")
        hourly.to_csv(temporary, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
        temporary.replace(self.hourly_path)

    def _write_status(self, payload: dict[str, Any]) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(self.status_path)

    def _notify_if_needed(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.notifier is None:
            return {"status": "disabled"}
        key = (
            f"{payload['calculation_version']}:{payload['algorithm_column']}:"
            f"{payload['target_date']}"
        )
        notifications = self._load_notification_state()
        if key in notifications:
            return {
                "status": "already_sent",
                "message_id": notifications[key]["message_id"],
            }
        message_id = self.notifier.send_regime_card(payload, idempotency_key=key)
        notifications[key] = {
            "message_id": message_id,
            "sent_at": _utc_text(datetime.now(UTC)),
            "target_date": payload["target_date"],
            "state": payload["stable_state"],
        }
        self.notification_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.notification_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(notifications, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.notification_path)
        return {"status": "sent", "message_id": message_id}

    def _load_notification_state(self) -> dict[str, dict[str, str]]:
        if not self.notification_path.exists():
            return {}
        try:
            payload = json.loads(self.notification_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid notification state: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("notification state must be a JSON object")
        return payload


def run_preview_sync_scheduler(
    runner: PreviewRegimeSyncRunner,
    schedule: SyncScheduleSettings,
) -> None:
    schedule.validate()
    if schedule.run_on_start:
        _run_with_retry(
            runner,
            schedule.retry_seconds,
            schedule.freshness_retry_seconds,
        )
    while True:
        next_run = next_schedule_time(schedule)
        LOGGER.info("next regime sync scheduled for %s", next_run.isoformat())
        clock.sleep(max((next_run - datetime.now(next_run.tzinfo)).total_seconds(), 0.0))
        _run_with_retry(
            runner,
            schedule.retry_seconds,
            schedule.freshness_retry_seconds,
        )


def _run_with_retry(
    runner: PreviewRegimeSyncRunner,
    retry_seconds: int,
    freshness_retry_seconds: int,
) -> None:
    while True:
        try:
            result = runner.sync_once()
            LOGGER.info(
                "V2.5 preview sync completed: target=%s state=%s notification=%s",
                result["target_date"],
                result["stable_state"],
                result["notification"]["status"],
            )
            return
        except PreviewSourceFreshnessError as exc:
            LOGGER.warning(
                "V2.5 source not ready; retrying in %s seconds: %s",
                freshness_retry_seconds,
                exc,
            )
            clock.sleep(freshness_retry_seconds)
        except Exception:
            LOGGER.exception("V2.5 preview sync failed; retrying in %s seconds", retry_seconds)
            clock.sleep(retry_seconds)


def _utc_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
