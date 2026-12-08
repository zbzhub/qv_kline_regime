import json
from datetime import datetime, timedelta

import pandas as pd
import pytest

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.calculation.engine import IncrementalUpdateError
from btc_kline_regime.demo import generate_demo_bars
from btc_kline_regime.storage.config import PostgresSettings
from btc_kline_regime.sync_service.runner import (
    RegimeSyncRunner,
    SyncScheduleSettings,
    next_schedule_time,
)


class _Cursor:
    def __init__(self):
        self.records = []
        self.sql = ""
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def executemany(self, sql, records):
        self.sql = sql
        self.records = list(records)
        self.rowcount = len(self.records)


class _Connection:
    def __init__(self):
        self.cursor_instance = _Cursor()
        self.committed = False
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        self.committed = True

    def rollback(self):
        self.committed = False

    def close(self):
        self.closed = True


def _database_settings() -> PostgresSettings:
    return PostgresSettings(
        host="postgres.test",
        port=5432,
        database="nextalpha",
        user="sync",
        password="test-password",
    )


def test_sync_runner_bootstraps_then_only_writes_the_new_daily_result(tmp_path):
    bars = generate_demo_bars(320, seed=73)
    initial = bars.iloc[:-1].copy()
    downloads = iter([initial, bars])
    connections = []
    current_now = [initial["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1)]

    def connection_factory(_):
        connection = _Connection()
        connections.append(connection)
        return connection

    runner = RegimeSyncRunner(
        runtime_dir=tmp_path / "sync",
        config=load_config(),
        database=_database_settings(),
        downloader=lambda **_: next(downloads),
        connection_factory=connection_factory,
        now_factory=lambda: current_now[0],
    )

    bootstrap = runner.sync_once()
    current_now[0] = bars["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1)
    daily = runner.sync_once()
    unchanged = runner.sync_once()

    assert bootstrap["calculation_mode"] == "historical_backfill"
    assert bootstrap["written_rows"] > 0
    assert daily["calculation_mode"] == "daily_incremental"
    assert daily["written_rows"] == 1
    written_date = connections[1].cursor_instance.records[0]["as_of_date"]
    assert written_date == bars["timestamp"].iloc[-1].date()
    assert (
        "ON CONFLICT (as_of_date, model_algorithm) DO NOTHING" in connections[1].cursor_instance.sql
    )
    assert unchanged["calculation_mode"] == "unchanged"
    assert unchanged["written_rows"] == 0
    assert runner.data_path.exists()
    assert runner.state_path.exists()
    assert runner.status_path.exists()


def test_sync_schedule_uses_beijing_time_boundary():
    schedule = SyncScheduleSettings(timezone="Asia/Shanghai", daily_time="08:10")
    before = next_schedule_time(schedule, now=datetime.fromisoformat("2026-07-20T08:09:59+08:00"))
    at_time = next_schedule_time(schedule, now=datetime.fromisoformat("2026-07-20T08:10:00+08:00"))

    assert before.isoformat() == "2026-07-20T08:10:00+08:00"
    assert at_time.isoformat() == "2026-07-21T08:10:00+08:00"


def test_first_sync_requests_history_before_the_output_start_date(tmp_path):
    bars = generate_demo_bars(320, seed=79)
    calls = []
    runner = RegimeSyncRunner(
        runtime_dir=tmp_path / "sync",
        config=load_config(),
        database=_database_settings(),
        downloader=lambda **kwargs: calls.append(kwargs) or bars,
        connection_factory=lambda _: _Connection(),
        now_factory=lambda: bars["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1),
    )

    runner.sync_once()

    expected = (
        (pd.Timestamp("2020-01-01") - pd.Timedelta(days=load_config().data.recommended_bars))
        .date()
        .isoformat()
    )
    assert calls[0]["start"] == expected


def test_daily_sync_only_requests_and_writes_the_new_closed_day(tmp_path):
    bars = generate_demo_bars(320, seed=83)
    initial = bars.iloc[:-1].copy()
    download_calls = []
    connections = []
    current_now = [initial["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1)]

    def downloader(**kwargs):
        download_calls.append(kwargs)
        return initial if len(download_calls) == 1 else bars

    def connection_factory(_):
        connection = _Connection()
        connections.append(connection)
        return connection

    runner = RegimeSyncRunner(
        runtime_dir=tmp_path / "sync",
        config=load_config(),
        database=_database_settings(),
        downloader=downloader,
        connection_factory=connection_factory,
        now_factory=lambda: current_now[0],
    )

    runner.sync_once()
    current_now[0] = bars["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1)
    result = runner.sync_once()

    assert download_calls[1]["start"] == bars["timestamp"].iloc[-1].date().isoformat()
    assert download_calls[1]["end"] == bars["timestamp"].iloc[-1].isoformat()
    assert result["calculation_mode"] == "daily_incremental"
    assert len(connections[1].cursor_instance.records) == 1


def test_invalid_incremental_state_never_rebuilds_or_writes_history(tmp_path):
    bars = generate_demo_bars(320, seed=89)
    initial = bars.iloc[:-1].copy()
    downloads = iter([initial, bars])
    connections = []
    current_now = [initial["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1)]

    def connection_factory(_):
        connection = _Connection()
        connections.append(connection)
        return connection

    runner = RegimeSyncRunner(
        runtime_dir=tmp_path / "sync",
        config=load_config(),
        database=_database_settings(),
        downloader=lambda **_: next(downloads),
        connection_factory=connection_factory,
        now_factory=lambda: current_now[0],
    )
    runner.sync_once()

    state = json.loads(runner.state_path.read_text(encoding="utf-8"))
    state["calculation_version"] = "invalid-version"
    runner.state_path.write_text(json.dumps(state), encoding="utf-8")
    current_now[0] = bars["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1)

    with pytest.raises(IncrementalUpdateError, match="automatic historical rebuild is disabled"):
        runner.sync_once()

    assert len(connections) == 1


def test_sync_runner_catches_up_missing_days_by_appending_each_result(tmp_path):
    bars = generate_demo_bars(320, seed=97)
    initial = bars.iloc[:-2].copy()
    downloads = iter([initial, bars])
    connections = []
    current_now = [initial["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1)]

    def connection_factory(_):
        connection = _Connection()
        connections.append(connection)
        return connection

    runner = RegimeSyncRunner(
        runtime_dir=tmp_path / "sync",
        config=load_config(),
        database=_database_settings(),
        downloader=lambda **_: next(downloads),
        connection_factory=connection_factory,
        now_factory=lambda: current_now[0],
    )

    runner.sync_once()
    current_now[0] = bars["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1)
    result = runner.sync_once()

    assert result["calculation_mode"] == "daily_incremental"
    assert result["written_rows"] == 2
    assert len(connections[1].cursor_instance.records) == 2
    assert (
        "ON CONFLICT (as_of_date, model_algorithm) DO NOTHING" in connections[1].cursor_instance.sql
    )


def test_manual_recompute_replaces_history_only_when_explicitly_called(tmp_path):
    bars = generate_demo_bars(320, seed=101)
    connections = []

    def connection_factory(_):
        connection = _Connection()
        connections.append(connection)
        return connection

    runner = RegimeSyncRunner(
        runtime_dir=tmp_path / "sync",
        config=load_config(),
        database=_database_settings(),
        downloader=lambda **_: bars,
        connection_factory=connection_factory,
        now_factory=lambda: bars["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=1),
    )

    result = runner.recompute_history()

    assert result["calculation_mode"] == "manual_recompute"
    assert result["written_rows"] > 0
    assert (
        "ON CONFLICT (as_of_date, model_algorithm) DO UPDATE SET"
        in connections[0].cursor_instance.sql
    )
    assert runner.state_path.exists()


def test_stale_source_blocks_sync_before_any_database_write(tmp_path):
    bars = generate_demo_bars(320, seed=107)
    connections = []

    def connection_factory(_):
        connection = _Connection()
        connections.append(connection)
        return connection

    runner = RegimeSyncRunner(
        runtime_dir=tmp_path / "sync",
        config=load_config(),
        database=_database_settings(),
        downloader=lambda **_: bars,
        connection_factory=connection_factory,
        now_factory=lambda: bars["timestamp"].iloc[-1].to_pydatetime() + timedelta(days=3),
    )

    with pytest.raises(RuntimeError, match="source daily K-line is stale"):
        runner.sync_once()

    assert connections == []
