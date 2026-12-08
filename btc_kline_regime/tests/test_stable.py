from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from btc_kline_regime.stable_sync import StableKlineSyncRunner
from btc_kline_regime.storage import stable as stable_storage
from btc_kline_regime.storage.config import PostgresSettings
from btc_kline_regime.storage.stable import (
    build_stable_bar_records,
    fetch_stable_annotation_days,
    fetch_stable_days,
    stable_payload,
    stable_sync_start_date,
    update_stable_labels,
)


class _LabelCursor:
    def __init__(self, available_rows=3):
        self.available_rows = available_rows
        self.rowcount = -1
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, statement, parameters=None):
        self.statements.append((statement, parameters))
        if statement.lstrip().startswith("UPDATE"):
            self.rowcount = self.available_rows

    def fetchone(self):
        return (self.available_rows,)


class _Connection:
    def __init__(self, cursor=None):
        self.cursor_instance = cursor or _LabelCursor()
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


class _StartDateCursor:
    def __init__(self, last_date, missing_date):
        self.results = [(last_date,), (missing_date,)]
        self.parameters = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, _statement, parameters=None):
        self.parameters.append(parameters)

    def fetchone(self):
        return self.results.pop(0)


class _FetchCursor:
    def __init__(self):
        self.statement = ""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, statement, _parameters=None):
        self.statement = statement

    def fetchall(self):
        return [
            (
                date(2026, 8, 13),
                "BTCUSDT",
                "spot",
                "1d",
                100,
                110,
                90,
                105,
                1234,
                True,
                "CHOPPY_UP",
                datetime(2026, 8, 14, tzinfo=UTC),
            )
        ]


class _AnnotationFetchCursor(_FetchCursor):
    def fetchall(self):
        return [
            (
                date(2026, 8, 13),
                "BTCUSDT",
                "spot",
                "1d",
                100,
                110,
                90,
                105,
                1234,
                True,
                "CHOPPY_UP",
                "WIDE_RANGE",
                "NARROW_RANGE",
                datetime(2026, 8, 14, tzinfo=UTC),
            )
        ]


def _database_settings():
    return PostgresSettings(
        host="postgres.test",
        port=5432,
        database="nextalpha",
        user="stable",
        password="test-password",
    )


def _bars():
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-08-08", periods=3, tz="UTC"),
            "open": [100.0, 101.0, 102.0],
            "high": [102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0],
            "close": [101.0, 102.0, 103.0],
            "volume": [10.0, 11.0, 12.0],
            "is_closed": [True, True, True],
        }
    )


def test_stable_bar_records_contain_only_closed_ohlcv_without_state():
    records = build_stable_bar_records(_bars())

    assert len(records) == 3
    assert records[0]["as_of_date"] == date(2026, 8, 8)
    assert set(records[0]) == {
        "as_of_date",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "volume",
    }


def test_stable_sync_insert_never_writes_any_regime_column():
    statement = stable_storage._INSERT_STABLE_BARS_SQL

    assert "regime_state" in statement
    assert "true, NULL" in statement
    assert "regime_ml" not in statement
    assert "regime_algorithm_1" not in statement
    assert "regime_algorithm_2" not in statement
    assert "ON CONFLICT (as_of_date) DO NOTHING" in statement
    assert "DO UPDATE" not in statement


def test_existing_framework_reader_keeps_using_human_regime_state():
    cursor = _FetchCursor()

    days = fetch_stable_days(_Connection(cursor))

    assert days[0]["state"] == "CHOPPY_UP"
    assert "regime_state" in cursor.statement
    assert "regime_ml" not in cursor.statement
    assert "regime_algorithm_1" not in cursor.statement
    assert "regime_algorithm_2" not in cursor.statement


def test_annotation_reader_returns_human_ml_and_algorithm_1_labels():
    cursor = _AnnotationFetchCursor()

    days = fetch_stable_annotation_days(_Connection(cursor))

    assert days[0]["state"] == "CHOPPY_UP"
    assert days[0]["ml_state"] == "WIDE_RANGE"
    assert days[0]["algorithm_1_state"] == "NARROW_RANGE"
    assert "regime_state" in cursor.statement
    assert "regime_ml" in cursor.statement
    assert "regime_algorithm_1" in cursor.statement
    assert "regime_algorithm_2" not in cursor.statement


def test_stable_label_update_accepts_state_or_clears_a_complete_range():
    connection = _Connection()

    updated = update_stable_labels(
        connection,
        {
            "start_date": "2026-08-08",
            "end_date": "2026-08-10",
            "state": "CHOPPY_UP",
        },
    )
    cleared = update_stable_labels(
        connection,
        {
            "start_date": "2026-08-08",
            "end_date": "2026-08-10",
            "state": None,
        },
    )

    assert updated["state"] == "CHOPPY_UP"
    assert updated["updated_rows"] == 3
    assert cleared["state"] is None
    update_statements = [
        statement
        for statement, _parameters in connection.cursor_instance.statements
        if statement.lstrip().startswith("UPDATE")
    ]
    assert all("regime_ml" not in statement for statement in update_statements)
    assert all("regime_algorithm_1" not in statement for statement in update_statements)
    assert all("regime_algorithm_2" not in statement for statement in update_statements)


def test_stable_label_update_rejects_an_incomplete_date_range():
    with pytest.raises(ValueError, match="incomplete"):
        update_stable_labels(
            _Connection(_LabelCursor(available_rows=2)),
            {
                "start_date": "2026-08-08",
                "end_date": "2026-08-10",
                "state": "WIDE_RANGE",
            },
        )


def test_stable_payload_reports_nullable_labels():
    payload = stable_payload(
        [
            {
                "date": "2026-08-08",
                "state": "NARROW_RANGE",
                "ml_state": "WIDE_RANGE",
                "algorithm_1_state": None,
            },
            {
                "date": "2026-08-09",
                "state": None,
                "ml_state": None,
                "algorithm_1_state": "CHOPPY_DOWN",
            },
        ]
    )

    assert payload["rows"] == 2
    assert payload["unlabeled_rows"] == 1
    assert payload["first_date"] == "2026-08-08"
    assert payload["last_date"] == "2026-08-09"
    assert payload["source_summary"] == {
        "human": {"labeled_rows": 1, "unlabeled_rows": 1},
        "ml": {"labeled_rows": 1, "unlabeled_rows": 1},
        "algorithm_1": {"labeled_rows": 1, "unlabeled_rows": 1},
    }


def test_stable_sync_scans_for_gaps_from_the_canonical_start_date():
    cursor = _StartDateCursor(date(2026, 8, 10), date(2021, 1, 2))

    result = stable_sync_start_date(
        _Connection(cursor), default_start=date(2021, 1, 1)
    )

    assert result == date(2021, 1, 2)
    assert cursor.parameters[-1] == (date(2021, 1, 1), date(2026, 8, 10))


def test_stable_sync_downloads_missing_days_and_never_assigns_labels(tmp_path):
    captured = {}
    connection = _Connection()

    def downloader(**kwargs):
        captured["download"] = kwargs
        return _bars()

    def writer(_, bars):
        captured["bars"] = bars.copy()
        return len(bars)

    runner = StableKlineSyncRunner(
        runtime_dir=tmp_path,
        database=_database_settings(),
        downloader=downloader,
        connection_factory=lambda _: connection,
        schema_applier=lambda _: None,
        start_date_loader=lambda *_args, **_kwargs: date(2026, 8, 8),
        bar_writer=writer,
        now_factory=lambda: datetime(2026, 8, 11, 0, 5, tzinfo=UTC),
    )

    result = runner.sync_once()

    assert captured["download"]["start"] == "2026-08-08"
    assert captured["download"]["end"] == "2026-08-10"
    assert "state" not in captured["bars"].columns
    assert result["written_rows"] == 3
    assert result["labels_assigned"] == 0
    assert connection.committed
    assert runner.status_path.exists()


def test_stable_sync_skips_download_when_latest_closed_day_exists(tmp_path):
    connection = _Connection()
    runner = StableKlineSyncRunner(
        runtime_dir=tmp_path,
        database=_database_settings(),
        downloader=lambda **_: pytest.fail("download should not run"),
        connection_factory=lambda _: connection,
        schema_applier=lambda _: None,
        start_date_loader=lambda *_args, **_kwargs: date(2026, 8, 11),
        now_factory=lambda: datetime(2026, 8, 11, 0, 5, tzinfo=UTC),
    )

    result = runner.sync_once()

    assert result["calculation_mode"] == "unchanged"
    assert result["written_rows"] == 0
    assert connection.committed


def test_stable_ui_has_no_annotator_and_writes_the_stable_api():
    html = Path(
        "src/btc_kline_regime/annotation_system/assets/stable_ui.html"
    ).read_text(encoding="utf-8")

    assert "标注人姓名" not in html
    assert 'fetch("/api/stable-regimes")' in html
    assert 'fetch("/api/stable-regimes/label"' in html
    assert "UNILATERAL_UP" in html
    assert "UNILATERAL_DOWN" in html
    assert "人工标注" in html
    assert "机器学习" in html
    assert "算法1" in html
    assert 'field:"ml_state"' in html
    assert 'field:"algorithm_1_state"' in html
