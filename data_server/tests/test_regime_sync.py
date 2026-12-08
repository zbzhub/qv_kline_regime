from __future__ import annotations

import importlib.util
import inspect
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace


def load_sync_module():
    path = Path(__file__).resolve().parents[1] / "regime-sync" / "sync_regime.py"
    spec = importlib.util.spec_from_file_location("quant_regime_sync", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_cron_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "install_regime_cron.py"
    spec = importlib.util.spec_from_file_location("quant_regime_cron", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def execute(self, query, params=None):
        self.calls.append((str(query), params))
        if "FROM public.quant_btc_kline_regime_stable" in str(query):
            return FakeResult(self.rows)
        return FakeResult([])


def test_fetch_source_reads_the_closed_btc_daily_stable_table(monkeypatch) -> None:
    module = load_sync_module()
    source_updated_at = datetime(2026, 8, 11, 5, 45, tzinfo=UTC)
    connection = FakeConnection(
        [
            (
                date(2026, 8, 4),
                "narrow_range",
                "narrow_range",
                "choppy_up",
                None,
                source_updated_at,
                100,
                110,
                95,
                108,
                12,
            ),
            (
                date(2026, 8, 5),
                "CHOPPY_UP",
                "CHOPPY_UP",
                "CHOPPY_UP",
                None,
                source_updated_at,
                108,
                112,
                102,
                105,
                15,
            ),
        ]
    )
    monkeypatch.setattr(module.psycopg, "connect", lambda *args, **kwargs: connection)

    snapshot = module.fetch_source("postgresql://unused")

    assert snapshot.source_updated_at == source_updated_at
    assert snapshot.rows == [
        (date(2026, 8, 4), "NARROW_RANGE"),
        (date(2026, 8, 5), "CHOPPY_UP"),
    ]
    assert snapshot.kline_rows == [
        (date(2026, 8, 4), 100.0, 110.0, 95.0, 108.0, 12.0),
        (date(2026, 8, 5), 108.0, 112.0, 102.0, 105.0, 15.0),
    ]
    assert snapshot.label_rows == [
        (
            date(2026, 8, 4),
            "NARROW_RANGE",
            "NARROW_RANGE",
            "CHOPPY_UP",
            None,
        ),
        (
            date(2026, 8, 5),
            "CHOPPY_UP",
            "CHOPPY_UP",
            "CHOPPY_UP",
            None,
        ),
    ]
    select_query, select_params = next(
        call
        for call in connection.calls
        if "FROM public.quant_btc_kline_regime_stable" in call[0]
    )
    assert "FROM public.quant_btc_kline_regime_stable" in select_query
    assert "symbol = 'BTCUSDT'" in select_query
    assert "market = 'spot'" in select_query
    assert "interval = '1d'" in select_query
    assert "AND is_closed" in select_query
    assert "open_price" in select_query
    assert "regime_algorithm_1" in select_query
    assert select_params is None


def test_fetch_source_uses_algorithm_when_primary_state_is_not_ready(
    monkeypatch,
) -> None:
    module = load_sync_module()
    source_updated_at = datetime(2026, 9, 21, 14, 5, tzinfo=UTC)
    connection = FakeConnection(
        [
            (
                date(2026, 9, 20),
                "NONE",
                None,
                "choppy_up",
                None,
                source_updated_at,
                100,
                110,
                95,
                108,
                12,
            )
        ]
    )
    monkeypatch.setattr(module.psycopg, "connect", lambda *args, **kwargs: connection)

    snapshot = module.fetch_source("postgresql://unused")

    assert snapshot.rows == [(date(2026, 9, 20), "CHOPPY_UP")]
    assert snapshot.label_rows == [
        (date(2026, 9, 20), None, None, "CHOPPY_UP", None)
    ]


def test_status_identifies_the_stable_source_contract() -> None:
    module = load_sync_module()
    source_updated_at = datetime(2026, 8, 11, 5, 45, tzinfo=UTC)
    snapshot = module.SourceRegimeSnapshot(
        rows=[(date(2026, 8, 5), "CHOPPY_UP")],
        source_updated_at=source_updated_at,
    )

    payload = module.status_payload(
        status="success",
        started_at=datetime(2026, 8, 6, tzinfo=UTC),
        snapshot=snapshot,
    )

    assert payload["schema_version"] == "1.4"
    assert payload["source_table"] == "public.quant_btc_kline_regime_stable"
    assert payload["target_table"] == "public.quant_btc_kline_regime_stable"
    assert payload["source_state_column"] == "regime_state"
    assert payload["source_effective_state_expression"].startswith("COALESCE(")
    assert payload["target_state_column"] == "regime_state"
    assert payload["source_label_columns"] == [
        "regime_state",
        "regime_ml",
        "regime_algorithm_1",
        "regime_algorithm_2",
    ]
    assert payload["source_primary_key"] == ["as_of_date"]
    assert payload["source_updated_at"] == source_updated_at.isoformat()
    assert payload["manual_labels_preserved"] is True
    assert payload["local_kline_only_dates_preserved"] is True


def test_target_sync_preserves_manual_labels_and_local_kline_only_dates() -> None:
    module = load_sync_module()
    source = inspect.getsource(module.replace_target)

    assert "regime_source = 'manual'" in source
    assert "regime_algorithm_1 = EXCLUDED.regime_algorithm_1" in source
    assert "DELETE FROM public.quant_btc_kline_regime_stable" not in source
    assert "local K-line" not in source


def test_stable_regime_schema_has_four_fixed_label_columns() -> None:
    data_server_dir = Path(__file__).resolve().parents[1]
    migration = (
        data_server_dir / "scripts" / "migrate_regime_stable_table.py"
    ).read_text(encoding="utf-8")

    for column in ("regime_state", "regime_ml", "regime_algorithm_1", "regime_algorithm_2"):
        assert f"{column} text" in migration
    for column in ("ml", "algorithm_1", "algorithm_2"):
        assert f"quant_btc_kline_regime_stable_{column}_check" in migration


def test_regime_jobs_run_after_their_upstream_data_is_available(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = load_cron_module()
    (tmp_path / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("POSTGRES_DB=unused\n", encoding="utf-8")
    installed: list[str] = []

    def fake_run(command, **kwargs):
        if command == ["crontab", "-l"]:
            return SimpleNamespace(returncode=0, stdout="CRON_TZ=Asia/Hong_Kong\n")
        assert command == ["crontab", "-"]
        installed.append(kwargs["input"])
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["install_regime_cron.py", "--stack-root", str(tmp_path)],
    )

    module.main()

    regime_line = next(
        line
        for line in installed[0].splitlines()
        if module.SYNC_MARKER in line
    )
    kline_line = next(
        line
        for line in installed[0].splitlines()
        if module.KLINE_MARKER in line
    )
    assert kline_line.startswith("15 12,14 * * * ")
    assert regime_line.startswith("15,45 22 * * * ")
