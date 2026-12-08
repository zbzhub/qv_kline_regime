import json
from datetime import datetime
from pathlib import Path

import pytest

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.preview_sync.lark import (
    LarkAlgorithmNotifier,
    LarkNotificationSettings,
    build_algorithm_output_card,
    load_lark_notification_settings,
)
from btc_kline_regime.preview_sync.runner import (
    PreviewRegimeSyncRunner,
    PreviewSourceFreshnessError,
    _run_with_retry,
)
from btc_kline_regime.storage.config import PostgresSettings
from btc_kline_regime.sync_service.runner import load_sync_schedule, next_schedule_time


@pytest.mark.parametrize("filename", ["preview_sync.production.toml", "preview_sync.example.toml"])
def test_production_schedule_runs_at_0830_without_startup_catchup(filename):
    schedule = load_sync_schedule(Path(__file__).resolve().parents[1] / "configs" / filename)
    assert schedule.timezone == "Asia/Shanghai"
    assert schedule.daily_time == "08:30"
    assert schedule.run_on_start is False
    before = datetime.fromisoformat("2026-10-26T08:29:59+08:00")
    after = datetime.fromisoformat("2026-10-26T08:41:00+08:00")
    assert next_schedule_time(schedule, now=before).isoformat() == "2026-10-26T08:30:00+08:00"
    assert next_schedule_time(schedule, now=after).isoformat() == "2026-10-27T08:30:00+08:00"


def _payload():
    return {
        "target_date": "2026-08-13",
        "stable_state": "CHOPPY_DOWN",
        "algorithm_column": "regime_algorithm_1",
        "calculation_version": "v2.5.0-preview11h-guard",
        "open": 100.0,
        "high": 105.0,
        "low": 95.0,
        "close": 98.0,
        "daily_change_pct": -2.0,
        "preview_direction_score": -31.5,
        "preview_move_atr": -0.7,
        "transition_rule": "PREVIEW_TRANSITION_VETO",
    }


def test_lark_chat_can_come_from_environment_without_breaking_literal_config(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("LARK_APP_ID", "app")
    monkeypatch.setenv("LARK_APP_SECRET", "test-secret")
    monkeypatch.setenv("LARK_CHAT_ID", "oc_test_env")
    path = tmp_path / "lark.toml"
    path.write_text('[lark]\nchat_id_env = "LARK_CHAT_ID"\n', encoding="utf-8")
    assert load_lark_notification_settings(path).chat_id == "oc_test_env"
    path.write_text('[lark]\nchat_id = "oc_test_literal"\n', encoding="utf-8")
    assert load_lark_notification_settings(path).chat_id == "oc_test_literal"


def _database_settings():
    return PostgresSettings(
        host="postgres.test",
        port=5432,
        database="nextalpha",
        user="sync",
        password="test-password",
    )


def test_algorithm_card_contains_model_result_and_database_target():
    card = build_algorithm_output_card(_payload())
    rendered = json.dumps(card, ensure_ascii=False)

    assert "震荡下跌" in rendered
    assert "2026-08-13" in rendered
    assert "regime_algorithm_1" in rendered
    assert "PREVIEW_TRANSITION_VETO" in rendered


def test_lark_notifier_uses_app_token_and_deterministic_message_uuid():
    calls = []

    def post_json(url, payload, headers):
        calls.append((url, payload, headers))
        if url.endswith("tenant_access_token/internal"):
            return {"code": 0, "tenant_access_token": "token"}
        return {"code": 0, "data": {"message_id": "om_test"}}

    notifier = LarkAlgorithmNotifier(
        LarkNotificationSettings(
            app_id="app",
            app_secret="secret",
            chat_id="oc_test",
        ),
        post_json=post_json,
    )

    message_id = notifier.send_regime_card(_payload(), idempotency_key="same-day")

    assert message_id == "om_test"
    assert calls[1][1]["receive_id"] == "oc_test"
    assert calls[1][1]["uuid"]
    assert calls[1][2] == {"Authorization": "Bearer token"}


def test_runner_records_notification_and_does_not_send_it_twice(tmp_path):
    class FakeNotifier:
        def __init__(self):
            self.calls = 0

        def send_regime_card(self, _payload, *, idempotency_key):
            self.calls += 1
            assert "regime_algorithm_1" in idempotency_key
            return "om_once"

    notifier = FakeNotifier()
    runner = PreviewRegimeSyncRunner(
        runtime_dir=tmp_path,
        config=load_config("configs/v2.5.preview11h.toml"),
        database=_database_settings(),
        notifier=notifier,
    )

    first = runner._notify_if_needed(_payload())
    second = runner._notify_if_needed(_payload())

    assert first == {"status": "sent", "message_id": "om_once"}
    assert second == {"status": "already_sent", "message_id": "om_once"}
    assert notifier.calls == 1


def test_source_freshness_uses_short_retry_without_delaying_full_interval(monkeypatch):
    sleeps = []

    class FakeRunner:
        def __init__(self):
            self.calls = 0

        def sync_once(self):
            self.calls += 1
            if self.calls == 1:
                raise PreviewSourceFreshnessError("stable daily K-line is not ready")
            return {
                "target_date": "2026-10-02",
                "stable_state": "UNILATERAL_UP",
                "notification": {"status": "sent"},
            }

    runner = FakeRunner()
    monkeypatch.setattr(
        "btc_kline_regime.preview_sync.runner.clock.sleep",
        sleeps.append,
    )

    _run_with_retry(runner, retry_seconds=300, freshness_retry_seconds=5)

    assert runner.calls == 2
    assert sleeps == [5]
