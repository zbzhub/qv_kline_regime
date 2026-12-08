from datetime import date, time
from pathlib import Path

from daily_labeler.config import load_database_settings, load_service_settings
from daily_labeler.models import LabelGroup, LabelType


def test_config_loads_secrets_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_TEST_PASSWORD", "database-secret")
    monkeypatch.setenv("LARK_TEST_ID", "cli_test")
    monkeypatch.setenv("LARK_TEST_SECRET", "lark-secret")
    database_path = tmp_path / "database.toml"
    database_path.write_text(
        """
[postgres]
host = "postgres.test"
database = "nextalpha"
user = "nextalpha"
password_env = "PG_TEST_PASSWORD"
""",
        encoding="utf-8",
    )
    service_path = tmp_path / "service.toml"
    service_path.write_text(
        """
[lark]
app_id_env = "LARK_TEST_ID"
app_secret_env = "LARK_TEST_SECRET"
chat_id = "oc_test"
initial_assignee_open_id = "ou_evan"
reviewer_open_id = "ou_mars"
[schedule]
timezone = "Asia/Shanghai"
past_24h_initial_time = "09:00"
past_24h_reminder_time = "09:30"
past_7d_initial_time = "22:00"
past_7d_reminder_time = "22:30"
past_30d_initial_time = "22:00"
past_30d_reminder_time = "22:30"
poll_seconds = 30
""",
        encoding="utf-8",
    )

    database = load_database_settings(database_path)
    service = load_service_settings(service_path)

    assert database.password == "database-secret"
    assert service.lark.app_id == "cli_test"
    assert service.lark.initial_assignee_open_id == "ou_evan"
    assert service.lark.reviewer_open_id == "ou_mars"
    assert service.schedule.windows[LabelType.PAST_24H].initial_time.hour == 9
    assert service.schedule.windows[LabelType.PAST_7D].initial_time.hour == 22
    assert service.schedule.windows[LabelType.PAST_30D].reminder_time.minute == 30


def test_legacy_schedule_keeps_7d_time_and_adds_new_window_defaults(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("LARK_TEST_ID", "cli_test")
    monkeypatch.setenv("LARK_TEST_SECRET", "lark-secret")
    service_path = tmp_path / "service.toml"
    service_path.write_text(
        """
[lark]
app_id_env = "LARK_TEST_ID"
app_secret_env = "LARK_TEST_SECRET"
chat_id = "oc_test"
initial_assignee_open_id = "ou_evan"
reviewer_open_id = "ou_mars"
[schedule]
timezone = "Asia/Shanghai"
initial_time = "22:00"
reminder_time = "22:30"
poll_seconds = 30
""",
        encoding="utf-8",
    )

    service = load_service_settings(service_path)

    assert service.schedule.windows[LabelType.PAST_24H].initial_time == time(14, 30)
    assert service.schedule.windows[LabelType.PAST_24H].reminder_time == time(15, 0)
    assert service.schedule.windows[LabelType.PAST_7D].initial_time.hour == 22
    assert service.schedule.windows[LabelType.PAST_30D].initial_time.hour == 22


def test_example_and_default_schedules_keep_a_afternoon_b_morning(tmp_path, monkeypatch):
    monkeypatch.setenv("LARK_APP_ID", "cli_test")
    monkeypatch.setenv("LARK_APP_SECRET", "test-secret")
    example = Path(__file__).resolve().parents[1] / "service.example.toml"
    default_config = tmp_path / "defaults.toml"
    default_config.write_text(
        example.read_text(encoding="utf-8").split("[schedule]")[0] + "[schedule]\n",
        encoding="utf-8",
    )
    for path in (example, default_config):
        settings = load_service_settings(path)
        assert str(settings.schedule.timezone) == "Asia/Shanghai"
        for window in settings.schedule.windows.values():
            assert window.initial_time == time(14, 30)
            assert window.reminder_time == time(15, 0)
        for window in settings.schedule.windows_for(LabelGroup.B).values():
            assert window.initial_time == time(9, 0)
            assert window.reminder_time == time(9, 30)


def test_config_enables_b_only_with_explicit_local_start_date(tmp_path, monkeypatch):
    monkeypatch.setenv("LARK_APP_ID", "test-id")
    monkeypatch.setenv("LARK_APP_SECRET", "test-secret")
    example = Path(__file__).resolve().parents[1] / "service.example.toml"
    path = tmp_path / "b.toml"
    path.write_text(
        example.read_text(encoding="utf-8")
        + '\nlabel_groups = ["A", "B"]\ngroup_b_start_date = "2026-11-10"\n',
        encoding="utf-8",
    )
    schedule = load_service_settings(path).schedule
    assert schedule.label_groups == (LabelGroup.A, LabelGroup.B)
    assert schedule.group_b_start_date == date(2026, 11, 10)
