from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
from zoneinfo import ZoneInfo

from .models import LabelGroup, LabelType


@dataclass(frozen=True)
class DatabaseSettings:
    host: str
    port: int
    database: str
    user: str
    password: str
    connect_timeout_seconds: int = 15

    def validate(self) -> None:
        if not self.host or not self.database or not self.user or not self.password:
            raise ValueError("complete PostgreSQL credentials are required")
        if not 1 <= self.port <= 65535:
            raise ValueError("postgres.port must be between 1 and 65535")


@dataclass(frozen=True)
class LarkSettings:
    app_id: str
    app_secret: str
    chat_id: str
    initial_assignee_open_id: str
    reviewer_open_id: str
    domain: str = "https://open.larksuite.com"

    def validate(self) -> None:
        if not all(
            (
                self.app_id,
                self.app_secret,
                self.chat_id,
                self.initial_assignee_open_id,
                self.reviewer_open_id,
            )
        ):
            raise ValueError("complete Lark app, chat, assignee and reviewer settings are required")
        if not self.domain.startswith("https://"):
            raise ValueError("lark.domain must use HTTPS")


@dataclass(frozen=True)
class WindowSchedule:
    initial_time: time
    reminder_time: time

    def validate(self) -> None:
        if self.reminder_time <= self.initial_time:
            raise ValueError("schedule reminder time must follow initial time")


@dataclass(frozen=True)
class ScheduleSettings:
    timezone: ZoneInfo
    windows: dict[LabelType, WindowSchedule]
    poll_seconds: int = 30
    label_groups: tuple[LabelGroup, ...] = (LabelGroup.A,)
    group_b_start_date: date | None = None
    group_b_schedule: WindowSchedule | None = None

    def validate(self) -> None:
        if self.poll_seconds < 5:
            raise ValueError("schedule.poll_seconds must be at least 5")
        if set(self.windows) != set(LabelType):
            raise ValueError("schedule must define 24h, 7d and 30d windows")
        if not self.label_groups or len(set(self.label_groups)) != len(self.label_groups):
            raise ValueError("schedule.label_groups must be nonempty and unique")
        if LabelGroup.B in self.label_groups and self.group_b_start_date is None:
            raise ValueError("B group requires an explicit schedule.group_b_start_date")
        for window in self.windows.values():
            window.validate()
        if self.group_b_schedule is not None:
            self.group_b_schedule.validate()

    def windows_for(self, group: LabelGroup) -> dict[LabelType, WindowSchedule]:
        if group == LabelGroup.B and self.group_b_schedule is not None:
            return dict.fromkeys(self.windows, self.group_b_schedule)
        return self.windows


@dataclass(frozen=True)
class ServiceSettings:
    lark: LarkSettings
    schedule: ScheduleSettings


def load_database_settings(path: str | Path) -> DatabaseSettings:
    raw = _load_toml(path)
    section = raw.get("postgres")
    if not isinstance(section, dict):
        raise ValueError("database config must contain [postgres]")
    settings = DatabaseSettings(
        host=str(section.get("host", "")).strip(),
        port=int(section.get("port", 5432)),
        database=str(section.get("database", "")).strip(),
        user=str(section.get("user", "")).strip(),
        password=_secret(section, "password", "password_env"),
        connect_timeout_seconds=int(section.get("connect_timeout_seconds", 15)),
    )
    settings.validate()
    return settings


def load_service_settings(path: str | Path) -> ServiceSettings:
    raw = _load_toml(path)
    lark_raw = raw.get("lark")
    schedule_raw = raw.get("schedule")
    if not isinstance(lark_raw, dict) or not isinstance(schedule_raw, dict):
        raise ValueError("service config must contain [lark] and [schedule]")
    lark = LarkSettings(
        app_id=_secret(lark_raw, "app_id", "app_id_env"),
        app_secret=_secret(lark_raw, "app_secret", "app_secret_env"),
        chat_id=str(lark_raw.get("chat_id", "")).strip(),
        initial_assignee_open_id=str(lark_raw.get("initial_assignee_open_id", "")).strip(),
        reviewer_open_id=str(lark_raw.get("reviewer_open_id", "")).strip(),
        domain=str(lark_raw.get("domain", "https://open.larksuite.com")).rstrip("/"),
    )
    legacy_initial = schedule_raw.get("initial_time", "14:30")
    legacy_reminder = schedule_raw.get("reminder_time", "15:00")
    schedule = ScheduleSettings(
        timezone=ZoneInfo(str(schedule_raw.get("timezone", "Asia/Shanghai"))),
        windows={
            LabelType.PAST_24H: WindowSchedule(
                initial_time=_time_value(schedule_raw.get("past_24h_initial_time", "14:30")),
                reminder_time=_time_value(schedule_raw.get("past_24h_reminder_time", "15:00")),
            ),
            LabelType.PAST_7D: WindowSchedule(
                initial_time=_time_value(schedule_raw.get("past_7d_initial_time", legacy_initial)),
                reminder_time=_time_value(
                    schedule_raw.get("past_7d_reminder_time", legacy_reminder)
                ),
            ),
            LabelType.PAST_30D: WindowSchedule(
                initial_time=_time_value(schedule_raw.get("past_30d_initial_time", legacy_initial)),
                reminder_time=_time_value(
                    schedule_raw.get("past_30d_reminder_time", legacy_reminder)
                ),
            ),
        },
        poll_seconds=int(schedule_raw.get("poll_seconds", 30)),
        label_groups=tuple(LabelGroup(value) for value in schedule_raw.get("label_groups", ["A"])),
        group_b_start_date=(
            date.fromisoformat(str(schedule_raw["group_b_start_date"]))
            if schedule_raw.get("group_b_start_date")
            else None
        ),
        group_b_schedule=WindowSchedule(
            initial_time=_time_value(schedule_raw.get("group_b_initial_time", "09:00")),
            reminder_time=_time_value(schedule_raw.get("group_b_reminder_time", "09:30")),
        ),
    )
    lark.validate()
    schedule.validate()
    return ServiceSettings(lark=lark, schedule=schedule)


def _load_toml(path: str | Path) -> dict:
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def _secret(section: dict, direct_key: str, env_key: str) -> str:
    direct = str(section.get(direct_key, "")).strip()
    env_name = str(section.get(env_key, "")).strip()
    return direct or (os.environ.get(env_name, "") if env_name else "")


def _time_value(value: object) -> time:
    try:
        hour_text, minute_text = str(value).split(":", maxsplit=1)
        return time(hour=int(hour_text), minute=int(minute_text))
    except (TypeError, ValueError) as exc:
        raise ValueError("schedule times must use HH:MM") from exc
