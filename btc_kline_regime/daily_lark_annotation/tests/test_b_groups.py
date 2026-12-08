from dataclasses import replace
from datetime import UTC, date, datetime, time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from test_service import FakeLark, FakeRepository, ImmediateExecutor, _action, _candle, _workflow

from daily_labeler.config import ScheduleSettings, WindowSchedule
from daily_labeler.database import _write_result
from daily_labeler.models import LabelGroup, LabelType
from daily_labeler.scheduler import DailyScheduler
from daily_labeler.service import DailyLabelService


class GroupService:
    def __init__(self):
        self.calls = []
        self.reminders = []

    def ensure_daily_card(self, label_type, *, label_group):
        self.calls.append((label_group, label_type))
        return SimpleNamespace(id=len(self.calls))

    def ensure_initial_reminder(self, label_type, *, label_group):
        self.reminders.append((label_group, label_type))

    def recover_pending_deliveries(self):
        pass


@pytest.mark.parametrize(
    ("now", "groups", "reminders"),
    [
        (datetime(2026, 11, 9, 8, tzinfo=UTC), [LabelGroup.A], True),
        (datetime(2026, 11, 10, 0, 59, 59, tzinfo=UTC), [], False),
        (datetime(2026, 11, 10, 1, tzinfo=UTC), list(LabelGroup), False),
        (datetime(2026, 11, 10, 1, 30, tzinfo=UTC), list(LabelGroup), True),
    ],
)
def test_group_start_date_and_all_three_windows(now, groups, reminders):
    settings = ScheduleSettings(
        timezone=ZoneInfo("Asia/Shanghai"),
        windows={label: WindowSchedule(time(9), time(9, 30)) for label in LabelType},
        label_groups=tuple(LabelGroup),
        group_b_start_date=date(2026, 11, 10),
    )
    settings.validate()
    service = GroupService()
    scheduler = DailyScheduler(service, settings, status_path="unused", now_factory=lambda: now)
    status = scheduler.tick()
    expected = [(group, label) for group in groups for label in LabelType]
    assert service.calls == expected
    assert service.reminders == (expected if reminders else [])
    if groups:
        assert status["daily_workflow_ids"] == status["group_workflow_ids"]["A"]


def test_b_requires_explicit_start_date():
    settings = ScheduleSettings(
        timezone=ZoneInfo("Asia/Shanghai"),
        windows={label: WindowSchedule(time(9), time(9, 30)) for label in LabelType},
        label_groups=tuple(LabelGroup),
    )
    with pytest.raises(ValueError, match="start_date"):
        settings.validate()


@pytest.mark.parametrize(
    ("hour", "minute", "expected_groups", "reminder_groups"),
    [
        (8, 59, [], []),
        (9, 0, [LabelGroup.B], []),
        (9, 29, [LabelGroup.B], []),
        (9, 30, [LabelGroup.B], [LabelGroup.B]),
        (14, 29, [LabelGroup.B], [LabelGroup.B]),
        (14, 30, list(LabelGroup), [LabelGroup.B]),
        (14, 59, list(LabelGroup), [LabelGroup.B]),
        (15, 0, list(LabelGroup), list(LabelGroup)),
    ],
)
def test_a_stays_at_1430_and_b_at_0900(hour, minute, expected_groups, reminder_groups):
    settings = ScheduleSettings(
        timezone=ZoneInfo("Asia/Shanghai"),
        windows={label: WindowSchedule(time(14, 30), time(15)) for label in LabelType},
        label_groups=tuple(LabelGroup),
        group_b_start_date=date(2026, 11, 10),
        group_b_schedule=WindowSchedule(time(9), time(9, 30)),
    )
    settings.validate()
    now = datetime(2026, 11, 10, hour, minute, tzinfo=settings.timezone)
    service = GroupService()
    scheduler = DailyScheduler(service, settings, status_path="unused", now_factory=lambda: now)
    scheduler.tick()
    assert service.calls == [(group, label) for group in expected_groups for label in LabelType]
    assert service.reminders == [(group, label) for group in reminder_groups for label in LabelType]


@pytest.mark.parametrize("label_type", list(LabelType))
def test_b_cards_and_notices_stay_distinct(label_type):
    workflow = _workflow(label_group=LabelGroup.B, label_type=label_type, initial_message_id=None)
    repository = FakeRepository(workflow, _candle())
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())
    service.ensure_daily_card(label_type, date(2026, 8, 11), label_group=LabelGroup.B)
    assert lark.posts[0][0].startswith("B组对照｜")
    assert lark.cards[0][0]["header"]["title"]["content"].startswith("B组对照｜")
    # Initial content contains only shared OHLC, no A label or algorithm result.
    assert "初标结果" not in lark.cards[0][0]["elements"][0]["text"]["content"]
    service.handle_action(_action("initial"))
    assert lark.posts[-1][0].startswith("B组对照｜")
    assert lark.cards[-1][0]["header"]["title"]["content"].startswith("B组对照｜")
    service.handle_action(_action("review"))
    assert lark.posts[-1][0].startswith("B组对照｜")
    assert repository.workflow.label_group == LabelGroup.B


def test_b_cannot_use_a_result_writer():
    workflow = replace(_workflow(), label_group=LabelGroup.B)
    with pytest.raises(ValueError, match="only A"):
        _write_result(None, workflow, _action("initial").state)
