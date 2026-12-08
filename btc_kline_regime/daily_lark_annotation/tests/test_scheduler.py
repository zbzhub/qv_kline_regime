from datetime import UTC, datetime, time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from daily_labeler.config import ScheduleSettings, WindowSchedule
from daily_labeler.models import LabelType
from daily_labeler.scheduler import DailyScheduler


class FakeService:
    def __init__(self):
        self.initial_calls = []
        self.reminder_calls = []
        self.recovery_calls = 0

    def ensure_daily_card(self, label_type, *, label_group=None):
        self.initial_calls.append(label_type)
        return SimpleNamespace(id=len(self.initial_calls))

    def ensure_initial_reminder(self, label_type, *, label_group=None):
        self.reminder_calls.append(label_type)

    def recover_pending_deliveries(self):
        self.recovery_calls += 1


def _scheduler(now):
    service = FakeService()
    scheduler = DailyScheduler(
        service,
        ScheduleSettings(
            timezone=ZoneInfo("Asia/Shanghai"),
            windows={
                LabelType.PAST_24H: WindowSchedule(time(14, 30), time(15, 0)),
                LabelType.PAST_7D: WindowSchedule(time(14, 30), time(15, 0)),
                LabelType.PAST_30D: WindowSchedule(time(14, 30), time(15, 0)),
            },
            poll_seconds=30,
        ),
        status_path="unused.json",
        now_factory=lambda: now,
    )
    return scheduler, service


def test_scheduler_does_not_send_before_1430_beijing():
    scheduler, service = _scheduler(datetime(2026, 10, 27, 6, 29, 59, tzinfo=UTC))

    scheduler.tick()

    assert service.initial_calls == []
    assert service.reminder_calls == []
    assert service.recovery_calls == 1


def test_scheduler_sends_all_windows_at_1430_beijing():
    scheduler, service = _scheduler(datetime(2026, 10, 27, 6, 30, tzinfo=UTC))

    status = scheduler.tick()

    assert service.initial_calls == list(LabelType)
    assert service.reminder_calls == []
    assert status["daily_workflow_ids"] == {
        label.value: index for index, label in enumerate(LabelType, 1)
    }


def test_scheduler_checks_all_reminders_at_1500_beijing():
    scheduler, service = _scheduler(datetime(2026, 10, 27, 7, 0, tzinfo=UTC))

    status = scheduler.tick()

    assert service.initial_calls == list(LabelType)
    assert service.reminder_calls == list(LabelType)
    assert status["daily_workflow_ids"] == {
        LabelType.PAST_24H.value: 1,
        LabelType.PAST_7D.value: 2,
        LabelType.PAST_30D.value: 3,
    }


def test_scheduler_does_not_remind_before_1500_beijing():
    scheduler, service = _scheduler(datetime(2026, 10, 27, 6, 59, 59, tzinfo=UTC))

    scheduler.tick()

    assert service.reminder_calls == []
