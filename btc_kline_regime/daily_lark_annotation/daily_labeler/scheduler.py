from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .config import ScheduleSettings
from .models import LabelGroup, LabelType
from .service import DailyLabelService

LOGGER = logging.getLogger(__name__)


class DailyScheduler:
    def __init__(
        self,
        service: DailyLabelService,
        settings: ScheduleSettings,
        *,
        status_path: str | Path,
        now_factory: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.service = service
        self.settings = settings
        self.status_path = Path(status_path)
        self.now_factory = now_factory
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name="daily-scheduler", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=10)

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                status = self.tick()
            except Exception as exc:
                LOGGER.exception("daily labeling scheduler tick failed")
                status = {
                    "status": "error",
                    "checked_at": self.now_factory().isoformat(),
                    "error": str(exc),
                }
            _write_status(self.status_path, status)
            self.stop_event.wait(self.settings.poll_seconds)

    def tick(self) -> dict:
        checked_at = self.now_factory()
        status = {"status": "ok", "checked_at": checked_at.isoformat()}
        now = checked_at.astimezone(self.settings.timezone)
        group_workflow_ids = {}
        for group in self.settings.label_groups:
            if group == LabelGroup.B and now.date() < self.settings.group_b_start_date:
                continue
            workflow_ids = {}
            for label_type, window in self.settings.windows_for(group).items():
                if now.time() >= window.initial_time:
                    workflow = self.service.ensure_daily_card(label_type, label_group=group)
                    workflow_ids[label_type.value] = workflow.id if workflow else None
                if now.time() >= window.reminder_time:
                    self.service.ensure_initial_reminder(label_type, label_group=group)
            group_workflow_ids[group.value] = workflow_ids
        workflow_ids = group_workflow_ids.get(LabelGroup.A.value, {})
        status["group_workflow_ids"] = group_workflow_ids
        status["daily_workflow_ids"] = workflow_ids
        status["daily_workflow_id"] = workflow_ids.get(LabelType.PAST_7D.value)
        self.service.recover_pending_deliveries()
        return status


def status_is_healthy(path: str | Path, *, max_age_seconds: int = 180) -> bool:
    source = Path(path)
    if not source.exists():
        return False
    age = datetime.now(UTC).timestamp() - source.stat().st_mtime
    if age > max_age_seconds:
        return False
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return payload.get("status") == "ok"


def _write_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
