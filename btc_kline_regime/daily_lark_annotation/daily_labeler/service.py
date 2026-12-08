from __future__ import annotations

import logging
import threading
from concurrent.futures import Executor, ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from typing import Any

from .cards import build_connection_test_card, build_initial_card, build_review_card
from .database import WorkflowRepository
from .lark_api import LarkApi, mention, text
from .models import (
    CardAction,
    LabelGroup,
    LabelType,
    Workflow,
    WorkflowStatus,
    label_title,
    label_type_name,
    state_label,
)

LOGGER = logging.getLogger(__name__)


class DailyLabelService:
    def __init__(
        self,
        repository: WorkflowRepository,
        lark: LarkApi,
        *,
        executor: Executor | None = None,
        now_factory=lambda: datetime.now(UTC),
    ):
        self.repository = repository
        self.lark = lark
        self.executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix="lark")
        self.now_factory = now_factory
        self._delivery_lock = threading.Lock()

    def ensure_daily_card(
        self,
        label_type: LabelType = LabelType.PAST_7D,
        as_of_date: date | None = None,
        *,
        label_group: LabelGroup = LabelGroup.A,
    ) -> Workflow | None:
        target_date = as_of_date or (self.now_factory().date() - timedelta(days=1))
        item = self.repository.get_or_create_workflow(
            target_date,
            self.lark.settings.chat_id,
            label_type=label_type,
            label_group=label_group,
        )
        if item is None:
            LOGGER.debug(
                "daily label card skipped for %s %s: K-line missing or already labeled",
                target_date,
                label_type.value,
            )
            return None
        workflow, candle = item
        return self._deliver_initial_workflow(workflow, candle)

    def ensure_initial_reminder(
        self, label_type: LabelType = LabelType.PAST_7D, *, label_group: LabelGroup = LabelGroup.A
    ) -> None:
        for workflow in self.repository.pending_initial_reminders(label_type, label_group):
            try:
                self._deliver_initial_reminder(workflow)
            except Exception:
                LOGGER.exception("failed to send initial reminder: workflow=%s", workflow.id)

    def send_connection_test_card(self) -> str:
        return self.lark.send_card(
            build_connection_test_card(),
            idempotency_key=f"connection-test:{self.now_factory().isoformat()}",
        )

    def handle_sdk_callback(self, data: Any) -> dict:
        try:
            action = CardAction.from_sdk_event(data)
            return self.handle_action(action)
        except Exception:
            LOGGER.exception("failed to process Lark card callback")
            return _toast(
                "error",
                "\u64cd\u4f5c\u5904\u7406\u5931\u8d25\uff0c\u8bf7\u7a0d\u540e\u91cd\u8bd5",
            )

    def handle_action(self, action: CardAction) -> dict:
        LOGGER.info(
            "card callback received: action=%s stage=%s workflow=%s operator=%s",
            action.action,
            action.stage,
            action.workflow_id,
            action.operator_open_id,
        )
        if action.chat_id != self.lark.settings.chat_id:
            return _toast(
                "error",
                "\u8be5\u5361\u7247\u4e0d\u5c5e\u4e8e\u5df2\u914d\u7f6e\u7684\u6807\u6ce8\u7fa4",
            )
        if action.action == "connection_test":
            if action.state is None:
                return _toast("error", "\u6d4b\u8bd5\u5f62\u6001\u7f3a\u5931")
            self.executor.submit(self._announce_test_action, action)
            return _toast("success", f"\u56de\u8c03\u6210\u529f\uff1a{state_label(action.state)}")
        if action.action != "daily_label" or action.workflow_id is None or action.state is None:
            return _toast("error", "\u65e0\u6cd5\u8bc6\u522b\u8be5\u5361\u7247\u64cd\u4f5c")
        if (
            action.stage == "review"
            and action.operator_open_id != self.lark.settings.reviewer_open_id
        ):
            return _toast(
                "error",
                "\u4ec5\u6307\u5b9a\u5ba1\u6838\u4eba\u53ef\u64cd\u4f5c\u8be5\u5ba1\u6838\u5361\u7247",
            )
        if action.stage == "initial":
            result = self.repository.apply_initial(action)
        elif action.stage == "review":
            result = self.repository.apply_review(action)
        else:
            return _toast("error", "\u65e0\u6cd5\u8bc6\u522b\u6807\u6ce8\u9636\u6bb5")
        if not result.accepted:
            LOGGER.info(
                "card callback rejected: workflow=%s reason=%s",
                result.workflow.id,
                result.reason,
            )
            return _toast(
                "warning",
                "\u8be5\u9636\u6bb5\u5df2\u7531\u5176\u4ed6\u7528\u6237\u5b8c\u6210",
            )
        self.executor.submit(self.deliver_workflow, result.workflow.id)
        LOGGER.info(
            "card callback applied: workflow=%s stage=%s state=%s",
            result.workflow.id,
            action.stage,
            action.state.value,
        )
        if action.stage == "initial":
            message = f"\u521d\u6807\u5df2\u63d0\u4ea4\uff1a{state_label(action.state)}"
            return _toast("success", message)
        if result.reason in {"review_revised", "review_reconfirmed"}:
            message = f"\u5ba1\u6838\u7ed3\u679c\u5df2\u66f4\u65b0\uff1a{state_label(action.state)}"
            return _toast("success", message)
        return _toast("success", f"\u5ba1\u6838\u5df2\u5b8c\u6210\uff1a{state_label(action.state)}")

    def recover_pending_deliveries(self) -> None:
        for workflow in self.repository.pending_deliveries():
            try:
                self.deliver_workflow(workflow.id)
            except Exception:
                LOGGER.exception("failed to recover workflow delivery: %s", workflow.id)

    def deliver_workflow(self, workflow_id: int) -> None:
        with self._delivery_lock:
            workflow = self.repository.get_workflow(workflow_id)
            if workflow.status == WorkflowStatus.PENDING_INITIAL:
                candle = self.repository.get_candle(
                    workflow.as_of_date,
                    workflow.label_type,
                )
                self._deliver_initial_workflow(workflow, candle)
            elif workflow.status == WorkflowStatus.PENDING_REVIEW:
                workflow = self._deliver_initial_notice(workflow)
                self._deliver_review_card(workflow)
            elif workflow.status == WorkflowStatus.COMPLETED:
                self._deliver_review_notice(workflow)

    def _deliver_initial_workflow(self, workflow: Workflow, candle) -> Workflow:
        workflow = self._deliver_initial_assignment(workflow)
        if workflow.initial_message_id:
            return workflow
        message_id = self.lark.send_card(
            build_initial_card(workflow, candle),
            idempotency_key=f"initial-card:{workflow.id}",
        )
        workflow = self.repository.set_message_id(workflow.id, "initial", message_id)
        LOGGER.info(
            "initial label card sent: workflow=%s date=%s",
            workflow.id,
            workflow.as_of_date,
        )
        return workflow

    def _deliver_initial_assignment(self, workflow: Workflow) -> Workflow:
        if workflow.initial_assignment_message_id:
            return workflow
        message_id = self.lark.send_post(
            title=f"{label_title(workflow.label_type, workflow.label_group)}初标",
            content=[
                mention(self.lark.settings.initial_assignee_open_id),
                text(
                    f" \u8bf7\u5b8c\u6210 {workflow.as_of_date.isoformat()} UTC "
                    f"BTC {label_type_name(workflow.label_type)}K线形态选择。"
                ),
            ],
            idempotency_key=f"initial-assignment:{workflow.id}",
        )
        return self.repository.set_message_id(workflow.id, "initial_assignment", message_id)

    def _deliver_initial_reminder(self, workflow: Workflow) -> Workflow:
        if workflow.initial_reminder_message_id:
            return workflow
        message_id = self.lark.send_post(
            title=f"{label_title(workflow.label_type, workflow.label_group)}初标超时提醒",
            content=[
                mention("all"),
                text(
                    f" {workflow.as_of_date.isoformat()} UTC BTC "
                    f"{label_type_name(workflow.label_type)}K线形态尚未完成初标，"
                    "请尽快在卡片中选择。"
                ),
            ],
            idempotency_key=f"initial-reminder:{workflow.id}",
        )
        workflow = self.repository.set_message_id(
            workflow.id,
            "initial_reminder",
            message_id,
        )
        LOGGER.info("initial reminder sent: workflow=%s", workflow.id)
        return workflow

    def _deliver_initial_notice(self, workflow: Workflow) -> Workflow:
        if workflow.initial_notice_message_id:
            return workflow
        message_id = self.lark.send_post(
            title=label_title(workflow.label_type, workflow.label_group),
            content=[
                mention(self.lark.settings.reviewer_open_id),
                text(
                    f" \u8bf7\u786e\u8ba4 {workflow.as_of_date.isoformat()} UTC "
                    f"BTC {label_type_name(workflow.label_type)}K线形态，初标结果："
                    f"{state_label(workflow.initial_state)}\u3002"
                ),
            ],
            idempotency_key=f"initial-notice:{workflow.id}",
        )
        return self.repository.set_message_id(workflow.id, "initial_notice", message_id)

    def _deliver_review_card(self, workflow: Workflow) -> Workflow:
        if workflow.review_message_id:
            return workflow
        message_id = self.lark.send_card(
            build_review_card(workflow),
            idempotency_key=f"review-card:{workflow.id}",
        )
        return self.repository.set_message_id(workflow.id, "review", message_id)

    def _deliver_review_notice(self, workflow: Workflow) -> Workflow:
        if workflow.review_notice_revision >= workflow.review_revision:
            return workflow
        detail = (
            f"{workflow.as_of_date.isoformat()} {label_type_name(workflow.label_type)}"
            "最新审核结果："
            f"{state_label(workflow.final_state)}\uff0c\u6570\u636e\u5e93\u5df2\u540c\u6b65\u3002"
            "\u5982\u9700\u4fee\u6b63\uff0c\u53ef\u5728\u539f\u5ba1\u6838\u5361\u518d\u6b21\u9009\u62e9\uff0c"
            "\u4ee5\u6700\u540e\u4e00\u6b21\u4e3a\u51c6\u3002"
        )
        message_id = self.lark.send_post(
            title=f"{label_title(workflow.label_type, workflow.label_group)}审核",
            content=[mention(workflow.review_operator_open_id or ""), text(" " + detail)],
            idempotency_key=f"review-notice:{workflow.id}:{workflow.review_revision}",
        )
        return self.repository.set_message_id(workflow.id, "review_notice", message_id)

    def _announce_test_action(self, action: CardAction) -> None:
        self.lark.send_post(
            title="BTC \u65e5K\u6807\u6ce8\u670d\u52a1\u8054\u8c03",
            content=[
                mention(action.operator_open_id),
                text(
                    " \u5b8c\u6210\u4e86\u6309\u94ae\u56de\u8c03\u6d4b\u8bd5\uff0c"
                    f"\u9009\u62e9\uff1a{state_label(action.state)}\u3002"
                    "\u672c\u6b21\u4e0d\u5199\u5165\u5f62\u6001\u8868\u3002"
                ),
            ],
            idempotency_key=(
                f"test-notice:{action.token or action.message_id}:{action.operator_open_id}"
            ),
        )
        LOGGER.info(
            "connection test notice sent: operator=%s state=%s",
            action.operator_open_id,
            action.state.value,
        )


def _toast(level: str, content: str) -> dict:
    return {"toast": {"type": level, "content": content}}
