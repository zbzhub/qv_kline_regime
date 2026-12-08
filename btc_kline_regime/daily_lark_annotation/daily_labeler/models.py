from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any


class RegimeState(StrEnum):
    UNILATERAL_UP = "UNILATERAL_UP"
    CHOPPY_UP = "CHOPPY_UP"
    NARROW_RANGE = "NARROW_RANGE"
    WIDE_RANGE = "WIDE_RANGE"
    UNILATERAL_DOWN = "UNILATERAL_DOWN"
    CHOPPY_DOWN = "CHOPPY_DOWN"


class LabelType(StrEnum):
    PAST_24H = "PAST_24H"
    PAST_7D = "PAST_7D"
    PAST_30D = "PAST_30D"


class LabelGroup(StrEnum):
    A = "A"
    B = "B"


LABEL_TYPE_NAMES = {
    LabelType.PAST_24H: "过去24小时窗口",
    LabelType.PAST_7D: "过去7天窗口",
    LabelType.PAST_30D: "过去30天窗口",
}

LABEL_TYPE_DAYS = {
    LabelType.PAST_24H: 1,
    LabelType.PAST_7D: 7,
    LabelType.PAST_30D: 30,
}


STATE_LABELS = {
    RegimeState.UNILATERAL_UP: "\u5355\u8fb9\u4e0a\u6da8",
    RegimeState.CHOPPY_UP: "\u9707\u8361\u4e0a\u6da8",
    RegimeState.NARROW_RANGE: "\u7a84\u5e45\u9707\u8361",
    RegimeState.WIDE_RANGE: "\u5bbd\u5e45\u9707\u8361",
    RegimeState.UNILATERAL_DOWN: "\u5355\u8fb9\u4e0b\u8dcc",
    RegimeState.CHOPPY_DOWN: "\u9707\u8361\u4e0b\u8dcc",
}


class WorkflowStatus(StrEnum):
    PENDING_INITIAL = "PENDING_INITIAL"
    PENDING_REVIEW = "PENDING_REVIEW"
    COMPLETED = "COMPLETED"


@dataclass(frozen=True)
class Candle:
    as_of_date: date
    window_start_date: date
    window_days: int
    sample_count: int
    open_price: Decimal
    high_price: Decimal
    low_price: Decimal
    close_price: Decimal
    volume: Decimal
    regime_state: RegimeState | None


@dataclass(frozen=True)
class Workflow:
    id: int
    as_of_date: date
    label_type: LabelType
    chat_id: str
    status: WorkflowStatus
    initial_state: RegimeState | None = None
    final_state: RegimeState | None = None
    initial_operator_open_id: str | None = None
    review_operator_open_id: str | None = None
    initial_assignment_message_id: str | None = None
    initial_message_id: str | None = None
    initial_reminder_message_id: str | None = None
    review_message_id: str | None = None
    initial_notice_message_id: str | None = None
    review_notice_message_id: str | None = None
    review_revision: int = 0
    review_notice_revision: int = 0
    label_group: LabelGroup = LabelGroup.A


@dataclass(frozen=True)
class CardAction:
    action: str
    stage: str | None
    operation: str | None
    workflow_id: int | None
    state: RegimeState | None
    chat_id: str
    message_id: str
    operator_open_id: str
    token: str

    @classmethod
    def from_sdk_event(cls, data: Any) -> CardAction:
        event = data.event
        value = event.action.value or {}
        raw_workflow_id = value.get("workflow_id")
        raw_state = value.get("state")
        return cls(
            action=str(value.get("action", "")),
            stage=_optional_text(value.get("stage")),
            operation=_optional_text(value.get("operation")),
            workflow_id=int(raw_workflow_id) if raw_workflow_id is not None else None,
            state=RegimeState(str(raw_state)) if raw_state else None,
            chat_id=str(event.context.open_chat_id or ""),
            message_id=str(event.context.open_message_id or ""),
            operator_open_id=str(event.operator.open_id or ""),
            token=str(event.token or ""),
        )


@dataclass(frozen=True)
class ActionResult:
    accepted: bool
    workflow: Workflow
    selected_state: RegimeState | None
    previous_state: RegimeState | None
    reason: str
    stable_row_updated: bool = False


def state_label(state: RegimeState | None) -> str:
    return STATE_LABELS[state] if state is not None else "\u672a\u6807\u6ce8"


def label_type_name(label_type: LabelType) -> str:
    return LABEL_TYPE_NAMES[label_type]


def label_title(label_type: LabelType, label_group: LabelGroup = LabelGroup.A) -> str:
    prefix = "B组对照｜" if label_group == LabelGroup.B else "A组｜"
    return f"{prefix}BTC {label_type_name(label_type)}的K线形态标注"


def _optional_text(value: Any) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None
