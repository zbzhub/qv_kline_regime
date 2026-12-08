from __future__ import annotations

from datetime import date

from .models import (
    Candle,
    LabelType,
    RegimeState,
    Workflow,
    WorkflowStatus,
    label_title,
    label_type_name,
    state_label,
)

WINDOW_CARD_TEMPLATES = {
    LabelType.PAST_24H: "green",
    LabelType.PAST_7D: "blue",
    LabelType.PAST_30D: "purple",
}


def build_initial_card(workflow: Workflow, candle: Candle) -> dict:
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": WINDOW_CARD_TEMPLATES[workflow.label_type],
            "title": {
                "tag": "plain_text",
                "content": f"{label_title(workflow.label_type, workflow.label_group)}初标",
            },
        },
        "elements": [
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": _candle_markdown(candle)
                    + "\n\n**\u8bf7\u9009\u62e9\u5f53\u65e5\u5f62\u6001**\uff0c"
                    "\u7b2c\u4e00\u6b21\u6709\u6548\u70b9\u51fb\u540e"
                    "\u8fdb\u5165\u5ba1\u6838\u3002\n"
                    f"请按 **{label_type_name(workflow.label_type)}** 的整体走势判断。",
                },
            },
            *_state_action_rows(workflow, stage="initial"),
        ],
    }


def build_review_card(workflow: Workflow) -> dict:
    initial = workflow.initial_state
    if initial is None:
        raise ValueError("review card requires an initial state")
    confirm = {
        "tag": "button",
        "type": "primary",
        "text": {
            "tag": "plain_text",
            "content": f"\u786e\u8ba4\uff1a{state_label(initial)}",
        },
        "value": _action_value(workflow, stage="review", state=initial, operation="confirm"),
    }
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": WINDOW_CARD_TEMPLATES[workflow.label_type],
            "title": {
                "tag": "plain_text",
                "content": f"{label_title(workflow.label_type, workflow.label_group)}审核",
            },
        },
        "elements": [
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": (
                        f"**\u65e5\u671f**\uff1a{workflow.as_of_date.isoformat()}\n"
                        f"**观察口径**：{label_type_name(workflow.label_type)}\n"
                        f"**\u521d\u6807\u7ed3\u679c**\uff1a{state_label(initial)}\n\n"
                        "\u7ed3\u679c\u6b63\u786e\u8bf7\u76f4\u63a5\u786e\u8ba4\uff1b\u9700\u4fee\u6539\u65f6\u70b9\u51fb\u4e0b\u65b9\u5176\u4ed6\u5f62\u6001\u3002\n"
                        "\u5982\u679c\u70b9\u9519\uff0c\u53ef\u518d\u6b21\u9009\u62e9\uff0c**\u4ee5\u6700\u540e\u4e00\u6b21\u4e3a\u51c6**\u3002"
                    ),
                },
            },
            {"tag": "action", "actions": [confirm]},
            *_state_action_rows(workflow, stage="review"),
        ],
    }


def build_connection_test_card() -> dict:
    workflow = Workflow(
        id=0,
        as_of_date=date.today(),
        label_type=LabelType.PAST_7D,
        chat_id="test",
        status=WorkflowStatus.PENDING_INITIAL,
    )
    rows = _state_action_rows(workflow, stage="test", action="connection_test")
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": "green",
            "title": {
                "tag": "plain_text",
                "content": "BTC \u65e5K\u6807\u6ce8\u670d\u52a1\u8054\u8c03",
            },
        },
        "elements": [
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": (
                        "\u8bf7\u70b9\u51fb\u4efb\u610f\u5f62\u6001\u3002"
                        "\u670d\u52a1\u6536\u5230\u56de\u8c03\u540e\u4f1a\u5728\u7fa4\u91cc"
                        "\u53d1\u9001\u4e00\u6761\u786e\u8ba4\u6d88\u606f\uff0c"
                        "\u4e0d\u4f1a\u5199\u5165\u5f62\u6001\u8868\u3002"
                    ),
                },
            },
            *rows,
        ],
    }


def _state_action_rows(
    workflow: Workflow,
    *,
    stage: str,
    action: str = "daily_label",
) -> list[dict]:
    states = list(RegimeState)
    rows = []
    for offset in range(0, len(states), 3):
        buttons = []
        for state in states[offset : offset + 3]:
            button = {
                "tag": "button",
                "text": {"tag": "plain_text", "content": state_label(state)},
                "value": _action_value(
                    workflow,
                    stage=stage,
                    state=state,
                    operation="select",
                    action=action,
                ),
            }
            if state == RegimeState.UNILATERAL_UP:
                button["type"] = "primary"
            elif state == RegimeState.UNILATERAL_DOWN:
                button["type"] = "danger"
            buttons.append(button)
        rows.append({"tag": "action", "actions": buttons})
    return rows


def _action_value(
    workflow: Workflow,
    *,
    stage: str,
    state: RegimeState,
    operation: str,
    action: str = "daily_label",
) -> dict[str, str]:
    value = {
        "action": action,
        "stage": stage,
        "state": state.value,
        "operation": operation,
    }
    if workflow.id:
        value["workflow_id"] = str(workflow.id)
        value["as_of_date"] = workflow.as_of_date.isoformat()
    return value


def _candle_markdown(candle: Candle) -> str:
    change = ((candle.close_price / candle.open_price) - 1) * 100
    amplitude = ((candle.high_price / candle.low_price) - 1) * 100
    return (
        f"**观察区间**：{candle.window_start_date.isoformat()} 至 "
        f"{candle.as_of_date.isoformat()} (UTC)\n"
        f"**有效K线**：{candle.sample_count} / {candle.window_days} 根\n"
        f"**区间开/高/低/收**：{candle.open_price:.2f} / {candle.high_price:.2f} / "
        f"{candle.low_price:.2f} / {candle.close_price:.2f}\n"
        f"**区间涨跌幅**：{change:+.2f}%　**高低振幅**：{amplitude:.2f}%"
    )
