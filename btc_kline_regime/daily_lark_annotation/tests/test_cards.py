from datetime import date
from decimal import Decimal

from daily_labeler.cards import build_initial_card, build_review_card
from daily_labeler.models import Candle, LabelType, RegimeState, Workflow, WorkflowStatus


def _workflow(**changes):
    values = {
        "id": 12,
        "as_of_date": date(2026, 8, 11),
        "label_type": LabelType.PAST_7D,
        "chat_id": "oc_test",
        "status": WorkflowStatus.PENDING_INITIAL,
    }
    values.update(changes)
    return Workflow(**values)


def test_initial_card_contains_ohlc_and_exactly_six_state_actions():
    candle = Candle(
        as_of_date=date(2026, 8, 11),
        window_start_date=date(2026, 8, 5),
        window_days=7,
        sample_count=7,
        open_price=Decimal("100"),
        high_price=Decimal("105"),
        low_price=Decimal("98"),
        close_price=Decimal("103"),
        volume=Decimal("10"),
        regime_state=None,
    )

    card = build_initial_card(_workflow(), candle)
    buttons = [
        button
        for element in card["elements"]
        if element["tag"] == "action"
        for button in element["actions"]
    ]

    assert len(buttons) == 6
    assert {button["value"]["state"] for button in buttons} == {
        state.value for state in RegimeState
    }
    assert {button["value"]["workflow_id"] for button in buttons} == {"12"}
    assert "2026-08-11" in card["elements"][0]["text"]["content"]
    assert "过去7天窗口" in card["header"]["title"]["content"]
    assert "2026-08-05" in card["elements"][0]["text"]["content"]


def test_review_card_provides_default_confirmation_and_six_replacements():
    workflow = _workflow(
        status=WorkflowStatus.PENDING_REVIEW,
        initial_state=RegimeState.CHOPPY_UP,
    )

    card = build_review_card(workflow)
    buttons = [
        button
        for element in card["elements"]
        if element["tag"] == "action"
        for button in element["actions"]
    ]

    assert len(buttons) == 7
    assert buttons[0]["value"]["operation"] == "confirm"
    assert buttons[0]["value"]["state"] == RegimeState.CHOPPY_UP.value
    assert "最后一次为准" in card["elements"][0]["text"]["content"]


def test_each_window_uses_a_distinct_header_background_for_both_stages():
    expected = {
        LabelType.PAST_24H: "green",
        LabelType.PAST_7D: "blue",
        LabelType.PAST_30D: "purple",
    }
    candle = Candle(
        as_of_date=date(2026, 8, 11),
        window_start_date=date(2026, 8, 11),
        window_days=1,
        sample_count=1,
        open_price=Decimal("100"),
        high_price=Decimal("105"),
        low_price=Decimal("98"),
        close_price=Decimal("103"),
        volume=Decimal("10"),
        regime_state=None,
    )

    for label_type, template in expected.items():
        initial_workflow = _workflow(label_type=label_type)
        review_workflow = _workflow(
            label_type=label_type,
            status=WorkflowStatus.PENDING_REVIEW,
            initial_state=RegimeState.CHOPPY_UP,
        )
        assert build_initial_card(initial_workflow, candle)["header"]["template"] == template
        assert build_review_card(review_workflow)["header"]["template"] == template
