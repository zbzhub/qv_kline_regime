from concurrent.futures import Future
from dataclasses import replace
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

from daily_labeler.models import (
    ActionResult,
    Candle,
    CardAction,
    LabelType,
    RegimeState,
    Workflow,
    WorkflowStatus,
)
from daily_labeler.service import DailyLabelService


class ImmediateExecutor:
    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
            raise
        return future


class FakeLark:
    def __init__(self):
        self.settings = SimpleNamespace(
            chat_id="oc_test",
            initial_assignee_open_id="ou_evan",
            reviewer_open_id="ou_mars",
        )
        self.cards = []
        self.posts = []

    def send_card(self, card, *, idempotency_key):
        self.cards.append((card, idempotency_key))
        return f"om_card_{len(self.cards)}"

    def send_post(self, *, title, content, idempotency_key):
        self.posts.append((title, content, idempotency_key))
        return f"om_post_{len(self.posts)}"


class FakeRepository:
    def __init__(self, workflow, candle=None):
        self.workflow = workflow
        self.candle = candle
        self.reject = False

    def get_or_create_workflow(self, *_args, **_kwargs):
        return (self.workflow, self.candle) if self.candle else None

    def get_workflow(self, _workflow_id):
        return self.workflow

    def get_candle(self, _as_of_date, _label_type):
        return self.candle

    def set_message_id(self, _workflow_id, kind, message_id):
        field = {
            "initial_assignment": "initial_assignment_message_id",
            "initial": "initial_message_id",
            "initial_reminder": "initial_reminder_message_id",
            "review": "review_message_id",
            "initial_notice": "initial_notice_message_id",
            "review_notice": "review_notice_message_id",
        }[kind]
        changes = {field: message_id}
        if kind == "review_notice":
            changes["review_notice_revision"] = self.workflow.review_revision
        self.workflow = replace(self.workflow, **changes)
        return self.workflow

    def pending_deliveries(self):
        return []

    def pending_initial_reminders(self, _label_type, _label_group):
        return [self.workflow]

    def apply_initial(self, action):
        if self.reject:
            return ActionResult(
                False,
                self.workflow,
                action.state,
                None,
                "stage_already_completed",
            )
        self.workflow = replace(
            self.workflow,
            status=WorkflowStatus.PENDING_REVIEW,
            initial_state=action.state,
            initial_operator_open_id=action.operator_open_id,
        )
        return ActionResult(True, self.workflow, action.state, None, "initial_accepted", True)

    def apply_review(self, action):
        is_revision = self.workflow.status == WorkflowStatus.COMPLETED
        previous = self.workflow.final_state or self.workflow.initial_state
        changed = previous != action.state
        self.workflow = replace(
            self.workflow,
            status=WorkflowStatus.COMPLETED,
            final_state=action.state,
            review_operator_open_id=action.operator_open_id,
            review_revision=self.workflow.review_revision + 1,
        )
        return ActionResult(
            True,
            self.workflow,
            action.state,
            previous,
            (
                "review_revised"
                if is_revision and changed
                else "review_reconfirmed"
                if is_revision
                else "review_changed"
                if changed
                else "review_confirmed"
            ),
            changed,
        )


def _workflow(**changes):
    values = {
        "id": 8,
        "as_of_date": date(2026, 8, 11),
        "label_type": LabelType.PAST_7D,
        "chat_id": "oc_test",
        "status": WorkflowStatus.PENDING_INITIAL,
        "initial_message_id": "om_initial",
    }
    values.update(changes)
    return Workflow(**values)


def _candle():
    return Candle(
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


def _action(
    stage,
    state=RegimeState.CHOPPY_UP,
    action="daily_label",
    operator_open_id=None,
):
    return CardAction(
        action=action,
        stage=stage,
        operation="select",
        workflow_id=8 if action == "daily_label" else None,
        state=state,
        chat_id="oc_test",
        message_id="om_initial" if stage == "initial" else "om_review",
        operator_open_id=operator_open_id or ("ou_mars" if stage == "review" else "ou_user"),
        token="callback-token",
    )


def test_initial_click_posts_group_notice_and_sends_review_card():
    repository = FakeRepository(_workflow(), _candle())
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    response = service.handle_action(_action("initial"))

    assert response["toast"]["type"] == "success"
    assert len(lark.posts) == 1
    assert len(lark.cards) == 1
    assert repository.workflow.status == WorkflowStatus.PENDING_REVIEW
    assert repository.workflow.review_message_id == "om_card_1"
    assert lark.posts[0][1][0]["user_id"] == "ou_mars"


def test_daily_start_mentions_evan_before_sending_initial_card():
    repository = FakeRepository(_workflow(initial_message_id=None), _candle())
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    workflow = service.ensure_daily_card(LabelType.PAST_7D, date(2026, 8, 11))

    assert workflow.initial_assignment_message_id == "om_post_1"
    assert workflow.initial_message_id == "om_card_1"
    assert lark.posts[0][1][0]["user_id"] == "ou_evan"
    assert lark.posts[0][0] == "A组｜BTC 过去7天窗口的K线形态标注初标"


def test_30d_workflow_uses_distinct_notification_name():
    repository = FakeRepository(
        _workflow(label_type=LabelType.PAST_30D, initial_message_id=None),
        _candle(),
    )
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    workflow = service.ensure_daily_card(LabelType.PAST_30D, date(2026, 8, 11))

    assert workflow.label_type == LabelType.PAST_30D
    assert lark.posts[0][0] == "A组｜BTC 过去30天窗口的K线形态标注初标"
    assert lark.cards[0][0]["header"]["title"]["content"] == (
        "A组｜BTC 过去30天窗口的K线形态标注初标"
    )


def test_half_hour_reminder_mentions_everyone():
    repository = FakeRepository(_workflow(), _candle())
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    service.ensure_initial_reminder()

    assert repository.workflow.initial_reminder_message_id == "om_post_1"
    assert lark.posts[0][1][0]["user_id"] == "all"


def test_duplicate_initial_click_does_not_send_group_message_or_review_card():
    repository = FakeRepository(_workflow(), _candle())
    repository.reject = True
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    response = service.handle_action(_action("initial"))

    assert response["toast"]["type"] == "warning"
    assert lark.posts == []
    assert lark.cards == []


def test_review_confirmation_posts_result_message():
    repository = FakeRepository(
        _workflow(
            status=WorkflowStatus.PENDING_REVIEW,
            initial_state=RegimeState.CHOPPY_UP,
            initial_operator_open_id="ou_initial",
            initial_notice_message_id="om_notice",
            review_message_id="om_review",
        )
    )
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    response = service.handle_action(_action("review"))

    assert response["toast"]["type"] == "success"
    assert len(lark.posts) == 1
    assert repository.workflow.status == WorkflowStatus.COMPLETED
    assert repository.workflow.review_notice_message_id == "om_post_1"


def test_reviewer_can_correct_a_completed_review_from_the_original_card():
    repository = FakeRepository(
        _workflow(
            status=WorkflowStatus.COMPLETED,
            initial_state=RegimeState.CHOPPY_UP,
            final_state=RegimeState.CHOPPY_UP,
            review_operator_open_id="ou_mars",
            review_message_id="om_review",
            review_notice_message_id="om_old_notice",
            review_revision=1,
            review_notice_revision=1,
        )
    )
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    response = service.handle_action(_action("review", RegimeState.WIDE_RANGE))

    assert response["toast"] == {"type": "success", "content": "审核结果已更新：宽幅震荡"}
    assert repository.workflow.final_state == RegimeState.WIDE_RANGE
    assert repository.workflow.review_revision == 2
    assert repository.workflow.review_notice_revision == 2
    assert repository.workflow.review_notice_message_id == "om_post_1"
    assert lark.posts[0][2] == "review-notice:8:2"


def test_non_reviewer_cannot_operate_review_card():
    repository = FakeRepository(
        _workflow(
            status=WorkflowStatus.PENDING_REVIEW,
            initial_state=RegimeState.CHOPPY_UP,
            review_message_id="om_review",
        )
    )
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    response = service.handle_action(
        _action("review", operator_open_id="ou_someone_else")
    )

    assert response["toast"]["type"] == "error"
    assert repository.workflow.status == WorkflowStatus.PENDING_REVIEW
    assert lark.posts == []


def test_connection_test_click_posts_message_without_workflow_write():
    repository = FakeRepository(_workflow())
    lark = FakeLark()
    service = DailyLabelService(repository, lark, executor=ImmediateExecutor())

    response = service.handle_action(_action("test", action="connection_test"))

    assert response["toast"]["type"] == "success"
    assert len(lark.posts) == 1
    assert lark.posts[0][2].startswith("test-notice:")
