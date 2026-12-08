from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import psycopg
from psycopg.rows import dict_row

from .config import DatabaseSettings
from .models import (
    LABEL_TYPE_DAYS,
    ActionResult,
    Candle,
    CardAction,
    LabelGroup,
    LabelType,
    RegimeState,
    Workflow,
    WorkflowStatus,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_manual_window (
    as_of_date date PRIMARY KEY
        REFERENCES public.quant_btc_kline_regime_stable(as_of_date),
    regime_24h varchar(32),
    regime_30d varchar(32),
    regime_24h_updated_at timestamptz,
    regime_30d_updated_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_btc_manual_window_regime_24h CHECK (
        regime_24h IS NULL OR regime_24h IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_manual_window_regime_30d CHECK (
        regime_30d IS NULL OR regime_30d IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    )
);

CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_lark_workflow (
    id bigserial PRIMARY KEY,
    as_of_date date NOT NULL
        REFERENCES public.quant_btc_kline_regime_stable(as_of_date),
    label_type varchar(16) NOT NULL DEFAULT 'PAST_7D',
    label_group varchar(1) NOT NULL DEFAULT 'A',
    chat_id text NOT NULL,
    status varchar(24) NOT NULL DEFAULT 'PENDING_INITIAL',
    initial_state varchar(32),
    final_state varchar(32),
    initial_operator_open_id text,
    review_operator_open_id text,
    initial_assignment_message_id text,
    initial_message_id text,
    initial_reminder_message_id text,
    review_message_id text,
    initial_notice_message_id text,
    review_notice_message_id text,
    review_revision integer NOT NULL DEFAULT 0,
    review_notice_revision integer NOT NULL DEFAULT 0,
    initial_labeled_at timestamptz,
    reviewed_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_btc_lark_workflow_status CHECK (
        status IN ('PENDING_INITIAL', 'PENDING_REVIEW', 'COMPLETED')
    ),
    CONSTRAINT ck_btc_lark_workflow_label_type CHECK (
        label_type IN ('PAST_24H', 'PAST_7D', 'PAST_30D')
    ),
    CONSTRAINT ck_btc_lark_workflow_initial_state CHECK (
        initial_state IS NULL OR initial_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_lark_workflow_final_state CHECK (
        final_state IS NULL OR final_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT uq_btc_lark_workflow_date_type_group UNIQUE (as_of_date, label_type, label_group)
);

CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_lark_audit (
    id bigserial PRIMARY KEY,
    workflow_id bigint NOT NULL
        REFERENCES public.quant_btc_kline_regime_lark_workflow(id),
    as_of_date date NOT NULL,
    label_type varchar(16) NOT NULL DEFAULT 'PAST_7D',
    label_group varchar(1) NOT NULL DEFAULT 'A',
    stage varchar(16) NOT NULL,
    operation varchar(16) NOT NULL,
    selected_state varchar(32),
    previous_state varchar(32),
    applied boolean NOT NULL,
    result_reason varchar(64) NOT NULL,
    operator_open_id text NOT NULL,
    source_message_id text,
    callback_token text,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT ck_btc_lark_audit_stage CHECK (stage IN ('INITIAL', 'REVIEW')),
    CONSTRAINT ck_btc_lark_audit_label_type CHECK (
        label_type IN ('PAST_24H', 'PAST_7D', 'PAST_30D')
    ),
    CONSTRAINT ck_btc_lark_audit_operation CHECK (
        operation IN ('SELECT', 'CONFIRM', 'UNKNOWN')
    )
);

CREATE INDEX IF NOT EXISTS idx_btc_lark_workflow_status_date
    ON public.quant_btc_kline_regime_lark_workflow(status, as_of_date DESC);
CREATE INDEX IF NOT EXISTS idx_btc_lark_audit_date
    ON public.quant_btc_kline_regime_lark_audit(as_of_date DESC, created_at DESC);

COMMENT ON TABLE public.quant_btc_kline_regime_manual_window IS
    'BTC人工标注的过去24小时与过去30天窗口形态，每个UTC日期一条。';
COMMENT ON COLUMN public.quant_btc_kline_regime_manual_window.regime_24h IS
    '基于截至as_of_date的过去24小时已闭合K线人工审核结果。';
COMMENT ON COLUMN public.quant_btc_kline_regime_manual_window.regime_30d IS
    '基于截至as_of_date的过去30个已闭合日K人工审核结果。';

COMMENT ON TABLE public.quant_btc_kline_regime_lark_workflow IS
    'Two-stage daily BTC K-line labeling workflow sent through Lark.';
COMMENT ON TABLE public.quant_btc_kline_regime_lark_audit IS
    'Append-only audit records for accepted and rejected Lark label actions.';

ALTER TABLE public.quant_btc_kline_regime_lark_workflow
    ADD COLUMN IF NOT EXISTS label_type varchar(16) NOT NULL DEFAULT 'PAST_7D',
    ADD COLUMN IF NOT EXISTS label_group varchar(1) NOT NULL DEFAULT 'A',
    ADD COLUMN IF NOT EXISTS initial_assignment_message_id text,
    ADD COLUMN IF NOT EXISTS initial_reminder_message_id text,
    ADD COLUMN IF NOT EXISTS review_revision integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS review_notice_revision integer NOT NULL DEFAULT 0;

ALTER TABLE public.quant_btc_kline_regime_lark_audit
    ADD COLUMN IF NOT EXISTS label_type varchar(16) NOT NULL DEFAULT 'PAST_7D',
    ADD COLUMN IF NOT EXISTS label_group varchar(1) NOT NULL DEFAULT 'A';

ALTER TABLE public.quant_btc_kline_regime_lark_workflow
    DROP CONSTRAINT IF EXISTS quant_btc_kline_regime_lark_workflow_as_of_date_key,
    DROP CONSTRAINT IF EXISTS uq_btc_lark_workflow_date_type;

DO $$
DECLARE
    legacy_unique_name text;
BEGIN
    FOR legacy_unique_name IN
        SELECT constraint_row.conname
        FROM pg_constraint AS constraint_row
        JOIN pg_attribute AS attribute_row
          ON attribute_row.attrelid = constraint_row.conrelid
         AND attribute_row.attnum = constraint_row.conkey[1]
        WHERE constraint_row.conrelid =
              'public.quant_btc_kline_regime_lark_workflow'::regclass
          AND constraint_row.contype = 'u'
          AND array_length(constraint_row.conkey, 1) = 1
          AND attribute_row.attname = 'as_of_date'
    LOOP
        EXECUTE format(
            'ALTER TABLE public.quant_btc_kline_regime_lark_workflow '
            'DROP CONSTRAINT %I',
            legacy_unique_name
        );
    END LOOP;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_btc_lark_workflow_label_type'
          AND conrelid = 'public.quant_btc_kline_regime_lark_workflow'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_lark_workflow
            ADD CONSTRAINT ck_btc_lark_workflow_label_type CHECK (
                label_type IN ('PAST_24H', 'PAST_7D', 'PAST_30D')
            );
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'uq_btc_lark_workflow_date_type_group'
          AND conrelid = 'public.quant_btc_kline_regime_lark_workflow'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_lark_workflow
            ADD CONSTRAINT uq_btc_lark_workflow_date_type_group
            UNIQUE (as_of_date, label_type, label_group);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_btc_lark_audit_label_type'
          AND conrelid = 'public.quant_btc_kline_regime_lark_audit'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_lark_audit
            ADD CONSTRAINT ck_btc_lark_audit_label_type CHECK (
                label_type IN ('PAST_24H', 'PAST_7D', 'PAST_30D')
            );
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_btc_lark_workflow_group'
          AND conrelid = 'public.quant_btc_kline_regime_lark_workflow'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_lark_workflow
            ADD CONSTRAINT ck_btc_lark_workflow_group CHECK (label_group IN ('A', 'B'));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_btc_lark_audit_group'
          AND conrelid = 'public.quant_btc_kline_regime_lark_audit'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_lark_audit
            ADD CONSTRAINT ck_btc_lark_audit_group CHECK (label_group IN ('A', 'B'));
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_btc_lark_workflow_type_status_date
    ON public.quant_btc_kline_regime_lark_workflow(
        label_type, status, as_of_date DESC
    );
CREATE INDEX IF NOT EXISTS idx_btc_lark_audit_type_date
    ON public.quant_btc_kline_regime_lark_audit(
        label_type, as_of_date DESC, created_at DESC
    );

CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_manual_b (
    as_of_date date NOT NULL
        REFERENCES public.quant_btc_kline_regime_stable(as_of_date),
    label_type varchar(16) NOT NULL CHECK (label_type IN ('PAST_24H', 'PAST_7D', 'PAST_30D')),
    workflow_id bigint NOT NULL UNIQUE
        REFERENCES public.quant_btc_kline_regime_lark_workflow(id),
    window_start_at timestamptz NOT NULL,
    window_end_at timestamptz NOT NULL,
    data_cutoff_time timestamptz NOT NULL,
    regime_state varchar(32),
    initial_state varchar(32),
    final_state varchar(32),
    status varchar(24) NOT NULL
        CHECK (status IN ('PENDING_INITIAL', 'PENDING_REVIEW', 'COMPLETED')),
    initial_labeled_at timestamptz,
    reviewed_at timestamptz,
    review_revision integer NOT NULL DEFAULT 0 CHECK (review_revision >= 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (as_of_date, label_type),
    CONSTRAINT ck_btc_manual_b_states CHECK (
        (regime_state IS NULL OR regime_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'))
        AND (initial_state IS NULL OR initial_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'))
        AND (final_state IS NULL OR final_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'))
    ),
    CONSTRAINT ck_btc_manual_b_window CHECK (
        window_end_at = ((as_of_date + 1)::timestamp AT TIME ZONE 'UTC')
        AND data_cutoff_time = window_end_at
        AND window_start_at = window_end_at - CASE label_type
            WHEN 'PAST_24H' THEN interval '1 day'
            WHEN 'PAST_7D' THEN interval '7 days'
            WHEN 'PAST_30D' THEN interval '30 days' END
    ),
    CONSTRAINT ck_btc_manual_b_progress CHECK (
        (status = 'PENDING_INITIAL' AND regime_state IS NULL AND initial_state IS NULL
            AND final_state IS NULL AND initial_labeled_at IS NULL AND reviewed_at IS NULL
            AND review_revision = 0)
        OR (status = 'PENDING_REVIEW' AND initial_state IS NOT NULL AND regime_state IS NOT NULL
            AND regime_state = initial_state AND initial_labeled_at IS NOT NULL
            AND final_state IS NULL AND reviewed_at IS NULL AND review_revision = 0)
        OR (status = 'COMPLETED' AND initial_state IS NOT NULL AND final_state IS NOT NULL
            AND regime_state IS NOT NULL
            AND regime_state = final_state AND initial_labeled_at IS NOT NULL
            AND reviewed_at IS NOT NULL AND review_revision > 0)
    )
);
CREATE INDEX IF NOT EXISTS idx_btc_manual_b_type_date
    ON public.quant_btc_kline_regime_manual_b(label_type, as_of_date DESC);
COMMENT ON TABLE public.quant_btc_kline_regime_manual_b IS
    'Independent B-group manual labels: one row per UTC date and 24h/7d/30d window. '
    'Never backfills A results.';
COMMENT ON COLUMN public.quant_btc_kline_regime_manual_b.regime_state IS
    'Current B label: NULL before initial selection; provisional while pending review; '
    'final_state after review. Filter status=COMPLETED for reviewed results.';
COMMENT ON COLUMN public.quant_btc_kline_regime_manual_b.data_cutoff_time IS
    'Exclusive UTC market-data boundary, equal to window_end_at; '
    'not publication/availability time.';
COMMENT ON COLUMN public.quant_btc_kline_regime_manual_b.reviewed_at IS
    'Actual latest review time. For point-in-time research use workflow audit history, '
    'not latest corrected label.';
"""


_MESSAGE_COLUMNS = {
    "initial_assignment": "initial_assignment_message_id",
    "initial": "initial_message_id",
    "initial_reminder": "initial_reminder_message_id",
    "review": "review_message_id",
    "initial_notice": "initial_notice_message_id",
    "review_notice": "review_notice_message_id",
}


class WorkflowRepository:
    def __init__(self, settings: DatabaseSettings):
        self.settings = settings

    def connect(self):
        return psycopg.connect(
            host=self.settings.host,
            port=self.settings.port,
            dbname=self.settings.database,
            user=self.settings.user,
            password=self.settings.password,
            connect_timeout=self.settings.connect_timeout_seconds,
            row_factory=dict_row,
        )

    def migrate(self) -> None:
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute(SCHEMA_SQL)

    def get_or_create_workflow(
        self,
        as_of_date: date,
        chat_id: str,
        *,
        label_type: LabelType = LabelType.PAST_7D,
        label_group: LabelGroup = LabelGroup.A,
        allow_labeled: bool = False,
    ) -> tuple[Workflow, Candle] | None:
        with self.connect() as connection:
            with connection.cursor() as cursor:
                candle = _load_candle_window(cursor, as_of_date, label_type)
                if candle is None:
                    return None
                current_state = _load_current_state(cursor, as_of_date, label_type, label_group)
                if current_state is not None and not allow_labeled:
                    return None
                if label_group == LabelGroup.A and label_type != LabelType.PAST_7D:
                    _ensure_manual_window_row(cursor, as_of_date)
                cursor.execute(
                    """
                    INSERT INTO public.quant_btc_kline_regime_lark_workflow (
                        as_of_date, label_type, label_group, chat_id
                    ) VALUES (%s, %s, %s, %s)
                    ON CONFLICT (as_of_date, label_type, label_group) DO NOTHING
                    """,
                    (as_of_date, label_type.value, label_group.value, chat_id),
                )
                cursor.execute(
                    """
                    SELECT *
                    FROM public.quant_btc_kline_regime_lark_workflow
                    WHERE as_of_date = %s AND label_type = %s AND label_group = %s
                    FOR UPDATE
                    """,
                    (as_of_date, label_type.value, label_group.value),
                )
                workflow_row = cursor.fetchone()
                if label_group == LabelGroup.B:
                    _sync_b_result(cursor, int(workflow_row["id"]))
            return _workflow(workflow_row), candle

    def get_workflow(self, workflow_id: int) -> Workflow:
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT * FROM public.quant_btc_kline_regime_lark_workflow WHERE id = %s",
                (workflow_id,),
            )
            row = cursor.fetchone()
        if row is None:
            raise LookupError(f"workflow {workflow_id} does not exist")
        return _workflow(row)

    def get_candle(self, as_of_date: date, label_type: LabelType) -> Candle:
        with self.connect() as connection, connection.cursor() as cursor:
            candle = _load_candle_window(cursor, as_of_date, label_type)
        if candle is None:
            raise LookupError(
                f"stable K-line window {label_type.value} ending {as_of_date} does not exist"
            )
        return candle

    def set_message_id(self, workflow_id: int, kind: str, message_id: str) -> Workflow:
        column = _MESSAGE_COLUMNS.get(kind)
        if column is None:
            raise ValueError(f"unsupported message kind: {kind}")
        if kind == "review_notice":
            statement = """
                UPDATE public.quant_btc_kline_regime_lark_workflow
                SET review_notice_message_id = %s,
                    review_notice_revision = review_revision,
                    updated_at = now()
                WHERE id = %s
                RETURNING *
            """
        else:
            statement = f"""
                UPDATE public.quant_btc_kline_regime_lark_workflow
                SET {column} = COALESCE({column}, %s), updated_at = now()
                WHERE id = %s
                RETURNING *
            """
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute(statement, (message_id, workflow_id))
            row = cursor.fetchone()
        if row is None:
            raise LookupError(f"workflow {workflow_id} does not exist")
        return _workflow(row)

    def pending_deliveries(self) -> list[Workflow]:
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                    SELECT *
                    FROM public.quant_btc_kline_regime_lark_workflow
                    WHERE (
                        status = 'PENDING_INITIAL'
                        AND (
                            initial_assignment_message_id IS NULL
                            OR initial_message_id IS NULL
                        )
                    ) OR (
                        status = 'PENDING_REVIEW'
                        AND (
                            initial_notice_message_id IS NULL
                            OR review_message_id IS NULL
                        )
                    ) OR (
                        status = 'COMPLETED'
                        AND review_notice_revision < review_revision
                    )
                    ORDER BY as_of_date, id
                    """
            )
            rows = cursor.fetchall()
        return [_workflow(row) for row in rows]

    def pending_initial_reminders(
        self, label_type: LabelType, label_group: LabelGroup = LabelGroup.A
    ) -> list[Workflow]:
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM public.quant_btc_kline_regime_lark_workflow
                WHERE status = 'PENDING_INITIAL'
                  AND label_type = %s
                  AND label_group = %s
                  AND initial_message_id IS NOT NULL
                  AND initial_reminder_message_id IS NULL
                  AND created_at <= now() - interval '30 minutes'
                ORDER BY as_of_date, id
                """,
                (label_type.value, label_group.value),
            )
            rows = cursor.fetchall()
        return [_workflow(row) for row in rows]

    def apply_initial(self, action: CardAction) -> ActionResult:
        return self._apply(
            action,
            allowed_statuses=(WorkflowStatus.PENDING_INITIAL,),
        )

    def apply_review(self, action: CardAction) -> ActionResult:
        return self._apply(
            action,
            allowed_statuses=(WorkflowStatus.PENDING_REVIEW, WorkflowStatus.COMPLETED),
        )

    def _apply(
        self,
        action: CardAction,
        *,
        allowed_statuses: tuple[WorkflowStatus, ...],
    ) -> ActionResult:
        if action.workflow_id is None or action.state is None:
            raise ValueError("daily label action requires workflow_id and state")
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT * FROM public.quant_btc_kline_regime_lark_workflow
                WHERE id = %s
                FOR UPDATE
                """,
                (action.workflow_id,),
            )
            row = cursor.fetchone()
            if row is None:
                raise LookupError(f"workflow {action.workflow_id} does not exist")
            workflow = _workflow(row)
            if workflow.label_group == LabelGroup.B:
                cursor.execute(
                    "SELECT regime_state FROM public.quant_btc_kline_regime_manual_b "
                    "WHERE workflow_id = %s FOR UPDATE",
                    (workflow.id,),
                )
                result_row = cursor.fetchone()
                if result_row is None:
                    raise LookupError(f"B result for workflow {workflow.id} does not exist")
                previous = _optional_state(result_row["regime_state"])
            else:
                _ensure_manual_window_row(cursor, workflow.as_of_date)
                cursor.execute(
                    """
                    SELECT stable.regime_state AS stable_state,
                           manual.regime_24h, manual.regime_30d
                    FROM public.quant_btc_kline_regime_stable AS stable
                    JOIN public.quant_btc_kline_regime_manual_window AS manual
                      ON manual.as_of_date = stable.as_of_date
                    WHERE stable.as_of_date = %s
                    FOR UPDATE OF stable, manual
                    """,
                    (workflow.as_of_date,),
                )
                previous = _state_from_result_row(cursor.fetchone(), workflow.label_type)
            is_initial = action.stage == "initial"
            is_review_revision = (
                action.stage == "review" and workflow.status == WorkflowStatus.COMPLETED
            )
            expected_message = (
                workflow.initial_message_id if is_initial else workflow.review_message_id
            )
            reason = self._rejection_reason(
                workflow,
                action,
                allowed_statuses=allowed_statuses,
                expected_message=expected_message,
            )
            if reason is not None:
                _insert_audit(cursor, workflow, action, previous, False, reason)
                return ActionResult(False, workflow, action.state, previous, reason)

            result_changed = previous != action.state
            stable_updated = result_changed and workflow.label_group == LabelGroup.A
            if stable_updated:
                _write_result(cursor, workflow, action.state)
            if is_initial:
                cursor.execute(
                    """
                        UPDATE public.quant_btc_kline_regime_lark_workflow
                        SET status = 'PENDING_REVIEW', initial_state = %s,
                            initial_operator_open_id = %s,
                            initial_labeled_at = now(), updated_at = now()
                        WHERE id = %s
                        RETURNING *
                        """,
                    (action.state.value, action.operator_open_id, workflow.id),
                )
                reason = "initial_accepted"
            else:
                cursor.execute(
                    """
                        UPDATE public.quant_btc_kline_regime_lark_workflow
                        SET status = 'COMPLETED', final_state = %s,
                            review_operator_open_id = %s,
                            review_revision = review_revision + 1,
                            reviewed_at = now(), updated_at = now()
                        WHERE id = %s
                        RETURNING *
                        """,
                    (action.state.value, action.operator_open_id, workflow.id),
                )
                if is_review_revision:
                    reason = "review_revised" if result_changed else "review_reconfirmed"
                else:
                    reason = "review_changed" if result_changed else "review_confirmed"
            updated = _workflow(cursor.fetchone())
            if updated.label_group == LabelGroup.B:
                _sync_b_result(cursor, updated.id)
            _insert_audit(cursor, updated, action, previous, True, reason)
            return ActionResult(
                True,
                updated,
                action.state,
                previous,
                reason,
                stable_row_updated=stable_updated,
            )

    @staticmethod
    def _rejection_reason(
        workflow: Workflow,
        action: CardAction,
        *,
        allowed_statuses: tuple[WorkflowStatus, ...],
        expected_message: str | None,
    ) -> str | None:
        if workflow.chat_id != action.chat_id:
            return "chat_mismatch"
        if workflow.status not in allowed_statuses:
            return "stage_already_completed"
        if expected_message and expected_message != action.message_id:
            return "message_mismatch"
        return None


def _insert_audit(
    cursor: Any,
    workflow: Workflow,
    action: CardAction,
    previous: RegimeState | None,
    applied: bool,
    reason: str,
) -> None:
    cursor.execute(
        """
        INSERT INTO public.quant_btc_kline_regime_lark_audit (
            workflow_id, as_of_date, label_type, label_group, stage, operation,
            selected_state, previous_state, applied, result_reason,
            operator_open_id, source_message_id, callback_token
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            workflow.id,
            workflow.as_of_date,
            workflow.label_type.value,
            workflow.label_group.value,
            "INITIAL" if action.stage == "initial" else "REVIEW",
            (action.operation or "UNKNOWN").upper(),
            action.state.value if action.state else None,
            previous.value if previous else None,
            applied,
            reason,
            action.operator_open_id,
            action.message_id,
            action.token,
        ),
    )


def _sync_b_result(cursor: Any, workflow_id: int) -> None:
    # Only workflow state from the locked transaction is used; never copy A labels.
    cursor.execute(
        """
        INSERT INTO public.quant_btc_kline_regime_manual_b AS result (
            as_of_date, label_type, workflow_id,
            window_start_at, window_end_at, data_cutoff_time,
            regime_state, initial_state, final_state, status,
            initial_labeled_at, reviewed_at, review_revision
        )
        SELECT as_of_date, label_type, id,
               ((as_of_date + 1)::timestamp AT TIME ZONE 'UTC') - CASE label_type
                   WHEN 'PAST_24H' THEN interval '1 day'
                   WHEN 'PAST_7D' THEN interval '7 days'
                   WHEN 'PAST_30D' THEN interval '30 days' END,
               ((as_of_date + 1)::timestamp AT TIME ZONE 'UTC'),
               ((as_of_date + 1)::timestamp AT TIME ZONE 'UTC'),
               COALESCE(final_state, initial_state), initial_state, final_state, status,
               initial_labeled_at, reviewed_at, review_revision
        FROM public.quant_btc_kline_regime_lark_workflow
        WHERE id = %s AND label_group = 'B'
        ON CONFLICT (as_of_date, label_type) DO UPDATE SET
            regime_state = EXCLUDED.regime_state,
            initial_state = EXCLUDED.initial_state,
            final_state = EXCLUDED.final_state,
            status = EXCLUDED.status,
            initial_labeled_at = EXCLUDED.initial_labeled_at,
            reviewed_at = EXCLUDED.reviewed_at,
            review_revision = EXCLUDED.review_revision,
            updated_at = now()
        WHERE (result.regime_state, result.initial_state, result.final_state, result.status,
               result.initial_labeled_at, result.reviewed_at, result.review_revision)
          IS DISTINCT FROM
              (EXCLUDED.regime_state, EXCLUDED.initial_state, EXCLUDED.final_state, EXCLUDED.status,
               EXCLUDED.initial_labeled_at, EXCLUDED.reviewed_at, EXCLUDED.review_revision)
        """,
        (workflow_id,),
    )


def _ensure_manual_window_row(cursor: Any, as_of_date: date) -> None:
    cursor.execute(
        """
        INSERT INTO public.quant_btc_kline_regime_manual_window (as_of_date)
        VALUES (%s)
        ON CONFLICT (as_of_date) DO NOTHING
        """,
        (as_of_date,),
    )


def _load_current_state(
    cursor: Any,
    as_of_date: date,
    label_type: LabelType,
    label_group: LabelGroup = LabelGroup.A,
) -> RegimeState | None:
    if label_group == LabelGroup.B:
        cursor.execute(
            "SELECT regime_state FROM public.quant_btc_kline_regime_manual_b "
            "WHERE as_of_date = %s AND label_type = %s",
            (as_of_date, label_type.value),
        )
        row = cursor.fetchone()
        return _optional_state(row["regime_state"]) if row else None
    cursor.execute(
        """
        SELECT stable.regime_state AS stable_state,
               manual.regime_24h, manual.regime_30d
        FROM public.quant_btc_kline_regime_stable AS stable
        LEFT JOIN public.quant_btc_kline_regime_manual_window AS manual
          ON manual.as_of_date = stable.as_of_date
        WHERE stable.as_of_date = %s
        """,
        (as_of_date,),
    )
    row = cursor.fetchone()
    return _state_from_result_row(row, label_type) if row else None


def _state_from_result_row(
    row: dict[str, Any],
    label_type: LabelType,
) -> RegimeState | None:
    column = {
        LabelType.PAST_24H: "regime_24h",
        LabelType.PAST_7D: "stable_state",
        LabelType.PAST_30D: "regime_30d",
    }[label_type]
    return _optional_state(row.get(column))


def _write_result(cursor: Any, workflow: Workflow, state: RegimeState) -> None:
    if workflow.label_group != LabelGroup.A:
        raise ValueError("only A workflows may write original manual result tables")
    if workflow.label_type == LabelType.PAST_7D:
        cursor.execute(
            """
            UPDATE public.quant_btc_kline_regime_stable
            SET regime_state = %s, updated_at = now()
            WHERE as_of_date = %s
            """,
            (state.value, workflow.as_of_date),
        )
        return
    column, timestamp_column = {
        LabelType.PAST_24H: ("regime_24h", "regime_24h_updated_at"),
        LabelType.PAST_30D: ("regime_30d", "regime_30d_updated_at"),
    }[workflow.label_type]
    cursor.execute(
        f"""
        UPDATE public.quant_btc_kline_regime_manual_window
        SET {column} = %s, {timestamp_column} = now(), updated_at = now()
        WHERE as_of_date = %s
        """,
        (state.value, workflow.as_of_date),
    )


def _load_candle_window(
    cursor: Any,
    as_of_date: date,
    label_type: LabelType,
) -> Candle | None:
    window_days = LABEL_TYPE_DAYS[label_type]
    cursor.execute(
        """
        SELECT as_of_date, open_price, high_price, low_price, close_price, volume
        FROM public.quant_btc_kline_regime_stable
        WHERE as_of_date <= %s
        ORDER BY as_of_date DESC
        LIMIT %s
        """,
        (as_of_date, window_days),
    )
    descending = cursor.fetchall()
    if len(descending) != window_days or descending[0]["as_of_date"] != as_of_date:
        return None
    rows = list(reversed(descending))
    if (as_of_date - rows[0]["as_of_date"]).days != window_days - 1:
        return None
    return Candle(
        as_of_date=as_of_date,
        window_start_date=rows[0]["as_of_date"],
        window_days=window_days,
        sample_count=len(rows),
        open_price=Decimal(rows[0]["open_price"]),
        high_price=max(Decimal(row["high_price"]) for row in rows),
        low_price=min(Decimal(row["low_price"]) for row in rows),
        close_price=Decimal(rows[-1]["close_price"]),
        volume=sum((Decimal(row["volume"]) for row in rows), start=Decimal("0")),
        regime_state=None,
    )


def _workflow(row: dict[str, Any]) -> Workflow:
    return Workflow(
        id=int(row["id"]),
        as_of_date=row["as_of_date"],
        label_type=LabelType(row.get("label_type") or LabelType.PAST_7D),
        label_group=LabelGroup(row.get("label_group") or LabelGroup.A),
        chat_id=str(row["chat_id"]),
        status=WorkflowStatus(row["status"]),
        initial_state=_optional_state(row.get("initial_state")),
        final_state=_optional_state(row.get("final_state")),
        initial_operator_open_id=row.get("initial_operator_open_id"),
        review_operator_open_id=row.get("review_operator_open_id"),
        initial_assignment_message_id=row.get("initial_assignment_message_id"),
        initial_message_id=row.get("initial_message_id"),
        initial_reminder_message_id=row.get("initial_reminder_message_id"),
        review_message_id=row.get("review_message_id"),
        initial_notice_message_id=row.get("initial_notice_message_id"),
        review_notice_message_id=row.get("review_notice_message_id"),
        review_revision=int(row.get("review_revision") or 0),
        review_notice_revision=int(row.get("review_notice_revision") or 0),
    )


def _optional_state(value: Any) -> RegimeState | None:
    return RegimeState(str(value)) if value else None
