"""Opt-in integration checks; all writes are session-local PostgreSQL temp tables."""

import os
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta

import psycopg
import pytest
from psycopg.rows import dict_row

from daily_labeler.config import load_database_settings
from daily_labeler.database import SCHEMA_SQL, WorkflowRepository
from daily_labeler.models import CardAction, LabelGroup, LabelType, RegimeState


class TempCursor:
    def __init__(self, cursor):
        self.cursor = cursor

    def execute(self, sql, parameters=None):
        # Repository SQL is routed to this session's temp namespace, including FKs
        # and catalog lookups. No production table or sequence is ever modified.
        return self.cursor.execute(sql.replace("public.", "pg_temp."), parameters)

    def fetchone(self):
        return self.cursor.fetchone()

    def fetchall(self):
        return self.cursor.fetchall()


class TempConnection:
    def __init__(self, connection):
        self.connection = connection

    @contextmanager
    def cursor(self):
        with self.connection.cursor() as cursor:
            yield TempCursor(cursor)


class TempRepository(WorkflowRepository):
    @contextmanager
    def connect(self):
        with self.test_connection.transaction():
            yield TempConnection(self.test_connection)


@pytest.fixture
def repo():
    path = os.environ.get("BTC_LABELER_TEST_DATABASE_CONFIG")
    if not path:
        pytest.skip("set BTC_LABELER_TEST_DATABASE_CONFIG for temp-table integration")
    settings = load_database_settings(path)
    with psycopg.connect(
        host=settings.host,
        port=settings.port,
        dbname=settings.database,
        user=settings.user,
        password=settings.password,
        row_factory=dict_row,
        connect_timeout=15,
    ) as connection:
        repository = TempRepository(settings)
        repository.test_connection = connection
        with repository.connect() as db, db.cursor() as cursor:
            cursor.execute("""
                CREATE TEMP TABLE quant_btc_kline_regime_stable (
                    as_of_date date PRIMARY KEY,
                    open_price numeric, high_price numeric, low_price numeric,
                    close_price numeric, volume numeric, regime_state varchar(32),
                    updated_at timestamptz NOT NULL DEFAULT now()
                )
            """)
            # Reproduce the old two-column uniqueness before migrating.
            old_schema = SCHEMA_SQL.split("ALTER TABLE public.", 1)[0]
            old_schema = old_schema.replace(
                "    label_group varchar(1) NOT NULL DEFAULT 'A',\n", ""
            )
            old_schema = old_schema.replace(
                "uq_btc_lark_workflow_date_type_group UNIQUE (as_of_date, label_type, label_group)",
                "uq_btc_lark_workflow_date_type UNIQUE (as_of_date, label_type)",
            )
            cursor.execute(old_schema)
            for offset in range(60):
                cursor.execute(
                    "INSERT INTO pg_temp.quant_btc_kline_regime_stable VALUES "
                    "(%s, 100, 110, 90, 105, 1000, 'NARROW_RANGE', '2026-11-01T00:00Z')",
                    (date(2026, 10, 1) + timedelta(days=offset),),
                )
            cursor.execute("""
                INSERT INTO pg_temp.quant_btc_kline_regime_lark_workflow
                    (as_of_date, label_type, chat_id, initial_message_id)
                VALUES ('2026-10-31', 'PAST_7D', 'test', 'old-message')
            """)
        repository.migrate()
        repository.migrate()
        yield repository


def query(repo, sql, parameters=None):
    with repo.connect() as connection, connection.cursor() as cursor:
        cursor.execute(sql, parameters)
        return cursor.fetchall()


def action(workflow, stage, state, **changes):
    values = dict(
        action="daily_label",
        workflow_id=workflow.id,
        stage=stage,
        operation="select",
        state=state,
        chat_id="test",
        message_id=f"{stage}-{workflow.id}",
        operator_open_id="test-operator",
        token="test",
    )
    values.update(changes)
    return CardAction(**values)


def test_migration_preserves_old_workflow(repo):
    workflow = repo.get_workflow(1)
    assert workflow.label_group == LabelGroup.A
    assert workflow.as_of_date == date(2026, 10, 31)
    assert workflow.initial_message_id == "old-message"
    assert (
        query(repo, "SELECT count(*) AS n FROM public.quant_btc_kline_regime_manual_b")[0]["n"] == 0
    )


@pytest.mark.parametrize(
    "label_type,days", [(LabelType.PAST_24H, 1), (LabelType.PAST_7D, 7), (LabelType.PAST_30D, 30)]
)
def test_b_full_lifecycle_is_independent_and_a_still_works(repo, label_type, days):
    target = date(2026, 11, 8)
    a, _ = repo.get_or_create_workflow(target, "test", label_type=label_type, allow_labeled=True)
    b, candle = repo.get_or_create_workflow(
        target, "test", label_type=label_type, label_group=LabelGroup.B
    )
    assert a.id != b.id and b.label_group == LabelGroup.B
    assert candle.regime_state is None
    old_a = query(repo, "SELECT * FROM public.quant_btc_kline_regime_stable ORDER BY as_of_date")
    old_window = query(
        repo, "SELECT * FROM public.quant_btc_kline_regime_manual_window ORDER BY as_of_date"
    )
    pending = query(
        repo, "SELECT * FROM public.quant_btc_kline_regime_manual_b WHERE workflow_id=%s", (b.id,)
    )[0]
    assert pending["regime_state"] is None
    assert pending["window_end_at"] == datetime(2026, 11, 9, tzinfo=UTC)
    assert pending["window_start_at"] == pending["window_end_at"] - timedelta(days=days)
    assert pending["data_cutoff_time"] == pending["window_end_at"]
    repeated, _ = repo.get_or_create_workflow(
        target, "test", label_type=label_type, label_group=LabelGroup.B
    )
    assert repeated.id == b.id
    assert (
        query(
            repo,
            "SELECT updated_at FROM public.quant_btc_kline_regime_manual_b WHERE workflow_id=%s",
            (b.id,),
        )[0]["updated_at"]
        == pending["updated_at"]
    )
    b = repo.set_message_id(b.id, "initial", f"initial-{b.id}")
    b = repo.set_message_id(b.id, "review", f"review-{b.id}")
    wrong = repo.apply_initial(
        action(b, "initial", RegimeState.WIDE_RANGE, message_id=f"initial-{a.id}")
    )
    assert not wrong.accepted and wrong.reason == "message_mismatch"
    wrong_chat = repo.apply_initial(action(b, "initial", RegimeState.WIDE_RANGE, chat_id="wrong"))
    assert not wrong_chat.accepted and wrong_chat.reason == "chat_mismatch"
    first = repo.apply_initial(action(b, "initial", RegimeState.WIDE_RANGE))
    assert first.accepted and not first.stable_row_updated
    duplicate = repo.apply_initial(action(b, "initial", RegimeState.CHOPPY_UP))
    assert not duplicate.accepted
    reviewed = repo.apply_review(action(b, "review", RegimeState.WIDE_RANGE))
    assert reviewed.reason == "review_confirmed" and not reviewed.stable_row_updated
    revised = repo.apply_review(action(b, "review", RegimeState.CHOPPY_DOWN))
    assert revised.reason == "review_revised" and revised.workflow.review_revision == 2
    same = repo.apply_review(action(b, "review", RegimeState.CHOPPY_DOWN))
    assert same.reason == "review_reconfirmed" and same.workflow.review_revision == 3
    row = query(
        repo, "SELECT * FROM public.quant_btc_kline_regime_manual_b WHERE workflow_id=%s", (b.id,)
    )[0]
    assert row["initial_state"] == "WIDE_RANGE" and row["final_state"] == "CHOPPY_DOWN"
    assert row["regime_state"] == "CHOPPY_DOWN" and row["status"] == "COMPLETED"
    assert row["initial_labeled_at"] is not None and row["reviewed_at"] is not None
    assert (
        query(repo, "SELECT * FROM public.quant_btc_kline_regime_stable ORDER BY as_of_date")
        == old_a
    )
    assert (
        query(repo, "SELECT * FROM public.quant_btc_kline_regime_manual_window ORDER BY as_of_date")
        == old_window
    )
    audits = query(
        repo,
        "SELECT label_group, applied, result_reason "
        "FROM public.quant_btc_kline_regime_lark_audit WHERE workflow_id=%s ORDER BY id",
        (b.id,),
    )
    assert len(audits) == 7 and {row["label_group"] for row in audits} == {"B"}
    # Original A path still writes only the original result columns.
    a = repo.set_message_id(a.id, "initial", f"initial-{a.id}")
    result = repo.apply_initial(action(a, "initial", RegimeState.UNILATERAL_UP))
    assert result.accepted and result.stable_row_updated
    assert (
        query(
            repo,
            "SELECT regime_state FROM public.quant_btc_kline_regime_manual_b WHERE workflow_id=%s",
            (b.id,),
        )[0]["regime_state"]
        == "CHOPPY_DOWN"
    )
