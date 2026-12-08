CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_lark_workflow (
    id bigserial PRIMARY KEY,
    as_of_date date NOT NULL UNIQUE
        REFERENCES public.quant_btc_kline_regime_stable(as_of_date),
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
    )
);

CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_lark_audit (
    id bigserial PRIMARY KEY,
    workflow_id bigint NOT NULL
        REFERENCES public.quant_btc_kline_regime_lark_workflow(id),
    as_of_date date NOT NULL,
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
    CONSTRAINT ck_btc_lark_audit_operation CHECK (
        operation IN ('SELECT', 'CONFIRM', 'UNKNOWN')
    )
);

CREATE INDEX IF NOT EXISTS idx_btc_lark_workflow_status_date
    ON public.quant_btc_kline_regime_lark_workflow(status, as_of_date DESC);
CREATE INDEX IF NOT EXISTS idx_btc_lark_audit_date
    ON public.quant_btc_kline_regime_lark_audit(as_of_date DESC, created_at DESC);

COMMENT ON TABLE public.quant_btc_kline_regime_lark_workflow IS
    'Two-stage daily BTC K-line labeling workflow sent through Lark.';
COMMENT ON TABLE public.quant_btc_kline_regime_lark_audit IS
    'Append-only audit records for accepted and rejected Lark label actions.';

ALTER TABLE public.quant_btc_kline_regime_lark_workflow
    ADD COLUMN IF NOT EXISTS initial_assignment_message_id text,
    ADD COLUMN IF NOT EXISTS initial_reminder_message_id text,
    ADD COLUMN IF NOT EXISTS review_revision integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS review_notice_revision integer NOT NULL DEFAULT 0;
