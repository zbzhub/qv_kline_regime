-- Current idempotent schema, including A/B workflow upgrade.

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
