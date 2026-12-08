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

COMMENT ON TABLE public.quant_btc_kline_regime_manual_window IS
    'BTC人工标注的过去24小时与过去30天窗口形态，每个UTC日期一条。';
COMMENT ON COLUMN public.quant_btc_kline_regime_manual_window.regime_24h IS
    '基于截至as_of_date的过去24小时已闭合K线人工审核结果。';
COMMENT ON COLUMN public.quant_btc_kline_regime_manual_window.regime_30d IS
    '基于截至as_of_date的过去30个已闭合日K人工审核结果。';

ALTER TABLE public.quant_btc_kline_regime_lark_workflow
    ADD COLUMN IF NOT EXISTS label_type varchar(16) NOT NULL DEFAULT 'PAST_7D';
ALTER TABLE public.quant_btc_kline_regime_lark_audit
    ADD COLUMN IF NOT EXISTS label_type varchar(16) NOT NULL DEFAULT 'PAST_7D';

ALTER TABLE public.quant_btc_kline_regime_lark_workflow
    DROP CONSTRAINT IF EXISTS quant_btc_kline_regime_lark_workflow_as_of_date_key;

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
        WHERE conname = 'uq_btc_lark_workflow_date_type'
          AND conrelid = 'public.quant_btc_kline_regime_lark_workflow'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_lark_workflow
            ADD CONSTRAINT uq_btc_lark_workflow_date_type
            UNIQUE (as_of_date, label_type);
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
END $$;

CREATE INDEX IF NOT EXISTS idx_btc_lark_workflow_type_status_date
    ON public.quant_btc_kline_regime_lark_workflow(
        label_type, status, as_of_date DESC
    );
CREATE INDEX IF NOT EXISTS idx_btc_lark_audit_type_date
    ON public.quant_btc_kline_regime_lark_audit(
        label_type, as_of_date DESC, created_at DESC
    );
