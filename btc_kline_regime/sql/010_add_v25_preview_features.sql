ALTER TABLE public.quant_btc_kline_regime
    ADD COLUMN IF NOT EXISTS decision_time timestamptz,
    ADD COLUMN IF NOT EXISTS preview_as_of_time timestamptz,
    ADD COLUMN IF NOT EXISTS preview_ready boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS preview_hours smallint,
    ADD COLUMN IF NOT EXISTS preview_return numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_move_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_range_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_body_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_excursion_balance_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_direction_score numeric(12, 6),
    ADD COLUMN IF NOT EXISTS preview_break_above boolean,
    ADD COLUMN IF NOT EXISTS preview_break_below boolean,
    ADD COLUMN IF NOT EXISTS preview_data_digest char(64);

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_preview_hours;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_preview_hours
    CHECK (preview_hours IS NULL OR preview_hours BETWEEN 1 AND 23);

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_preview_direction_score;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_preview_direction_score
    CHECK (
        preview_direction_score IS NULL
        OR preview_direction_score BETWEEN -100 AND 100
    );

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_preview_completeness;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_preview_completeness
    CHECK (
        NOT preview_ready OR (
            decision_time IS NOT NULL
            AND preview_as_of_time IS NOT NULL
            AND preview_hours IS NOT NULL
            AND preview_return IS NOT NULL
            AND preview_move_atr IS NOT NULL
            AND preview_range_atr IS NOT NULL
            AND preview_body_atr IS NOT NULL
            AND preview_excursion_balance_atr IS NOT NULL
            AND preview_direction_score IS NOT NULL
            AND preview_break_above IS NOT NULL
            AND preview_break_below IS NOT NULL
            AND preview_data_digest IS NOT NULL
        )
    );

COMMENT ON COLUMN public.quant_btc_kline_regime.decision_time IS
    'V2.5 actual decision time; production schedule is 22:00 Asia/Shanghai';
COMMENT ON COLUMN public.quant_btc_kline_regime.preview_as_of_time IS
    'Exclusive UTC end time of the T+1 hourly preview window';
COMMENT ON COLUMN public.quant_btc_kline_regime.preview_data_digest IS
    'SHA-256 digest of the exact hourly OHLCV bars used by the preview guard';
