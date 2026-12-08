ALTER TABLE public.quant_btc_kline_regime_segment
    DROP CONSTRAINT IF EXISTS ck_btc_regime_segment_algorithm;

ALTER TABLE public.quant_btc_kline_regime_segment
    ADD CONSTRAINT ck_btc_regime_segment_algorithm
    CHECK (model_algorithm ~ '^v[0-9]+$');

ALTER TABLE public.quant_btc_kline_regime_segment
    ADD COLUMN IF NOT EXISTS net_move numeric(18, 10),
    ADD COLUMN IF NOT EXISTS direction_t numeric(18, 10),
    ADD COLUMN IF NOT EXISTS aligned_share numeric(12, 10),
    ADD COLUMN IF NOT EXISTS adverse_ratio numeric(18, 10),
    ADD COLUMN IF NOT EXISTS adverse_component numeric(12, 10),
    ADD COLUMN IF NOT EXISTS volatility_percentile numeric(12, 10),
    ADD COLUMN IF NOT EXISTS range_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS duration_adjusted_range numeric(18, 10),
    ADD COLUMN IF NOT EXISTS range_percentile numeric(12, 10),
    ADD COLUMN IF NOT EXISTS strong_displacement boolean,
    ADD COLUMN IF NOT EXISTS classification_reason_codes text[];

CREATE INDEX IF NOT EXISTS idx_btc_regime_segment_algorithm_dates
    ON public.quant_btc_kline_regime_segment
    (model_algorithm, calculation_version, start_date, end_date);
