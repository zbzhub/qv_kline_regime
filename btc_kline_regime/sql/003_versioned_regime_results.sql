-- Preserve V2 rows while allowing future V3 results for the same UTC date.
ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_v2_only;

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_algorithm;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_algorithm
    CHECK (model_algorithm ~ '^v[0-9]+$');

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS quant_btc_kline_regime_pkey;

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS pk_quant_btc_kline_regime;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT pk_quant_btc_kline_regime
    PRIMARY KEY (as_of_date, model_algorithm);

CREATE INDEX IF NOT EXISTS idx_quant_btc_kline_regime_algorithm_date
    ON public.quant_btc_kline_regime (model_algorithm, as_of_date DESC);
