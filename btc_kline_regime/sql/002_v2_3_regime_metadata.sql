-- V2.3 adds reproducibility and interpretation metadata.
-- Existing V2.2 rows remain readable. Run an explicit manual recompute to populate
-- every new field before treating the history as a V2.3 series.

ALTER TABLE public.quant_btc_kline_regime
    ADD COLUMN IF NOT EXISTS raw_confidence numeric(8, 6),
    ADD COLUMN IF NOT EXISTS transition_rule varchar(64),
    ADD COLUMN IF NOT EXISTS config_digest char(64);

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_raw_confidence;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_raw_confidence
    CHECK (raw_confidence IS NULL OR raw_confidence BETWEEN 0 AND 1);
