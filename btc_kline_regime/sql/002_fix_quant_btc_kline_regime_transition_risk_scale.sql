ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_scores;

ALTER TABLE public.quant_btc_kline_regime
    ALTER COLUMN transition_risk TYPE numeric(9, 6)
    USING transition_risk::numeric(9, 6);

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_scores CHECK (
        confidence BETWEEN 0 AND 1
        AND transition_risk BETWEEN 0 AND 100
        AND pending_days >= 0
    );
