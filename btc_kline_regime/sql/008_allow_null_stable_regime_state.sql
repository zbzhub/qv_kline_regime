ALTER TABLE public.quant_btc_kline_regime_stable
    ALTER COLUMN regime_state DROP NOT NULL;

COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_state IS
    'Canonical six-state K-line regime label; NULL means the closed daily K-line is unlabeled.';
