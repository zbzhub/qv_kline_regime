ALTER TABLE public.quant_btc_kline_regime_segment
    ADD COLUMN IF NOT EXISTS macro_state varchar(32),
    ADD COLUMN IF NOT EXISTS source_segment_count integer,
    ADD COLUMN IF NOT EXISTS start_is_hard_anchor boolean;
