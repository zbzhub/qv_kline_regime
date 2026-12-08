ALTER TABLE public.quant_btc_kline_regime_stable
    ADD COLUMN IF NOT EXISTS regime_ml varchar(32),
    ADD COLUMN IF NOT EXISTS regime_algorithm_1 varchar(32),
    ADD COLUMN IF NOT EXISTS regime_algorithm_2 varchar(32);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ck_btc_regime_stable_ml'
          AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_stable
            ADD CONSTRAINT ck_btc_regime_stable_ml CHECK (
                regime_ml IS NULL OR regime_ml IN (
                    'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
                    'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
                )
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ck_btc_regime_stable_algorithm_1'
          AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_stable
            ADD CONSTRAINT ck_btc_regime_stable_algorithm_1 CHECK (
                regime_algorithm_1 IS NULL OR regime_algorithm_1 IN (
                    'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
                    'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
                )
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'ck_btc_regime_stable_algorithm_2'
          AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
    ) THEN
        ALTER TABLE public.quant_btc_kline_regime_stable
            ADD CONSTRAINT ck_btc_regime_stable_algorithm_2 CHECK (
                regime_algorithm_2 IS NULL OR regime_algorithm_2 IN (
                    'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
                    'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
                )
            );
    END IF;
END
$$;

COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_state IS
    'Canonical human-annotated six-state K-line regime label consumed by existing frameworks; NULL means unlabeled.';
COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_ml IS
    'Nullable machine-learning six-state K-line regime label.';
COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_algorithm_1 IS
    'Nullable algorithm-1 six-state K-line regime label.';
COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_algorithm_2 IS
    'Nullable algorithm-2 six-state K-line regime label.';
