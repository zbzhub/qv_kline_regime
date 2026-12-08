CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_stable (
    as_of_date      date NOT NULL,
    symbol          varchar(16) NOT NULL DEFAULT 'BTCUSDT',
    market          varchar(16) NOT NULL DEFAULT 'spot',
    interval        varchar(8) NOT NULL DEFAULT '1d',
    open_price      numeric(28, 10) NOT NULL,
    high_price      numeric(28, 10) NOT NULL,
    low_price       numeric(28, 10) NOT NULL,
    close_price     numeric(28, 10) NOT NULL,
    volume          numeric(30, 10) NOT NULL,
    is_closed       boolean NOT NULL DEFAULT true,
    regime_state    varchar(32),
    regime_ml       varchar(32),
    regime_algorithm_1 varchar(32),
    regime_algorithm_2 varchar(32),
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now(),

    CONSTRAINT pk_quant_btc_kline_regime_stable PRIMARY KEY (as_of_date),
    CONSTRAINT ck_btc_regime_stable_scope CHECK (
        symbol = 'BTCUSDT' AND market = 'spot' AND interval = '1d'
    ),
    CONSTRAINT ck_btc_regime_stable_closed CHECK (is_closed),
    CONSTRAINT ck_btc_regime_stable_ohlc CHECK (
        high_price >= low_price
        AND high_price >= open_price
        AND high_price >= close_price
        AND low_price <= open_price
        AND low_price <= close_price
    ),
    CONSTRAINT ck_btc_regime_stable_state CHECK (
        regime_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_regime_stable_ml CHECK (
        regime_ml IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_regime_stable_algorithm_1 CHECK (
        regime_algorithm_1 IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_regime_stable_algorithm_2 CHECK (
        regime_algorithm_2 IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    )
);

CREATE INDEX IF NOT EXISTS idx_btc_regime_stable_state_date
    ON public.quant_btc_kline_regime_stable (regime_state, as_of_date DESC);

COMMENT ON TABLE public.quant_btc_kline_regime_stable IS
    'BTCUSDT spot UTC daily K-line canonical regime labels; one standard row per date.';
COMMENT ON COLUMN public.quant_btc_kline_regime_stable.as_of_date IS
    'Closed BTCUSDT daily K-line UTC date and table primary key.';
COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_state IS
    'Canonical human-annotated six-state K-line regime label consumed by existing frameworks.';
COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_ml IS
    'Nullable machine-learning six-state K-line regime label.';
COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_algorithm_1 IS
    'Nullable algorithm-1 six-state K-line regime label.';
COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_algorithm_2 IS
    'Nullable algorithm-2 six-state K-line regime label.';
