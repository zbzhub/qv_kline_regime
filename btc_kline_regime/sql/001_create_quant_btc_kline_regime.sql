CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime (
    -- One record for each algorithm generation and closed UTC BTCUSDT spot daily K-line.
    as_of_date              date NOT NULL,
    as_of_time              timestamptz NOT NULL,

    symbol                  varchar(16) NOT NULL DEFAULT 'BTCUSDT',
    market                  varchar(16) NOT NULL DEFAULT 'spot',
    interval                varchar(8)  NOT NULL DEFAULT '1d',

    open_price              numeric(28, 10) NOT NULL,
    high_price              numeric(28, 10) NOT NULL,
    low_price               numeric(28, 10) NOT NULL,
    close_price             numeric(28, 10) NOT NULL,
    volume                  numeric(30, 10),
    is_closed               boolean NOT NULL DEFAULT true,

    raw_state               varchar(32) NOT NULL,
    stable_state            varchar(32) NOT NULL,
    previous_stable_state   varchar(32),
    pending_state           varchar(32),
    pending_days            smallint NOT NULL DEFAULT 0,
    state_changed           boolean NOT NULL DEFAULT false,
    change_reason           varchar(128),
    -- confidence is the quality-adjusted signal confidence kept for compatibility.
    confidence              numeric(8, 6) NOT NULL,
    raw_confidence          numeric(8, 6) NOT NULL,
    transition_risk         numeric(9, 6) NOT NULL,
    transition_rule         varchar(64),

    trend_score             numeric(12, 6),
    trend_evidence_score    numeric(12, 6),
    width_score             numeric(12, 6),
    adx_14                  numeric(12, 6),
    adaptive_er             numeric(12, 6),
    effective_move_atr      numeric(12, 6),
    swing_direction_score   numeric(12, 6),
    range_pct_30            numeric(12, 6),
    rv_30                   numeric(12, 6),

    -- V2.5 decision-time preview inputs and derived evidence.
    decision_time                   timestamptz,
    preview_as_of_time              timestamptz,
    preview_ready                   boolean NOT NULL DEFAULT false,
    preview_hours                   smallint,
    preview_return                  numeric(18, 10),
    preview_move_atr                numeric(18, 10),
    preview_range_atr               numeric(18, 10),
    preview_body_atr                numeric(18, 10),
    preview_excursion_balance_atr   numeric(18, 10),
    preview_direction_score         numeric(12, 6),
    preview_break_above             boolean,
    preview_break_below             boolean,
    preview_data_digest             char(64),

    features                jsonb NOT NULL,
    quality                 jsonb NOT NULL,
    reason_codes            text[] NOT NULL DEFAULT ARRAY[]::text[],

    data_source             varchar(64) NOT NULL DEFAULT 'binance',
    input_data_digest       char(64),
    model_algorithm         varchar(8) NOT NULL DEFAULT 'v2',
    calculation_version     varchar(32) NOT NULL DEFAULT 'v2.3.3',
    config_digest           char(64) NOT NULL,
    data_validation_version varchar(32),
    calculation_mode        varchar(32) NOT NULL,
    calculated_at           timestamptz NOT NULL DEFAULT now(),
    updated_at              timestamptz NOT NULL DEFAULT now(),

    CONSTRAINT ck_btc_regime_scope CHECK (
        symbol = 'BTCUSDT' AND market = 'spot' AND interval = '1d'
    ),
    CONSTRAINT ck_btc_regime_algorithm CHECK (model_algorithm ~ '^v[0-9]+$'),
    CONSTRAINT ck_btc_regime_closed_kline CHECK (is_closed),
    CONSTRAINT ck_btc_regime_as_of_time CHECK (
        as_of_time = (as_of_date::timestamp AT TIME ZONE 'UTC')
    ),
    CONSTRAINT ck_btc_regime_ohlc CHECK (
        high_price >= low_price
        AND high_price >= open_price
        AND high_price >= close_price
        AND low_price <= open_price
        AND low_price <= close_price
    ),
    CONSTRAINT ck_btc_regime_state CHECK (
        raw_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
        AND stable_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
        AND (previous_stable_state IS NULL OR previous_stable_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        ))
        AND (pending_state IS NULL OR pending_state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        ))
    ),
    CONSTRAINT ck_btc_regime_scores CHECK (
        confidence BETWEEN 0 AND 1
        AND raw_confidence BETWEEN 0 AND 1
        AND transition_risk BETWEEN 0 AND 100
        AND pending_days >= 0
    ),
    CONSTRAINT ck_btc_regime_preview_hours CHECK (
        preview_hours IS NULL OR preview_hours BETWEEN 1 AND 23
    ),
    CONSTRAINT ck_btc_regime_preview_direction_score CHECK (
        preview_direction_score IS NULL
        OR preview_direction_score BETWEEN -100 AND 100
    ),
    CONSTRAINT ck_btc_regime_preview_completeness CHECK (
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
    ),
    CONSTRAINT ck_btc_regime_mode CHECK (
        calculation_mode IN (
            'historical_backfill', 'daily_incremental',
            'full_rebuild', 'manual_recompute', 'offline_historical'
        )
    ),
    CONSTRAINT pk_quant_btc_kline_regime PRIMARY KEY (as_of_date, model_algorithm)
);

CREATE INDEX IF NOT EXISTS idx_quant_btc_kline_regime_algorithm_date
    ON public.quant_btc_kline_regime (model_algorithm, as_of_date DESC);

CREATE INDEX IF NOT EXISTS idx_quant_btc_kline_regime_state_date
    ON public.quant_btc_kline_regime (stable_state, as_of_date DESC);

CREATE INDEX IF NOT EXISTS idx_quant_btc_kline_regime_changed_date
    ON public.quant_btc_kline_regime (as_of_date DESC)
    WHERE state_changed;
