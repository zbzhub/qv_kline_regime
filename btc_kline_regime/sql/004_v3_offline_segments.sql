ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_mode;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_mode CHECK (
        calculation_mode IN (
            'historical_backfill', 'daily_incremental', 'full_rebuild',
            'manual_recompute', 'offline_historical'
        )
    );

CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_segment (
    model_algorithm varchar(8) NOT NULL,
    calculation_version varchar(32) NOT NULL,
    segment_id integer NOT NULL,
    start_date date NOT NULL,
    end_date date NOT NULL,
    start_time timestamptz NOT NULL,
    end_time timestamptz NOT NULL,
    state varchar(32) NOT NULL,
    confidence numeric(8, 6) NOT NULL,
    duration_days integer NOT NULL,
    start_boundary_type varchar(64) NOT NULL,
    end_boundary_type varchar(64) NOT NULL,
    start_boundary_score numeric(8, 6) NOT NULL,
    end_boundary_score numeric(8, 6) NOT NULL,
    is_open boolean NOT NULL DEFAULT false,
    cumulative_return numeric(18, 10) NOT NULL,
    atr_move numeric(18, 10) NOT NULL,
    slope numeric(18, 12) NOT NULL,
    r2 numeric(12, 10) NOT NULL,
    efficiency_ratio numeric(12, 10) NOT NULL,
    direction_consistency numeric(12, 10) NOT NULL,
    reversal_rate numeric(12, 10) NOT NULL,
    max_pullback numeric(18, 10) NOT NULL,
    max_rebound numeric(18, 10) NOT NULL,
    range_pct numeric(18, 10) NOT NULL,
    realized_volatility numeric(18, 10) NOT NULL,
    width_score numeric(12, 10) NOT NULL,
    direction_score numeric(12, 10) NOT NULL,
    trend_quality numeric(12, 10) NOT NULL,
    metrics jsonb NOT NULL,
    input_data_digest char(64) NOT NULL,
    config_digest char(64) NOT NULL,
    data_source varchar(64) NOT NULL,
    calculated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (calculation_version, segment_id),
    CONSTRAINT ck_btc_regime_segment_algorithm CHECK (model_algorithm = 'v3'),
    CONSTRAINT ck_btc_regime_segment_dates CHECK (start_date <= end_date),
    CONSTRAINT ck_btc_regime_segment_state CHECK (
        state IN (
            'UNILATERAL_UP', 'CHOPPY_UP', 'NARROW_RANGE',
            'WIDE_RANGE', 'UNILATERAL_DOWN', 'CHOPPY_DOWN'
        )
    ),
    CONSTRAINT ck_btc_regime_segment_scores CHECK (
        confidence BETWEEN 0 AND 1
        AND start_boundary_score BETWEEN 0 AND 1
        AND end_boundary_score BETWEEN 0 AND 1
        AND duration_days > 0
    )
);

CREATE INDEX IF NOT EXISTS idx_btc_regime_segment_dates
    ON public.quant_btc_kline_regime_segment (start_date, end_date);
