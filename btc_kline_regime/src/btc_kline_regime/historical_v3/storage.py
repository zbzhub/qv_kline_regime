from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from .models import V3HistoryRun

V3_SCHEMA_MIGRATION = """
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
    model_algorithm          varchar(8) NOT NULL,
    calculation_version      varchar(32) NOT NULL,
    segment_id               integer NOT NULL,
    start_date               date NOT NULL,
    end_date                 date NOT NULL,
    start_time               timestamptz NOT NULL,
    end_time                 timestamptz NOT NULL,
    state                    varchar(32) NOT NULL,
    confidence               numeric(8, 6) NOT NULL,
    duration_days            integer NOT NULL,
    start_boundary_type      varchar(64) NOT NULL,
    end_boundary_type        varchar(64) NOT NULL,
    start_boundary_score     numeric(8, 6) NOT NULL,
    end_boundary_score       numeric(8, 6) NOT NULL,
    is_open                  boolean NOT NULL DEFAULT false,
    cumulative_return        numeric(18, 10) NOT NULL,
    atr_move                 numeric(18, 10) NOT NULL,
    slope                    numeric(18, 12) NOT NULL,
    r2                       numeric(12, 10) NOT NULL,
    efficiency_ratio         numeric(12, 10) NOT NULL,
    direction_consistency    numeric(12, 10) NOT NULL,
    reversal_rate            numeric(12, 10) NOT NULL,
    max_pullback             numeric(18, 10) NOT NULL,
    max_rebound              numeric(18, 10) NOT NULL,
    range_pct                numeric(18, 10) NOT NULL,
    realized_volatility      numeric(18, 10) NOT NULL,
    width_score              numeric(12, 10) NOT NULL,
    direction_score          numeric(12, 10) NOT NULL,
    trend_quality            numeric(12, 10) NOT NULL,
    metrics                  jsonb NOT NULL,
    input_data_digest        char(64) NOT NULL,
    config_digest            char(64) NOT NULL,
    data_source              varchar(64) NOT NULL,
    calculated_at            timestamptz NOT NULL DEFAULT now(),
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
"""


_INSERT_SEGMENT_SQL = """
INSERT INTO public.quant_btc_kline_regime_segment (
    model_algorithm, calculation_version, segment_id,
    start_date, end_date, start_time, end_time, state, confidence, duration_days,
    start_boundary_type, end_boundary_type, start_boundary_score, end_boundary_score,
    is_open, cumulative_return, atr_move, slope, r2, efficiency_ratio,
    direction_consistency, reversal_rate, max_pullback, max_rebound, range_pct,
    realized_volatility, width_score, direction_score, trend_quality, metrics,
    input_data_digest, config_digest, data_source
) VALUES (
    %(model_algorithm)s, %(calculation_version)s, %(segment_id)s,
    %(start_date)s, %(end_date)s, %(start_time)s, %(end_time)s, %(state)s,
    %(confidence)s, %(duration_days)s, %(start_boundary_type)s, %(end_boundary_type)s,
    %(start_boundary_score)s, %(end_boundary_score)s, %(is_open)s,
    %(cumulative_return)s, %(atr_move)s, %(slope)s, %(r2)s, %(efficiency_ratio)s,
    %(direction_consistency)s, %(reversal_rate)s, %(max_pullback)s, %(max_rebound)s,
    %(range_pct)s, %(realized_volatility)s, %(width_score)s, %(direction_score)s,
    %(trend_quality)s, %(metrics)s::jsonb, %(input_data_digest)s, %(config_digest)s,
    %(data_source)s
)
"""


def apply_v3_schema_migration(connection: Any) -> None:
    with connection.cursor() as cursor:
        cursor.execute(V3_SCHEMA_MIGRATION)


def build_v3_segment_records(
    run: V3HistoryRun,
    *,
    data_source: str = "binance",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for segment in run.segments:
        metrics = segment.metrics.to_dict()
        records.append(
            {
                "model_algorithm": "v3",
                "calculation_version": run.calculation_version,
                "segment_id": segment.segment_id,
                "start_date": segment.start_time.date(),
                "end_date": segment.end_time.date(),
                "start_time": segment.start_time,
                "end_time": segment.end_time,
                "state": segment.state.value,
                "confidence": segment.confidence,
                "duration_days": segment.duration,
                "start_boundary_type": segment.start_boundary_type,
                "end_boundary_type": segment.end_boundary_type,
                "start_boundary_score": segment.start_boundary_score,
                "end_boundary_score": segment.end_boundary_score,
                "is_open": segment.is_open,
                "cumulative_return": metrics["cumulative_return"],
                "atr_move": metrics["atr_move"],
                "slope": metrics["slope"],
                "r2": metrics["r2"],
                "efficiency_ratio": metrics["efficiency_ratio"],
                "direction_consistency": metrics["direction_consistency"],
                "reversal_rate": metrics["reversal_rate"],
                "max_pullback": metrics["max_pullback"],
                "max_rebound": metrics["max_rebound"],
                "range_pct": metrics["range_pct"],
                "realized_volatility": metrics["realized_volatility"],
                "width_score": metrics["width_score"],
                "direction_score": metrics["direction_score"],
                "trend_quality": metrics["trend_quality"],
                "metrics": json.dumps(metrics, separators=(",", ":")),
                "input_data_digest": run.input_data_digest,
                "config_digest": run.config_digest,
                "data_source": data_source,
            }
        )
    return records


def replace_v3_segments(
    connection: Any,
    records: Iterable[dict[str, Any]],
    *,
    calculation_version: str,
) -> int:
    batch = list(records)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            DELETE FROM public.quant_btc_kline_regime_segment
            WHERE model_algorithm = 'v3' AND calculation_version = %s
            """,
            (calculation_version,),
        )
        if batch:
            cursor.executemany(_INSERT_SEGMENT_SQL, batch)
    return len(batch)
