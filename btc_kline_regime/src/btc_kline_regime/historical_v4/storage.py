from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from ..historical_v3.storage import apply_v3_schema_migration
from .models import V4HistoryRun

V4_SCHEMA_MIGRATION = """
ALTER TABLE public.quant_btc_kline_regime_segment
    DROP CONSTRAINT IF EXISTS ck_btc_regime_segment_algorithm;

ALTER TABLE public.quant_btc_kline_regime_segment
    ADD CONSTRAINT ck_btc_regime_segment_algorithm
    CHECK (model_algorithm ~ '^v[0-9]+$');

ALTER TABLE public.quant_btc_kline_regime_segment
    ADD COLUMN IF NOT EXISTS net_move numeric(18, 10),
    ADD COLUMN IF NOT EXISTS direction_t numeric(18, 10),
    ADD COLUMN IF NOT EXISTS aligned_share numeric(12, 10),
    ADD COLUMN IF NOT EXISTS adverse_ratio numeric(18, 10),
    ADD COLUMN IF NOT EXISTS adverse_component numeric(12, 10),
    ADD COLUMN IF NOT EXISTS volatility_percentile numeric(12, 10),
    ADD COLUMN IF NOT EXISTS range_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS duration_adjusted_range numeric(18, 10),
    ADD COLUMN IF NOT EXISTS range_percentile numeric(12, 10),
    ADD COLUMN IF NOT EXISTS strong_displacement boolean,
    ADD COLUMN IF NOT EXISTS classification_reason_codes text[];

CREATE INDEX IF NOT EXISTS idx_btc_regime_segment_algorithm_dates
    ON public.quant_btc_kline_regime_segment
    (model_algorithm, calculation_version, start_date, end_date);
"""


_INSERT_V4_SEGMENT_SQL = """
INSERT INTO public.quant_btc_kline_regime_segment (
    model_algorithm, calculation_version, segment_id,
    start_date, end_date, start_time, end_time, state, confidence, duration_days,
    start_boundary_type, end_boundary_type, start_boundary_score, end_boundary_score,
    is_open, cumulative_return, atr_move, slope, r2, efficiency_ratio,
    direction_consistency, reversal_rate, max_pullback, max_rebound, range_pct,
    realized_volatility, width_score, direction_score, trend_quality, metrics,
    input_data_digest, config_digest, data_source,
    net_move, direction_t, aligned_share, adverse_ratio, adverse_component,
    volatility_percentile, range_atr, duration_adjusted_range, range_percentile,
    strong_displacement, classification_reason_codes
) VALUES (
    %(model_algorithm)s, %(calculation_version)s, %(segment_id)s,
    %(start_date)s, %(end_date)s, %(start_time)s, %(end_time)s, %(state)s,
    %(confidence)s, %(duration_days)s, %(start_boundary_type)s, %(end_boundary_type)s,
    %(start_boundary_score)s, %(end_boundary_score)s, %(is_open)s,
    %(cumulative_return)s, %(atr_move)s, %(slope)s, %(r2)s, %(efficiency_ratio)s,
    %(direction_consistency)s, %(reversal_rate)s, %(max_pullback)s, %(max_rebound)s,
    %(range_pct)s, %(realized_volatility)s, %(width_score)s, %(direction_score)s,
    %(trend_quality)s, %(metrics)s::jsonb, %(input_data_digest)s, %(config_digest)s,
    %(data_source)s, %(net_move)s, %(direction_t)s, %(aligned_share)s,
    %(adverse_ratio)s, %(adverse_component)s, %(volatility_percentile)s,
    %(range_atr)s, %(duration_adjusted_range)s, %(range_percentile)s,
    %(strong_displacement)s, %(classification_reason_codes)s
)
"""


def apply_v4_schema_migration(connection: Any) -> None:
    apply_v3_schema_migration(connection)
    with connection.cursor() as cursor:
        cursor.execute(V4_SCHEMA_MIGRATION)


def build_v4_segment_records(
    run: V4HistoryRun,
    *,
    data_source: str = "binance",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for segment in run.segments:
        metrics = segment.metrics.to_dict()
        records.append(
            {
                "model_algorithm": "v4",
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
                "direction_consistency": metrics["aligned_share"],
                "reversal_rate": metrics["reversal_rate"],
                "max_pullback": metrics["max_pullback"],
                "max_rebound": metrics["max_rebound"],
                "range_pct": metrics["range_pct"],
                "realized_volatility": metrics["realized_volatility"],
                "width_score": metrics["width_score"],
                "direction_score": metrics["direction_score"],
                "trend_quality": metrics["path_quality"],
                "metrics": json.dumps(metrics, separators=(",", ":")),
                "input_data_digest": run.input_data_digest,
                "config_digest": run.config_digest,
                "data_source": data_source,
                "net_move": metrics["net_move"],
                "direction_t": metrics["direction_t"],
                "aligned_share": metrics["aligned_share"],
                "adverse_ratio": metrics["adverse_ratio"],
                "adverse_component": metrics["adverse_component"],
                "volatility_percentile": metrics["volatility_percentile"],
                "range_atr": metrics["range_atr"],
                "duration_adjusted_range": metrics["duration_adjusted_range"],
                "range_percentile": metrics["range_percentile"],
                "strong_displacement": metrics["strong_displacement"],
                "classification_reason_codes": list(segment.reason_codes),
            }
        )
    return records


def replace_v4_segments(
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
            WHERE model_algorithm = 'v4' AND calculation_version = %s
            """,
            (calculation_version,),
        )
        if batch:
            cursor.executemany(_INSERT_V4_SEGMENT_SQL, batch)
    return len(batch)
