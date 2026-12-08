from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from ...calculation.config import RegimeConfig
from ...calculation.models import RegimeResult
from ...calculation.validation import DataValidationError, canonicalize_columns
from ...storage.postgres import build_regime_records

V25_SCHEMA_MIGRATION = """
ALTER TABLE public.quant_btc_kline_regime
    ADD COLUMN IF NOT EXISTS decision_time timestamptz,
    ADD COLUMN IF NOT EXISTS preview_as_of_time timestamptz,
    ADD COLUMN IF NOT EXISTS preview_ready boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS preview_hours smallint,
    ADD COLUMN IF NOT EXISTS preview_return numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_move_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_range_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_body_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_excursion_balance_atr numeric(18, 10),
    ADD COLUMN IF NOT EXISTS preview_direction_score numeric(12, 6),
    ADD COLUMN IF NOT EXISTS preview_break_above boolean,
    ADD COLUMN IF NOT EXISTS preview_break_below boolean,
    ADD COLUMN IF NOT EXISTS preview_data_digest char(64);

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_preview_hours;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_preview_hours
    CHECK (preview_hours IS NULL OR preview_hours BETWEEN 1 AND 23);

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_preview_direction_score;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_preview_direction_score
    CHECK (
        preview_direction_score IS NULL
        OR preview_direction_score BETWEEN -100 AND 100
    );

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_preview_completeness;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_preview_completeness
    CHECK (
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
    );

COMMENT ON COLUMN public.quant_btc_kline_regime.decision_time IS
    'Actual execution time; daily trigger time is defined by the production schedule config';
COMMENT ON COLUMN public.quant_btc_kline_regime.preview_as_of_time IS
    'Exclusive UTC end time of the T+1 hourly preview window';
COMMENT ON COLUMN public.quant_btc_kline_regime.preview_data_digest IS
    'SHA-256 digest of the exact hourly OHLCV bars used by the preview guard';
"""


def apply_v25_schema_migration(connection: Any) -> None:
    with connection.cursor() as cursor:
        cursor.execute(V25_SCHEMA_MIGRATION)


def build_v25_regime_record(
    daily_bars: pd.DataFrame,
    hourly_bars: pd.DataFrame,
    result: RegimeResult,
    config: RegimeConfig,
    *,
    decision_time: datetime,
) -> dict[str, Any]:
    if config.preview.enabled and not result.features.preview_ready:
        raise ValueError("V2.5 result must contain a complete hourly preview")
    records = build_regime_records(
        daily_bars,
        [result],
        config,
        calculation_mode="daily_incremental",
        model_algorithm="v2",
    )
    record = records[0]
    record["decision_time"] = _utc_datetime(decision_time)
    if not config.preview.enabled:
        close_time = pd.Timestamp(result.as_of_time) + pd.Timedelta(days=1)
        if close_time > pd.Timestamp(record["decision_time"]):
            raise DataValidationError("target daily candle has not closed at decision time")
        if result.features.preview_ready:
            raise ValueError("closed-daily result must not contain preview features")
        return record
    preview = _target_preview_bars(
        hourly_bars,
        target_time=result.as_of_time,
        required_hours=config.preview.required_hours,
    )
    record["preview_as_of_time"] = (
        pd.Timestamp(preview["timestamp"].iloc[-1]) + pd.Timedelta(hours=1)
    ).to_pydatetime()
    record["preview_data_digest"] = _preview_digest(preview)
    return record


def _target_preview_bars(
    hourly_bars: pd.DataFrame,
    *,
    target_time: datetime,
    required_hours: int,
) -> pd.DataFrame:
    hourly = canonicalize_columns(hourly_bars).copy()
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], utc=True, errors="raise")
    start = pd.Timestamp(target_time).tz_convert("UTC").normalize() + pd.Timedelta(days=1)
    expected = pd.date_range(start, periods=required_hours, freq="h", tz="UTC")
    selected = hourly.loc[hourly["timestamp"].isin(expected)].sort_values("timestamp")
    actual = pd.DatetimeIndex(selected["timestamp"])
    if not actual.equals(expected):
        raise DataValidationError("V2.5 preview digest window is incomplete or misaligned")
    if "is_closed" in selected and not bool(selected["is_closed"].astype(bool).all()):
        raise DataValidationError("V2.5 preview digest contains an open hourly bar")
    return selected.reset_index(drop=True)


def _preview_digest(preview: pd.DataFrame) -> str:
    rows = []
    for row in preview.itertuples(index=False):
        rows.append(
            {
                "timestamp": pd.Timestamp(row.timestamp).isoformat(),
                "open": _finite_number(row.open),
                "high": _finite_number(row.high),
                "low": _finite_number(row.low),
                "close": _finite_number(row.close),
                "volume": _finite_number(getattr(row, "volume", None)),
            }
        )
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite_number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
