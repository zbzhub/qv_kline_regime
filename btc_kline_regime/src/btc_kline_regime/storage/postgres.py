from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from ..calculation.config import RegimeConfig
from ..calculation.models import RegimeResult
from ..calculation.validation import prepare_daily_bars
from .config import PostgresSettings

_CALCULATION_MODES = frozenset(
    {
        "historical_backfill",
        "daily_incremental",
        "full_rebuild",
        "manual_recompute",
        "offline_historical",
    }
)

_V2_3_SCHEMA_MIGRATION = """
ALTER TABLE public.quant_btc_kline_regime
    ADD COLUMN IF NOT EXISTS raw_confidence numeric(8, 6),
    ADD COLUMN IF NOT EXISTS transition_rule varchar(64),
    ADD COLUMN IF NOT EXISTS config_digest char(64);

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_raw_confidence;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_raw_confidence
    CHECK (raw_confidence IS NULL OR raw_confidence BETWEEN 0 AND 1);
"""

_VERSIONING_SCHEMA_MIGRATION = """
ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_v2_only;

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS ck_btc_regime_algorithm;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT ck_btc_regime_algorithm
    CHECK (model_algorithm ~ '^v[0-9]+$');

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS quant_btc_kline_regime_pkey;

ALTER TABLE public.quant_btc_kline_regime
    DROP CONSTRAINT IF EXISTS pk_quant_btc_kline_regime;

ALTER TABLE public.quant_btc_kline_regime
    ADD CONSTRAINT pk_quant_btc_kline_regime
    PRIMARY KEY (as_of_date, model_algorithm);

CREATE INDEX IF NOT EXISTS idx_quant_btc_kline_regime_algorithm_date
    ON public.quant_btc_kline_regime (model_algorithm, as_of_date DESC);
"""

_UPSERT_SQL = """
INSERT INTO public.quant_btc_kline_regime (
    as_of_date, as_of_time, symbol, market, interval,
    open_price, high_price, low_price, close_price, volume, is_closed,
    raw_state, stable_state, previous_stable_state, pending_state, pending_days,
    state_changed, change_reason, confidence, raw_confidence, transition_risk, transition_rule,
    trend_score, trend_evidence_score, width_score, adx_14, adaptive_er,
    effective_move_atr, swing_direction_score, range_pct_30, rv_30,
    decision_time, preview_as_of_time, preview_ready, preview_hours,
    preview_return, preview_move_atr, preview_range_atr, preview_body_atr,
    preview_excursion_balance_atr, preview_direction_score,
    preview_break_above, preview_break_below, preview_data_digest,
    features, quality, reason_codes,
    data_source, input_data_digest, model_algorithm, calculation_version, config_digest,
    data_validation_version, calculation_mode
) VALUES (
    %(as_of_date)s, %(as_of_time)s, %(symbol)s, %(market)s, %(interval)s,
    %(open_price)s, %(high_price)s, %(low_price)s, %(close_price)s, %(volume)s,
    %(is_closed)s, %(raw_state)s, %(stable_state)s, %(previous_stable_state)s,
    %(pending_state)s, %(pending_days)s, %(state_changed)s, %(change_reason)s,
    %(confidence)s, %(raw_confidence)s, %(transition_risk)s, %(transition_rule)s,
    %(trend_score)s, %(trend_evidence_score)s, %(width_score)s, %(adx_14)s,
    %(adaptive_er)s, %(effective_move_atr)s, %(swing_direction_score)s,
    %(range_pct_30)s, %(rv_30)s,
    %(decision_time)s, %(preview_as_of_time)s, %(preview_ready)s, %(preview_hours)s,
    %(preview_return)s, %(preview_move_atr)s, %(preview_range_atr)s,
    %(preview_body_atr)s, %(preview_excursion_balance_atr)s,
    %(preview_direction_score)s, %(preview_break_above)s, %(preview_break_below)s,
    %(preview_data_digest)s,
    %(features)s::jsonb, %(quality)s::jsonb, %(reason_codes)s,
    %(data_source)s, %(input_data_digest)s, %(model_algorithm)s,
    %(calculation_version)s, %(config_digest)s, %(data_validation_version)s, %(calculation_mode)s
)
ON CONFLICT (as_of_date, model_algorithm) DO UPDATE SET
    as_of_time = EXCLUDED.as_of_time,
    symbol = EXCLUDED.symbol,
    market = EXCLUDED.market,
    interval = EXCLUDED.interval,
    open_price = EXCLUDED.open_price,
    high_price = EXCLUDED.high_price,
    low_price = EXCLUDED.low_price,
    close_price = EXCLUDED.close_price,
    volume = EXCLUDED.volume,
    is_closed = EXCLUDED.is_closed,
    raw_state = EXCLUDED.raw_state,
    stable_state = EXCLUDED.stable_state,
    previous_stable_state = EXCLUDED.previous_stable_state,
    pending_state = EXCLUDED.pending_state,
    pending_days = EXCLUDED.pending_days,
    state_changed = EXCLUDED.state_changed,
    change_reason = EXCLUDED.change_reason,
    confidence = EXCLUDED.confidence,
    raw_confidence = EXCLUDED.raw_confidence,
    transition_risk = EXCLUDED.transition_risk,
    transition_rule = EXCLUDED.transition_rule,
    trend_score = EXCLUDED.trend_score,
    trend_evidence_score = EXCLUDED.trend_evidence_score,
    width_score = EXCLUDED.width_score,
    adx_14 = EXCLUDED.adx_14,
    adaptive_er = EXCLUDED.adaptive_er,
    effective_move_atr = EXCLUDED.effective_move_atr,
    swing_direction_score = EXCLUDED.swing_direction_score,
    range_pct_30 = EXCLUDED.range_pct_30,
    rv_30 = EXCLUDED.rv_30,
    decision_time = EXCLUDED.decision_time,
    preview_as_of_time = EXCLUDED.preview_as_of_time,
    preview_ready = EXCLUDED.preview_ready,
    preview_hours = EXCLUDED.preview_hours,
    preview_return = EXCLUDED.preview_return,
    preview_move_atr = EXCLUDED.preview_move_atr,
    preview_range_atr = EXCLUDED.preview_range_atr,
    preview_body_atr = EXCLUDED.preview_body_atr,
    preview_excursion_balance_atr = EXCLUDED.preview_excursion_balance_atr,
    preview_direction_score = EXCLUDED.preview_direction_score,
    preview_break_above = EXCLUDED.preview_break_above,
    preview_break_below = EXCLUDED.preview_break_below,
    preview_data_digest = EXCLUDED.preview_data_digest,
    features = EXCLUDED.features,
    quality = EXCLUDED.quality,
    reason_codes = EXCLUDED.reason_codes,
    data_source = EXCLUDED.data_source,
    input_data_digest = EXCLUDED.input_data_digest,
    model_algorithm = EXCLUDED.model_algorithm,
    calculation_version = EXCLUDED.calculation_version,
    config_digest = EXCLUDED.config_digest,
    data_validation_version = EXCLUDED.data_validation_version,
    calculation_mode = EXCLUDED.calculation_mode,
    calculated_at = now(),
    updated_at = now()
"""

_INSERT_ONLY_SQL = (
    _UPSERT_SQL.partition("ON CONFLICT (as_of_date, model_algorithm)")[0]
    + "ON CONFLICT (as_of_date, model_algorithm) DO NOTHING\n"
)

_SNAPSHOT_SQL = """
SELECT
    as_of_time, symbol, market, interval,
    open_price, high_price, low_price, close_price, volume,
    raw_state, stable_state, previous_stable_state, pending_state, pending_days,
    state_changed, change_reason, confidence, raw_confidence, transition_risk, transition_rule,
    features, quality, reason_codes,
    data_source, model_algorithm, calculation_version, config_digest, data_validation_version
FROM public.quant_btc_kline_regime
WHERE as_of_date >= %s
ORDER BY model_algorithm, as_of_date
"""

_SNAPSHOT_BY_VERSION_SQL = _SNAPSHOT_SQL.replace(
    "WHERE as_of_date >= %s",
    "WHERE as_of_date >= %s AND model_algorithm = %s",
)


@dataclass(frozen=True)
class RegimeSnapshot:
    """One database-backed regime result with the OHLC data needed by the annotation UI."""

    result: RegimeResult
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: float | None
    algorithm_version: str = "v2"

    def candle_payload(self) -> dict[str, Any]:
        return {
            "timestamp": self.result.as_of_time.isoformat().replace("+00:00", "Z"),
            "open": self.open_price,
            "high": self.high_price,
            "low": self.low_price,
            "close": self.close_price,
            "volume": self.volume,
        }


def build_regime_records(
    bars: pd.DataFrame,
    results: Iterable[RegimeResult],
    config: RegimeConfig,
    *,
    calculation_mode: str,
    model_algorithm: str | None = None,
) -> list[dict[str, Any]]:
    """Map versioned regime results and source candles to database-ready records."""
    algorithm = (model_algorithm or config.model.algorithm).lower()
    if not algorithm.startswith("v") or not algorithm[1:].isdigit():
        raise ValueError("model.algorithm must use a major version such as v2 or v3")
    if calculation_mode not in _CALCULATION_MODES:
        raise ValueError(f"unsupported calculation_mode: {calculation_mode}")

    prepared = prepare_daily_bars(bars, config)
    candles = {_time_key(row.timestamp): row for row in prepared.itertuples(index=False)}
    records: list[dict[str, Any]] = []
    for result in results:
        result_payload = result.to_dict()
        timestamp = pd.Timestamp(result.as_of_time)
        candle = candles.get(_time_key(timestamp))
        if candle is None:
            raise ValueError(f"source candle is missing for {timestamp.isoformat()}")
        features = result_payload["features"]
        records.append(
            {
                "as_of_date": timestamp.date(),
                "as_of_time": timestamp.to_pydatetime(),
                "symbol": result.symbol,
                "market": result.market,
                "interval": result.interval,
                "open_price": _number(candle.open),
                "high_price": _number(candle.high),
                "low_price": _number(candle.low),
                "close_price": _number(candle.close),
                "volume": _number(getattr(candle, "volume", None)),
                "is_closed": True,
                "raw_state": result.raw_state.value,
                "stable_state": result.stable_state.value,
                "previous_stable_state": _state_text(result.previous_stable_state),
                "pending_state": _state_text(result.pending_state),
                "pending_days": result.pending_days,
                "state_changed": result.state_changed,
                "change_reason": result.change_reason,
                "confidence": result.confidence,
                "raw_confidence": result.raw_confidence,
                "transition_risk": result.transition_risk,
                "transition_rule": result.transition_rule,
                "trend_score": features["trend_score"],
                "trend_evidence_score": features["trend_evidence_score"],
                "width_score": features["width_score"],
                "adx_14": features["adx_14"],
                "adaptive_er": features["adaptive_er"],
                "effective_move_atr": features["effective_move_atr"],
                "swing_direction_score": features["swing_direction_score"],
                "range_pct_30": features["range_pct_30"],
                "rv_30": features["rv_30"],
                "decision_time": None,
                "preview_as_of_time": None,
                "preview_ready": bool(features.get("preview_ready", False)),
                "preview_hours": _preview_value(features, "preview_hours"),
                "preview_return": _preview_value(features, "preview_return"),
                "preview_move_atr": _preview_value(features, "preview_move_atr"),
                "preview_range_atr": _preview_value(features, "preview_range_atr"),
                "preview_body_atr": _preview_value(features, "preview_body_atr"),
                "preview_excursion_balance_atr": _preview_value(
                    features, "preview_excursion_balance_atr"
                ),
                "preview_direction_score": _preview_value(
                    features, "preview_direction_score"
                ),
                "preview_break_above": _preview_value(features, "preview_break_above"),
                "preview_break_below": _preview_value(features, "preview_break_below"),
                "preview_data_digest": None,
                "features": _json_text(features),
                "quality": _json_text(result_payload["quality"]),
                "reason_codes": list(result.reason_codes),
                "data_source": result.data_source,
                "input_data_digest": _candle_digest(candle),
                "model_algorithm": algorithm,
                "calculation_version": result.calculation_version,
                "config_digest": result.config_digest,
                "data_validation_version": result.data_validation_version,
                "calculation_mode": calculation_mode,
            }
        )
    return records


def upsert_regime_records(connection: Any, records: Iterable[dict[str, Any]]) -> int:
    """Write daily records atomically through a psycopg-compatible connection."""
    batch = list(records)
    if not batch:
        return 0
    with connection.cursor() as cursor:
        cursor.executemany(_UPSERT_SQL, batch)
    return len(batch)


def insert_missing_regime_records(connection: Any, records: Iterable[dict[str, Any]]) -> int:
    """Insert results without modifying an existing observation date.

    This is the production scheduler's write path. A repeated task, or a retry after
    a successful commit, must never alter the historical V2 record for that date.
    """
    batch = list(records)
    if not batch:
        return 0
    with connection.cursor() as cursor:
        cursor.executemany(_INSERT_ONLY_SQL, batch)
        rowcount = getattr(cursor, "rowcount", -1)
    return int(rowcount) if rowcount is not None and rowcount >= 0 else len(batch)


def connect_postgres(settings: PostgresSettings):
    """Open a psycopg connection without exposing credentials to application code."""
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("PostgreSQL support requires installation with .[postgres]") from exc
    return psycopg.connect(
        host=settings.host,
        port=settings.port,
        dbname=settings.database,
        user=settings.user,
        password=settings.password,
        connect_timeout=settings.connect_timeout_seconds,
    )


def apply_v2_3_schema_migration(connection: Any) -> None:
    """Apply the additive V2.3 metadata migration in one transaction."""
    with connection.cursor() as cursor:
        cursor.execute(_V2_3_SCHEMA_MIGRATION)


def apply_regime_versioning_schema_migration(connection: Any) -> None:
    """Allow one daily result per algorithm generation, such as V2 and V3."""
    with connection.cursor() as cursor:
        cursor.execute(_VERSIONING_SCHEMA_MIGRATION)


def fetch_regime_snapshots(
    connection: Any,
    *,
    start_date: str | date = "2021-01-01",
    algorithm_version: str | None = None,
) -> list[RegimeSnapshot]:
    """Read versioned K-lines and regime outputs for the annotation service."""
    try:
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError("PostgreSQL support requires installation with .[postgres]") from exc
    with connection.cursor(row_factory=dict_row) as cursor:
        if algorithm_version is None:
            cursor.execute(_SNAPSHOT_SQL, (start_date,))
        else:
            cursor.execute(_SNAPSHOT_BY_VERSION_SQL, (start_date, algorithm_version.lower()))
        rows = cursor.fetchall()
    return [_snapshot_from_row(row) for row in rows]


def _time_key(value: Any) -> int:
    return int(pd.Timestamp(value).value)


def _number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _state_text(value: Any) -> str | None:
    return value.value if value is not None else None


def _json_text(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _preview_value(features: dict[str, Any], key: str) -> Any:
    return features.get(key) if bool(features.get("preview_ready", False)) else None


def _candle_digest(candle: Any) -> str:
    payload = {
        "timestamp": pd.Timestamp(candle.timestamp).isoformat(),
        "open": _number(candle.open),
        "high": _number(candle.high),
        "low": _number(candle.low),
        "close": _number(candle.close),
        "volume": _number(getattr(candle, "volume", None)),
        "repaired": bool(candle.repaired),
        "anomaly_flags": str(candle.anomaly_flags),
        "source_status": str(candle.source_status),
        "quality_level": str(candle.quality_level),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _snapshot_from_row(row: dict[str, Any]) -> RegimeSnapshot:
    payload = {
        "symbol": row["symbol"],
        "market": row["market"],
        "interval": row["interval"],
        "as_of_time": _timestamp_text(row["as_of_time"]),
        "data_source": row["data_source"],
        "window": 30,
        "raw_state": row["raw_state"],
        "stable_state": row["stable_state"],
        "previous_stable_state": row["previous_stable_state"],
        "pending_state": row["pending_state"],
        "pending_days": row["pending_days"],
        "state_changed": row["state_changed"],
        "change_reason": row["change_reason"],
        "confidence": row["confidence"],
        "raw_confidence": row.get("raw_confidence", row["confidence"]),
        "transition_risk": row["transition_risk"],
        "transition_rule": row.get("transition_rule"),
        "features": _json_object(row["features"]),
        "reason_codes": list(row["reason_codes"] or []),
        "quality": _json_object(row["quality"]),
        "calculation_version": row["calculation_version"],
        "config_digest": row.get("config_digest") or "",
        "data_validation_version": row["data_validation_version"],
    }
    return RegimeSnapshot(
        result=RegimeResult.from_dict(payload),
        open_price=float(row["open_price"]),
        high_price=float(row["high_price"]),
        low_price=float(row["low_price"]),
        close_price=float(row["close_price"]),
        volume=_number(row["volume"]),
        algorithm_version=str(row.get("model_algorithm") or "v2").lower(),
    )


def _json_object(value: Any) -> dict[str, Any]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, dict):
        raise ValueError("database JSONB payload must be an object")
    return parsed


def _timestamp_text(value: Any) -> str:
    timestamp = pd.Timestamp(value)
    timestamp = (
        timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    )
    return timestamp.isoformat().replace("+00:00", "Z")
