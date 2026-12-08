import json
from dataclasses import replace

import pandas as pd

from btc_kline_regime.algorithms.v2_5.storage import (
    V25_SCHEMA_MIGRATION,
    apply_v25_schema_migration,
    build_v25_regime_record,
)
from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.calculation.engine import KlineRegimeEngine
from btc_kline_regime.demo import generate_demo_bars
from btc_kline_regime.historical_v3.storage import (
    V3_SCHEMA_MIGRATION,
    apply_v3_schema_migration,
)
from btc_kline_regime.storage.postgres import (
    apply_regime_versioning_schema_migration,
    apply_v2_3_schema_migration,
    build_regime_records,
    upsert_regime_records,
)


class _Cursor:
    def __init__(self):
        self.statement = ""
        self.records = []
        self.executed = ""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def executemany(self, statement, records):
        self.statement = statement
        self.records = list(records)

    def execute(self, statement):
        self.executed = statement


class _Connection:
    def __init__(self):
        self.cursor_instance = _Cursor()

    def cursor(self):
        return self.cursor_instance


def test_v2_results_map_to_one_database_record_per_daily_candle():
    bars = generate_demo_bars(180, seed=43)
    config = load_config()
    results = KlineRegimeEngine(config).classify_history(bars)

    records = build_regime_records(
        bars,
        results,
        config,
        calculation_mode="historical_backfill",
    )

    assert len(records) == len(results)
    assert len({record["as_of_date"] for record in records}) == len(records)
    assert records[-1]["model_algorithm"] == "v2"
    assert records[-1]["calculation_version"] == "v2.3.3"
    assert 0.0 <= records[-1]["raw_confidence"] <= 1.0
    assert len(records[-1]["config_digest"]) == 64
    assert json.loads(records[-1]["features"])["trend_score"] is not None
    assert len(records[-1]["input_data_digest"]) == 64
    assert records[-1]["preview_ready"] is False
    assert records[-1]["preview_data_digest"] is None


def test_upsert_uses_a_single_batch_statement():
    bars = generate_demo_bars(150, seed=47)
    config = load_config()
    results = KlineRegimeEngine(config).classify_history(bars)
    records = build_regime_records(
        bars,
        results[-2:],
        config,
        calculation_mode="daily_incremental",
    )
    connection = _Connection()

    count = upsert_regime_records(connection, records)

    assert count == 2
    assert "ON CONFLICT (as_of_date, model_algorithm)" in connection.cursor_instance.statement
    assert connection.cursor_instance.records == records


def test_v2_3_schema_migration_is_additive():
    connection = _Connection()

    apply_v2_3_schema_migration(connection)

    statement = connection.cursor_instance.executed
    assert "ADD COLUMN IF NOT EXISTS raw_confidence" in statement
    assert "ADD COLUMN IF NOT EXISTS transition_rule" in statement
    assert "ADD COLUMN IF NOT EXISTS config_digest" in statement


def test_regime_versioning_migration_uses_date_and_algorithm_primary_key():
    connection = _Connection()

    apply_regime_versioning_schema_migration(connection)

    statement = connection.cursor_instance.executed
    assert "DROP CONSTRAINT IF EXISTS ck_btc_regime_v2_only" in statement
    assert "PRIMARY KEY (as_of_date, model_algorithm)" in statement
    assert "model_algorithm ~ '^v[0-9]+$'" in statement


def test_v25_record_exposes_preview_features_and_hourly_digest():
    bars = generate_demo_bars(180, seed=53)
    config = load_config("configs/v2.5.preview11h.toml")
    base = KlineRegimeEngine(load_config()).classify_history(bars)[-1]
    features = replace(
        base.features,
        preview_ready=True,
        preview_hours=11,
        preview_return=0.012,
        preview_move_atr=0.7,
        preview_range_atr=1.1,
        preview_body_atr=0.5,
        preview_excursion_balance_atr=0.4,
        preview_direction_score=72.5,
        preview_break_above=True,
        preview_break_below=False,
    )
    result = replace(base, features=features, calculation_version=config.model.version)
    preview_start = pd.Timestamp(result.as_of_time) + pd.Timedelta(days=1)
    timestamps = pd.date_range(preview_start, periods=11, freq="h")
    hourly = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [100.0 + index for index in range(11)],
            "high": [101.0 + index for index in range(11)],
            "low": [99.0 + index for index in range(11)],
            "close": [100.5 + index for index in range(11)],
            "volume": [10.0] * 11,
            "is_closed": [True] * 11,
        }
    )
    decision_time = (preview_start + pd.Timedelta(hours=11)).to_pydatetime()

    record = build_v25_regime_record(
        bars,
        hourly,
        result,
        config,
        decision_time=decision_time,
    )

    assert record["model_algorithm"] == "v2"
    assert record["calculation_version"] == "v2.5.0-preview11h-guard"
    assert record["preview_ready"] is True
    assert record["preview_hours"] == 11
    assert record["preview_direction_score"] == 72.5
    assert record["preview_as_of_time"] == decision_time
    assert len(record["preview_data_digest"]) == 64


def test_v25_schema_migration_adds_queryable_preview_evidence():
    connection = _Connection()

    apply_v25_schema_migration(connection)

    assert connection.cursor_instance.executed == V25_SCHEMA_MIGRATION
    assert "ADD COLUMN IF NOT EXISTS preview_direction_score" in V25_SCHEMA_MIGRATION
    assert "ADD COLUMN IF NOT EXISTS preview_data_digest" in V25_SCHEMA_MIGRATION
    assert "ck_btc_regime_preview_completeness" in V25_SCHEMA_MIGRATION


def test_v3_schema_migration_adds_offline_mode_and_segment_table():
    connection = _Connection()

    apply_v3_schema_migration(connection)

    statement = connection.cursor_instance.executed
    assert statement == V3_SCHEMA_MIGRATION
    assert "offline_historical" in statement
    assert "quant_btc_kline_regime_segment" in statement
