from pathlib import Path


def test_stable_schema_is_single_version_free_daily_result():
    statement = Path("sql/007_create_quant_btc_kline_regime_stable.sql").read_text(
        encoding="utf-8"
    )

    assert "CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_stable" in statement
    assert "PRIMARY KEY (as_of_date)" in statement
    for label_column in (
        "regime_state",
        "regime_ml",
        "regime_algorithm_1",
        "regime_algorithm_2",
    ):
        assert label_column in statement
    for column in (
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "volume",
        "is_closed",
    ):
        assert column in statement
    assert "model_algorithm" not in statement
    assert "calculation_version" not in statement
    assert "confidence" not in statement
    assert "features" not in statement
    assert "reason_codes" not in statement
    assert "regime_state    varchar(32) NOT NULL" not in statement


def test_stable_source_column_migration_is_nullable_and_six_state_only():
    statement = Path("sql/009_add_stable_regime_source_columns.sql").read_text(
        encoding="utf-8"
    )

    for label_column in ("regime_ml", "regime_algorithm_1", "regime_algorithm_2"):
        assert f"ADD COLUMN IF NOT EXISTS {label_column} varchar(32)" in statement
        assert f"{label_column} IS NULL OR {label_column} IN" in statement
    assert "calculation_version" not in statement
    assert "updated_at" not in statement
