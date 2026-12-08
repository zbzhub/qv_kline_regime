from datetime import date
from decimal import Decimal

from daily_labeler.database import (
    SCHEMA_SQL,
    _load_candle_window,
    _state_from_result_row,
)
from daily_labeler.models import LabelType, RegimeState


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.executions = []

    def execute(self, statement, parameters):
        self.executions.append((statement, parameters))

    def fetchall(self):
        return self.rows


def _row(day, open_price, high_price, low_price, close_price):
    return {
        "as_of_date": date(2026, 10, day),
        "open_price": Decimal(open_price),
        "high_price": Decimal(high_price),
        "low_price": Decimal(low_price),
        "close_price": Decimal(close_price),
        "volume": Decimal("10"),
    }


def test_load_candle_window_aggregates_exact_contiguous_7d_context():
    rows = [
        _row(15, "110", "115", "107", "114"),
        _row(14, "108", "112", "105", "110"),
        _row(13, "106", "110", "102", "108"),
        _row(12, "104", "108", "101", "106"),
        _row(11, "102", "107", "99", "104"),
        _row(10, "101", "105", "98", "102"),
        _row(9, "100", "104", "97", "101"),
    ]
    cursor = FakeCursor(rows)

    candle = _load_candle_window(cursor, date(2026, 10, 15), LabelType.PAST_7D)

    assert candle is not None
    assert candle.window_start_date == date(2026, 10, 9)
    assert candle.window_days == 7
    assert candle.open_price == Decimal("100")
    assert candle.high_price == Decimal("115")
    assert candle.low_price == Decimal("97")
    assert candle.close_price == Decimal("114")
    assert candle.volume == Decimal("70")


def test_load_candle_window_rejects_non_contiguous_history():
    rows = [
        _row(15, "110", "115", "107", "114"),
        _row(14, "108", "112", "105", "110"),
        _row(13, "106", "110", "102", "108"),
        _row(12, "104", "108", "101", "106"),
        _row(11, "102", "107", "99", "104"),
        _row(10, "101", "105", "98", "102"),
        _row(8, "100", "104", "97", "101"),
    ]

    assert _load_candle_window(
        FakeCursor(rows), date(2026, 10, 15), LabelType.PAST_7D
    ) is None


def test_each_label_type_reads_its_own_result_column():
    row = {
        "stable_state": RegimeState.NARROW_RANGE.value,
        "regime_24h": RegimeState.UNILATERAL_UP.value,
        "regime_30d": RegimeState.CHOPPY_DOWN.value,
    }

    assert _state_from_result_row(row, LabelType.PAST_24H) == RegimeState.UNILATERAL_UP
    assert _state_from_result_row(row, LabelType.PAST_7D) == RegimeState.NARROW_RANGE
    assert _state_from_result_row(row, LabelType.PAST_30D) == RegimeState.CHOPPY_DOWN


def test_schema_supports_three_workflows_and_two_new_result_columns():
    assert "quant_btc_kline_regime_manual_window" in SCHEMA_SQL
    assert "regime_24h varchar(32)" in SCHEMA_SQL
    assert "regime_30d varchar(32)" in SCHEMA_SQL
    assert "UNIQUE (as_of_date, label_type, label_group)" in SCHEMA_SQL
