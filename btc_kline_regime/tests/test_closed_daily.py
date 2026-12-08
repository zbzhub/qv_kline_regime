import json
from datetime import UTC, datetime

import pandas as pd
import pytest

from btc_kline_regime.algorithms.v2_5.storage import build_v25_regime_record
from btc_kline_regime.calculation.classifier import classify_raw
from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.calculation.engine import KlineRegimeEngine
from btc_kline_regime.calculation.indicators import compute_feature_frame
from btc_kline_regime.calculation.models import RegimeState, StateMemory
from btc_kline_regime.calculation.state_machine import apply_state_machine
from btc_kline_regime.calculation.validation import DataValidationError
from btc_kline_regime.demo import generate_demo_bars
from btc_kline_regime.preview_sync.lark import build_algorithm_output_card
from btc_kline_regime.preview_sync.runner import (
    AlgorithmLabelConflictError,
    PreviewRegimeSyncRunner,
    PreviewSourceFreshnessError,
)

from .helpers import feature_snapshot, good_quality
from .test_preview_sync import _database_settings, _payload


def _config():
    return load_config("configs/v2.5.closed_daily.toml")


def _range_features(width):
    return feature_snapshot(
        short_trend_score=0, medium_trend_score=0, long_trend_score=0,
        trend_score=0, trend_evidence_score=0, range_mean_pct=width,
    )


@pytest.mark.parametrize(("width", "state"), [
    (.04999, RegimeState.NARROW_RANGE), (.05, RegimeState.WIDE_RANGE),
    (.05001, RegimeState.WIDE_RANGE),
])
def test_absolute_split_and_equality(width, state):
    assert classify_raw(_range_features(width), good_quality(), _config()).raw_state == state


def test_amplitude_does_not_override_a_valid_trend():
    for width in (.01, .20):
        decision = classify_raw(feature_snapshot(range_mean_pct=width), good_quality(), _config())
        assert decision.raw_state == RegimeState.UNILATERAL_UP


def test_range_hysteresis_and_two_closed_day_confirmation():
    config = _config()
    memory = StateMemory(stable_state=RegimeState.NARROW_RANGE, stable_days=10)
    states = []
    for width in (.051, .049, .054, .055, .056, .049, .051, .046, .045, .044):
        features = _range_features(width)
        decision = classify_raw(features, good_quality(), config)
        transition = apply_state_machine(decision, features, good_quality(), memory, config)
        memory = transition.memory
        states.append(transition.stable_state)
    assert states == [RegimeState.NARROW_RANGE] * 4 + [RegimeState.WIDE_RANGE] * 5 + [
        RegimeState.NARROW_RANGE
    ]


def test_trend_exit_can_confirm_a_narrow_range_without_forcing_wide():
    config = _config()
    memory = StateMemory(stable_state=RegimeState.CHOPPY_DOWN, stable_days=10)
    for _ in range(2):
        features = _range_features(.03)
        transition = apply_state_machine(
            classify_raw(features, good_quality(), config), features, good_quality(), memory, config
        )
        memory = transition.memory
    assert memory.stable_state == RegimeState.NARROW_RANGE


def test_width_subtype_change_does_not_reset_trend_exit_confirmation():
    config = _config()
    memory = StateMemory(stable_state=RegimeState.CHOPPY_DOWN, stable_days=10)
    for width in (.06, .04):
        features = _range_features(width)
        transition = apply_state_machine(
            classify_raw(features, good_quality(), config), features, good_quality(), memory, config
        )
        memory = transition.memory
    assert memory.stable_state == RegimeState.NARROW_RANGE
    assert memory.pending_days == 0


def test_formula_uses_seven_high_low_and_arithmetic_mean_of_close():
    bars = generate_demo_bars(140, seed=19)
    features = compute_feature_frame(bars, _config()).iloc[-1]
    window = bars.iloc[-7:]
    expected = (window.high.max() - window.low.min()) / window.close.mean()
    assert features.range_mean_pct == pytest.approx(expected)
    assert features.range_mean_close == pytest.approx(window.close.mean())
    assert features.range_mean_window == 7


def test_future_candles_cannot_change_target_and_incremental_equals_replay():
    bars = generate_demo_bars(145, seed=23)
    engine = KlineRegimeEngine(_config())
    before, state = engine.bootstrap_incremental(bars.iloc[:-1])
    update = engine.classify_incremental(bars, state)
    full = engine.classify_history(bars)
    assert update.result.to_dict() == full[-1].to_dict()
    assert before[-1].to_dict() == full[-2].to_dict()
    changed_future = bars.copy()
    changed_future.loc[changed_future.index[-1], ["open", "high", "low", "close"]] *= 3
    point = engine.classify_point_in_time(changed_future, before[-1].as_of_time)
    assert point.to_dict() == before[-1].to_dict()
    assert not update.result.features.preview_ready
    assert "PREVIEW" not in update.result.transition_rule


def test_closed_daily_record_has_no_preview_and_rejects_unclosed_target():
    bars = generate_demo_bars(140, seed=23)
    config = _config()
    result = KlineRegimeEngine(config).classify_latest(bars)
    close_time = pd.Timestamp(result.as_of_time) + pd.Timedelta(days=1)
    record = build_v25_regime_record(
        bars, pd.DataFrame(), result, config, decision_time=close_time.to_pydatetime()
    )
    assert record["preview_ready"] is False
    assert record["preview_hours"] is None
    assert record["preview_as_of_time"] is None
    assert record["preview_data_digest"] is None
    assert json.loads(record["features"])["range_mean_pct"] == pytest.approx(
        result.features.range_mean_pct
    )
    with pytest.raises(DataValidationError, match="has not closed"):
        build_v25_regime_record(
            bars, pd.DataFrame(), result, config, decision_time=result.as_of_time
        )


def test_closed_daily_card_describes_actual_cutoff_and_width():
    payload = dict(_payload(), closed_daily_only=True, range_mean_window=7, range_mean_pct=.043)
    rendered = json.dumps(build_algorithm_output_card(payload), ensure_ascii=False)
    assert "11小时预览" not in rendered
    assert "完整闭合UTC日K" in rendered
    assert "4.30%" in rendered


class _Connection:
    def __init__(self):
        self.stored = None
        self.commits = 0
        self.rollbacks = 0

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, *_):
        pass

    def fetchone(self):
        return self.stored

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        pass


def test_runner_avoids_hourly_download_and_preserves_existing_details(monkeypatch, tmp_path):
    from btc_kline_regime.preview_sync import runner as module

    bars = generate_demo_bars(140, seed=23)
    target = pd.Timestamp(bars.timestamp.iloc[-1]).date()
    connection = _Connection()
    writes = []

    def insert_missing(_connection, records):
        if connection.stored:
            return 0
        record = records[0]
        writes.extend(records)
        connection.stored = tuple(record[key] for key in (
            "calculation_version", "config_digest", "stable_state", "input_data_digest"
        ))
        return 1

    def no_download(**_):
        raise AssertionError("closed-daily mode attempted an hourly download")

    monkeypatch.setattr(module, "apply_v25_schema_migration", lambda _: None)
    monkeypatch.setattr(module, "fetch_stable_bars_frame", lambda *_, **__: bars)
    monkeypatch.setattr(module, "fetch_stable_algorithm_label", lambda *_, **__: None)
    monkeypatch.setattr(module, "insert_stable_algorithm_label", lambda *_, **__: True)
    monkeypatch.setattr(module, "insert_missing_regime_records", insert_missing)
    monkeypatch.setattr(module, "upsert_regime_records", no_download)
    runner = PreviewRegimeSyncRunner(
        runtime_dir=tmp_path, config=_config(), database=_database_settings(),
        connection_factory=lambda _: connection, downloader=no_download,
        now_factory=lambda: (pd.Timestamp(target, tz="UTC") + pd.Timedelta(days=1, hours=1)),
    )
    first = runner.sync_once()
    second = runner.sync_once()
    assert first["detailed_written"] == 1
    assert second["detailed_written"] == 0
    assert len(writes) == 1
    assert runner.state_path.exists()
    assert not runner.hourly_path.exists()
    connection.stored = ("older-version",) + connection.stored[1:]
    with pytest.raises(AlgorithmLabelConflictError, match="historical data was not overwritten"):
        runner.sync_once()
    assert len(writes) == 1
    assert connection.rollbacks == 1


def test_runner_rejects_today_even_if_database_marks_it_closed(tmp_path):
    connection = _Connection()
    runner = PreviewRegimeSyncRunner(
        runtime_dir=tmp_path, config=_config(), database=_database_settings(),
        connection_factory=lambda _: connection,
        now_factory=lambda: datetime(2026, 10, 17, 1, tzinfo=UTC),
    )
    with pytest.raises(PreviewSourceFreshnessError, match="has not closed"):
        runner.sync_once(target_date=datetime(2026, 10, 17).date())
    assert connection.commits == 0
