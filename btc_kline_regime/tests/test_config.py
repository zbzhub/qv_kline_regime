from dataclasses import replace
from pathlib import Path

import pytest

from btc_kline_regime.config import RegimeConfig, config_digest, load_config


def test_default_config_is_valid():
    config = RegimeConfig()
    config.validate()
    assert config.windows.shape == 30
    assert config.data.min_bars == 90


def test_checked_in_config_loads():
    path = Path(__file__).parents[1] / "configs" / "default.toml"
    config = load_config(path)
    assert config.model.version == "v2.3.3"
    assert config.model.algorithm == "v2"
    assert config.range.narrow_enter < config.range.raw_split < config.range.wide_enter


def test_direction_priority_candidate_config_loads():
    path = Path(__file__).parents[1] / "configs" / "v2.4.direction.toml"

    config = load_config(path)

    assert config.model.version == "v2.4.0-direction-candidate"
    assert config.direction_priority.enabled
    assert config.direction_priority.confirmation_days == 2
    assert config.direction_priority.up_score_threshold == 40.0
    assert config.direction_priority.down_score_threshold == 20.0


def test_config_digest_changes_when_calculation_parameters_change():
    config = RegimeConfig()
    changed = replace(
        config,
        adaptive_trend=replace(config.adaptive_trend, evidence_threshold=53.0),
    )
    assert config_digest(config) != config_digest(changed)


def test_unknown_config_key_fails(tmp_path):
    config_path = tmp_path / "bad.toml"
    config_path.write_text("[trend]\nunknown = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown TrendSettings fields"):
        load_config(config_path)
