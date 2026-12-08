import pandas as pd
import pytest

from environment_features.adapters import (
    DataContractError,
    normalize_predictions,
    normalize_series,
)


def test_wide_series_and_source_symbols_are_normalized():
    frame = pd.DataFrame(
        {
            "date": ["2026-07-09", "2026-07-10"],
            "source": ["cross_asset", "cross_asset"],
            "scope": ["GLOBAL", "GLOBAL"],
            "DXY": [103.1, 103.5],
            "CL=F": [76.2, 77.4],
        }
    )
    result = normalize_series(frame)

    assert set(result["metric"]) == {"dxy", "wti"}
    assert len(result) == 4
    assert result["availability_assumed"].all()


def test_polymarket_outcome_arrays_are_exploded():
    frame = pd.DataFrame(
        {
            "timestamp": ["2026-07-10T00:00:00Z"],
            "market_id": ["market-1"],
            "outcomes": ['["YES", "NO"]'],
            "outcomePrices": ['["0.62", "0.38"]'],
            "volume": [1000],
            "liquidity": [500],
            "active": ["closed"],
        }
    )
    result = normalize_predictions(frame)

    assert result["outcome"].tolist() == ["YES", "NO"]
    assert result["probability"].tolist() == [0.62, 0.38]
    assert not result["active"].any()


def test_duplicate_series_point_in_time_key_is_rejected():
    frame = pd.DataFrame(
        {
            "timestamp": ["2026-07-10", "2026-07-10"],
            "source": ["fred", "fred"],
            "scope": ["MACRO", "MACRO"],
            "metric": ["DGS2", "DGS2"],
            "value": [4.3, 4.4],
        }
    )
    with pytest.raises(DataContractError, match="duplicate"):
        normalize_series(frame)
