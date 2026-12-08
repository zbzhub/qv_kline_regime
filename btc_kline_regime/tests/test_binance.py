from unittest.mock import patch

from btc_kline_regime.binance import (
    DAY_MS,
    HOUR_MS,
    download_spot_daily_klines,
    download_spot_hourly_klines,
)


def test_binance_payload_maps_to_closed_daily_bars():
    row = [
        1_600_000_000_000,
        "100",
        "110",
        "90",
        "105",
        "10",
        1_600_000_000_000 + DAY_MS - 1,
        "1000",
        20,
        "6",
        "600",
        "0",
    ]
    with patch("btc_kline_regime.calculation.binance._request_json", return_value=[row]):
        frame = download_spot_daily_klines(
            start="2020-09-13", end="2020-09-14", base_url="https://example.test"
        )
    assert len(frame) == 1
    assert frame.iloc[0]["close"] == 105.0
    assert bool(frame.iloc[0]["is_closed"])


def test_binance_hourly_download_uses_hour_interval_and_pagination_step():
    row = [
        1_600_000_000_000,
        "100",
        "110",
        "90",
        "105",
        "10",
        1_600_000_000_000 + HOUR_MS - 1,
        "1000",
        20,
        "6",
        "600",
        "0",
    ]
    with patch(
        "btc_kline_regime.calculation.binance._request_json", return_value=[row]
    ) as request:
        frame = download_spot_hourly_klines(
            start="2020-09-13", end="2020-09-14", base_url="https://example.test"
        )
    assert len(frame) == 1
    assert "interval=1h" in request.call_args.args[0]
    assert frame.iloc[0]["validation_version"] == "binance_spot_1h_download_v1"
