from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .adapters import (
    DataBundle,
    normalize_holder_relations,
    normalize_holders,
    normalize_macro_events,
    normalize_predictions,
    normalize_series,
)


def generate_demo_bundle(
    days: int = 800,
    *,
    end: str | datetime | pd.Timestamp | None = None,
    seed: int = 17,
) -> DataBundle:
    if days < 120:
        raise ValueError("demo requires at least 120 days")
    rng = np.random.default_rng(seed)
    end_day = _utc(end or (datetime.now(UTC) - pd.Timedelta(days=1))).floor("D")
    dates = pd.date_range(end=end_day, periods=days, freq="D", tz="UTC")
    available = dates + pd.Timedelta(hours=8)

    series_parts: list[pd.DataFrame] = []

    def add_series(metric: str, values, source: str, unit: str = "") -> None:
        series_parts.append(
            pd.DataFrame(
                {
                    "observed_at": dates,
                    "available_at": available,
                    "source": source,
                    "scope": "BTC",
                    "metric": metric,
                    "value": values,
                    "unit": unit,
                }
            )
        )

    cycles = np.linspace(0.0, 10.0 * np.pi, days)
    oi = 13e9 * np.exp(np.cumsum(rng.normal(0.0006, 0.018, days)))
    funding = 0.00008 + 0.00012 * np.sin(cycles) + rng.normal(0.0, 0.00005, days)
    long_short = 1.0 + 0.12 * np.sin(cycles / 2.0) + rng.normal(0.0, 0.035, days)
    top_trader = 1.05 + 0.18 * np.sin(cycles / 2.0 + 0.4) + rng.normal(0.0, 0.04, days)
    add_series("total_oi_value", oi, "coinglass", "USD")
    add_series("funding_rate", funding, "coinglass", "ratio")
    add_series("long_short_ratio", long_short, "coinglass", "ratio")
    add_series("top_trader_ratio", top_trader, "coinglass", "ratio")

    active = 720_000 + np.cumsum(rng.normal(80, 4_500, days)) + 35_000 * np.sin(cycles / 3)
    new = 310_000 + np.cumsum(rng.normal(20, 2_800, days)) + 18_000 * np.sin(cycles / 2.5)
    address_growth = pd.Series(active).pct_change(30).fillna(0.0).to_numpy()
    exchange_balance = 2.4e6 + np.cumsum(rng.normal(0, 8_000, days))
    inflow = np.maximum(1_000, 42_000 + rng.normal(0, 8_500, days))
    outflow = np.maximum(1_000, 41_000 + rng.normal(0, 8_500, days))
    net_position = pd.Series(exchange_balance).diff().fillna(0.0).to_numpy()
    add_series("active_addresses", active, "glassnode", "count")
    add_series("new_addresses", new, "glassnode", "count")
    add_series("address_growth", address_growth, "glassnode", "ratio")
    add_series("exchange_balance", exchange_balance, "glassnode", "BTC")
    add_series("exchange_net_position_change", net_position, "glassnode", "BTC")
    add_series("exchange_inflow", inflow, "glassnode", "BTC")
    add_series("exchange_outflow", outflow, "glassnode", "BTC")
    add_series("circulating_supply", np.linspace(19.4e6, 19.9e6, days), "glassnode", "BTC")

    us2y = 4.1 + 0.35 * np.sin(cycles / 4.0) + np.cumsum(rng.normal(0, 0.015, days))
    us10y = 4.3 + 0.30 * np.sin(cycles / 4.2) + np.cumsum(rng.normal(0, 0.012, days))
    real_yield = 1.7 + 0.22 * np.sin(cycles / 5.0) + np.cumsum(rng.normal(0, 0.008, days))
    add_series("us2y", us2y, "fred", "percent")
    add_series("us10y", us10y, "fred", "percent")
    add_series("real_yield", real_yield, "fred", "percent")

    cross_assets = {
        "dxy": 102.0 * np.exp(np.cumsum(rng.normal(0, 0.0025, days))),
        "eurusd": 1.08 * np.exp(np.cumsum(rng.normal(0, 0.0028, days))),
        "usdjpy": 145.0 * np.exp(np.cumsum(rng.normal(0, 0.0035, days))),
        "usdcnh": 7.2 * np.exp(np.cumsum(rng.normal(0, 0.0016, days))),
        "wti": 78.0 * np.exp(np.cumsum(rng.normal(0, 0.015, days))),
        "brent": 82.0 * np.exp(np.cumsum(rng.normal(0, 0.014, days))),
        "gold": 2_400.0 * np.exp(np.cumsum(rng.normal(0, 0.008, days))),
        "copper": 4.2 * np.exp(np.cumsum(rng.normal(0, 0.012, days))),
    }
    for metric, values in cross_assets.items():
        add_series(metric, values, "cross_asset", "index_or_price")

    monthly_dates = dates[::30]
    monthly_available = monthly_dates + pd.Timedelta(hours=14)
    monthly_metrics = {
        "cpi_yoy": 3.0 + 0.5 * np.sin(np.linspace(0, 4 * np.pi, len(monthly_dates))),
        "pce_yoy": 2.7 + 0.4 * np.sin(np.linspace(0, 4 * np.pi, len(monthly_dates)) + 0.3),
        "cpi_mom": 0.2 + rng.normal(0, 0.08, len(monthly_dates)),
        "pce_mom": 0.18 + rng.normal(0, 0.06, len(monthly_dates)),
        "nonfarm_payrolls": 180.0 + rng.normal(0, 35, len(monthly_dates)),
        "unemployment_rate": 4.0 + rng.normal(0, 0.12, len(monthly_dates)),
        "gdp_growth": 2.1 + rng.normal(0, 0.35, len(monthly_dates)),
        "gdp_revision": rng.normal(0, 0.15, len(monthly_dates)),
    }
    for metric, values in monthly_metrics.items():
        source = "bea" if metric.startswith("gdp") else "fred"
        series_parts.append(
            pd.DataFrame(
                {
                    "observed_at": monthly_dates,
                    "available_at": monthly_available,
                    "source": source,
                    "scope": "MACRO",
                    "metric": metric,
                    "value": values,
                    "unit": "percent_or_index",
                }
            )
        )

    exchange_names = ("binance", "okx", "bybit", "deribit")
    symbol_names = ("BTC", "ETH", "SOL", "XRP", "BNB")
    cross_rows: list[dict[str, object]] = []
    for index, day in enumerate(dates):
        oi_weights = rng.dirichlet([5.0, 2.5, 2.0, 1.0])
        for exchange, weight in zip(exchange_names, oi_weights, strict=True):
            cross_rows.append(_dimension_row(day, exchange, "oi_by_exchange", oi[index] * weight))
            cross_rows.append(
                _dimension_row(
                    day,
                    exchange,
                    "funding_by_exchange",
                    funding[index] + rng.normal(0, 0.000025),
                )
            )
        symbol_changes = rng.normal(0, 0.035, len(symbol_names))
        for rank, (symbol, change) in enumerate(
            sorted(
                zip(symbol_names, symbol_changes, strict=True),
                key=lambda item: item[1],
                reverse=True,
            ),
            start=1,
        ):
            cross_rows.append(_dimension_row(day, symbol, "oi_change_by_symbol", change))
            cross_rows.append(_dimension_row(day, symbol, "oi_change_ranking", rank))
        for zone in ("lower_1", "lower_2", "upper_1", "upper_2"):
            cross_rows.append(_dimension_row(day, zone, "oi_heatmap", rng.uniform(0.1, 1.0)))
    series_parts.append(pd.DataFrame(cross_rows))
    series = normalize_series(pd.concat(series_parts, ignore_index=True))

    holders = normalize_holders(_demo_holders(rng, dates[-60:]))
    relations = normalize_holder_relations(_demo_relations(rng, dates[-30:]))
    predictions = normalize_predictions(_demo_predictions(rng, dates))
    macro_events = normalize_macro_events(_demo_macro_events(rng, monthly_dates, end_day))
    return DataBundle(series, holders, relations, predictions, macro_events)


def write_demo_data(
    output_dir: str | Path,
    *,
    days: int = 800,
    end: str | datetime | pd.Timestamp | None = None,
    seed: int = 17,
) -> DataBundle:
    bundle = generate_demo_bundle(days, end=end, seed=seed)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    bundle.series.to_csv(root / "series.csv", index=False)
    bundle.holders.to_csv(root / "holders.csv", index=False)
    bundle.holder_relations.to_csv(root / "holder_relations.csv", index=False)
    bundle.predictions.to_csv(root / "prediction_markets.csv", index=False)
    bundle.macro_events.to_csv(root / "macro_events.csv", index=False)
    return bundle


def _dimension_row(
    day: pd.Timestamp,
    dimension: str,
    metric: str,
    value: float,
) -> dict[str, object]:
    return {
        "observed_at": day,
        "available_at": day + pd.Timedelta(hours=8),
        "source": "coinglass",
        "scope": "BTC",
        "metric": metric,
        "value": value,
        "unit": "source_unit",
        "dimension_type": "exchange"
        if dimension.lower() in {"binance", "okx", "bybit", "deribit"}
        else "bucket",
        "dimension_value": dimension,
    }


def _demo_holders(rng: np.random.Generator, dates: pd.DatetimeIndex) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    addresses = [f"holder_{index:03d}" for index in range(75)]
    base = rng.dirichlet(np.linspace(3.0, 0.6, len(addresses))) * 0.68
    for day in dates:
        shares = np.maximum(0.0, base * (1.0 + rng.normal(0, 0.025, len(base))))
        shares *= 0.68 / shares.sum()
        order = np.argsort(shares)[::-1]
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        for index, address in enumerate(addresses):
            rows.append(
                {
                    "observed_at": day,
                    "available_at": day + pd.Timedelta(hours=10),
                    "source": "bubblemaps",
                    "scope": "BTC",
                    "token_address": "btc",
                    "chain": "bitcoin",
                    "holder_address": address,
                    "cluster_id": f"cluster_{index // 5:02d}",
                    "node_type": "cex" if index < 4 else ("contract" if index < 7 else "wallet"),
                    "balance": shares[index] * 19.8e6,
                    "percentage_supply": shares[index],
                    "rank": int(ranks[index]),
                }
            )
    return pd.DataFrame(rows)


def _demo_relations(rng: np.random.Generator, dates: pd.DatetimeIndex) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    nodes = [f"holder_{index:03d}" for index in range(40)]
    for day in dates:
        for _ in range(30):
            source, target = rng.choice(nodes, size=2, replace=False)
            rows.append(
                {
                    "observed_at": day + pd.Timedelta(hours=int(rng.integers(0, 24))),
                    "available_at": day + pd.Timedelta(days=1, hours=1),
                    "source": "bubblemaps",
                    "scope": "BTC",
                    "from_address": source,
                    "to_address": target,
                    "from_node_type": "cex" if source in nodes[:4] else "wallet",
                    "to_node_type": "cex" if target in nodes[:4] else "wallet",
                    "cluster_id": f"cluster_{int(source.split('_')[-1]) // 5:02d}",
                    "relation_type": "transfer",
                    "transfer_amount": float(rng.lognormal(5.0, 1.0)),
                }
            )
    return pd.DataFrame(rows)


def _demo_predictions(rng: np.random.Generator, dates: pd.DatetimeIndex) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    markets = [f"btc_macro_{index}" for index in range(4)]
    base = np.array([0.42, 0.55, 0.63, 0.36])
    probability = base.copy()
    end_date = dates[-1] + pd.Timedelta(days=120)
    for day in dates:
        probability = np.clip(probability + rng.normal(0, 0.012, len(markets)), 0.05, 0.95)
        for index, market in enumerate(markets):
            volume = float(rng.lognormal(11.0, 0.35))
            liquidity = float(rng.lognormal(10.5, 0.3))
            for outcome, value in (("YES", probability[index]), ("NO", 1.0 - probability[index])):
                rows.append(
                    {
                        "observed_at": day,
                        "available_at": day + pd.Timedelta(hours=1),
                        "source": "polymarket",
                        "scope": "BTC",
                        "event_id": f"event_{index}",
                        "market_id": market,
                        "outcome": outcome,
                        "probability": value,
                        "volume": volume,
                        "liquidity": liquidity,
                        "open_interest": liquidity * 0.7,
                        "end_date": end_date,
                        "active": True,
                    }
                )
    return pd.DataFrame(rows)


def _demo_macro_events(
    rng: np.random.Generator,
    dates: pd.DatetimeIndex,
    end_day: pd.Timestamp,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    specs = (
        ("CPI YoY", "cpi", 3.0, 0.18),
        ("Core CPI YoY", "core_cpi", 3.2, 0.15),
        ("PCE Price Index", "pce", 2.7, 0.12),
        ("Nonfarm Payrolls", "nonfarm", 180.0, 25.0),
        ("Unemployment Rate", "unemployment", 4.0, 0.10),
    )
    for month_index, day in enumerate(dates):
        release = day + pd.Timedelta(hours=13)
        for event_index, (name, category, forecast, noise) in enumerate(specs):
            actual = forecast + rng.normal(0, noise)
            rows.append(
                {
                    "event_id": f"{category}_{month_index}",
                    "event_time": release + pd.Timedelta(minutes=event_index),
                    "available_at": release + pd.Timedelta(hours=1, minutes=event_index),
                    "source": "trading_economics",
                    "country": "US",
                    "event_name": name,
                    "category": category,
                    "actual": actual,
                    "forecast": forecast,
                    "previous": forecast - noise / 2,
                    "revised": forecast - noise / 3,
                    "importance": 3,
                    "unit": "percent_or_index",
                    "vintage_id": "initial",
                }
            )
    for offset, name in ((2, "FOMC Rate Decision"), (5, "US CPI Release")):
        rows.append(
            {
                "event_id": f"scheduled_{offset}",
                "event_time": end_day + pd.Timedelta(days=offset, hours=18),
                "available_at": end_day + pd.Timedelta(hours=8),
                "source": "trading_economics",
                "country": "US",
                "event_name": name,
                "category": "scheduled",
                "importance": 3,
                "vintage_id": "calendar",
            }
        )
    return pd.DataFrame(rows)


def _utc(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
