from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class DataContractError(ValueError):
    """Raised when source data cannot be normalized without ambiguity."""


SERIES_COLUMNS = (
    "observed_at",
    "available_at",
    "source",
    "scope",
    "metric",
    "value",
    "unit",
    "dimension_type",
    "dimension_value",
    "is_backfilled",
    "anomaly_flag",
    "availability_assumed",
)
HOLDER_COLUMNS = (
    "observed_at",
    "available_at",
    "source",
    "scope",
    "token_address",
    "chain",
    "holder_address",
    "cluster_id",
    "node_type",
    "balance",
    "percentage_supply",
    "rank",
    "is_backfilled",
    "anomaly_flag",
    "availability_assumed",
)
RELATION_COLUMNS = (
    "observed_at",
    "available_at",
    "source",
    "scope",
    "from_address",
    "to_address",
    "from_node_type",
    "to_node_type",
    "cluster_id",
    "relation_type",
    "transfer_amount",
    "is_backfilled",
    "anomaly_flag",
    "availability_assumed",
)
PREDICTION_COLUMNS = (
    "observed_at",
    "available_at",
    "source",
    "scope",
    "event_id",
    "market_id",
    "outcome",
    "probability",
    "volume",
    "liquidity",
    "open_interest",
    "end_date",
    "active",
    "is_backfilled",
    "anomaly_flag",
    "availability_assumed",
)
MACRO_COLUMNS = (
    "event_id",
    "event_time",
    "available_at",
    "source",
    "country",
    "event_name",
    "category",
    "actual",
    "forecast",
    "previous",
    "revised",
    "importance",
    "unit",
    "vintage_id",
    "is_backfilled",
    "anomaly_flag",
    "availability_assumed",
)


METRIC_ALIASES = {
    "oi": "total_oi_value",
    "open_interest": "total_oi_value",
    "total_open_interest": "total_oi_value",
    "open_interest_value": "total_oi_value",
    "oi_by_exchange": "oi_by_exchange",
    "oi_change_by_symbol": "oi_change_by_symbol",
    "oi_change_ranking": "oi_change_ranking",
    "oi_heatmap": "oi_heatmap",
    "funding": "funding_rate",
    "funding_rate": "funding_rate",
    "funding_by_exchange": "funding_by_exchange",
    "exchange_funding_compare": "funding_by_exchange",
    "exchange_long_short_ratio": "long_short_ratio",
    "top_trader_long_short_ratio": "top_trader_ratio",
    "active_addresses": "active_addresses",
    "new_addresses": "new_addresses",
    "address_growth": "address_growth",
    "exchange_balance": "exchange_balance",
    "exchange_net_position_change": "exchange_net_position_change",
    "exchange_inflow": "exchange_inflow",
    "exchange_outflow": "exchange_outflow",
    "exchange_netflow": "exchange_netflow",
    "liquid_supply": "circulating_supply",
    "circulating_supply": "circulating_supply",
    "dgs2": "us2y",
    "us2y": "us2y",
    "us_2y": "us2y",
    "dgs10": "us10y",
    "us10y": "us10y",
    "us_10y": "us10y",
    "dfii10": "real_yield",
    "real_yield": "real_yield",
    "t10y2y": "yield_curve_10y2y",
    "dxy": "dxy",
    "dx_y_nyb": "dxy",
    "eurusd": "eurusd",
    "eurusd_x": "eurusd",
    "usdjpy": "usdjpy",
    "usdjpy_x": "usdjpy",
    "jpy_x": "usdjpy",
    "usdcnh": "usdcnh",
    "usdcnh_x": "usdcnh",
    "cnh_x": "usdcnh",
    "cl_f": "wti",
    "wti": "wti",
    "bz_f": "brent",
    "brent": "brent",
    "gc_f": "gold",
    "gold": "gold",
    "hg_f": "copper",
    "copper": "copper",
    "cpi_yoy": "cpi_yoy",
    "core_cpi_yoy": "core_cpi_yoy",
    "pce_yoy": "pce_yoy",
    "cpi_mom": "cpi_mom",
    "pce_mom": "pce_mom",
    "nonfarm": "nonfarm_payrolls",
    "nonfarm_payrolls": "nonfarm_payrolls",
    "unemployment": "unemployment_rate",
    "unemployment_rate": "unemployment_rate",
    "gdp": "gdp_growth",
    "gdp_growth": "gdp_growth",
    "gdp_revision": "gdp_revision",
}


@dataclass(frozen=True)
class DataBundle:
    series: pd.DataFrame
    holders: pd.DataFrame
    holder_relations: pd.DataFrame
    predictions: pd.DataFrame
    macro_events: pd.DataFrame

    @classmethod
    def empty(cls) -> DataBundle:
        return cls(
            series=_empty(SERIES_COLUMNS),
            holders=_empty(HOLDER_COLUMNS),
            holder_relations=_empty(RELATION_COLUMNS),
            predictions=_empty(PREDICTION_COLUMNS),
            macro_events=_empty(MACRO_COLUMNS),
        )

    def point_in_time(self, as_of_time: pd.Timestamp) -> DataBundle:
        cutoff = _utc_timestamp(as_of_time)
        return DataBundle(
            series=_pit_filter(self.series, cutoff, observed_column="observed_at"),
            holders=_pit_filter(self.holders, cutoff, observed_column="observed_at"),
            holder_relations=_pit_filter(
                self.holder_relations, cutoff, observed_column="observed_at"
            ),
            predictions=_pit_filter(self.predictions, cutoff, observed_column="observed_at"),
            macro_events=_pit_filter(self.macro_events, cutoff, observed_column=None),
        )

    def validation_summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for name in ("series", "holders", "holder_relations", "predictions", "macro_events"):
            frame = getattr(self, name)
            available = (
                frame["available_at"] if not frame.empty else pd.Series(dtype="datetime64[ns, UTC]")
            )
            summary[name] = {
                "rows": len(frame),
                "first_available_at": _iso_or_none(available.min() if len(available) else None),
                "last_available_at": _iso_or_none(available.max() if len(available) else None),
                "sources": sorted(frame["source"].dropna().astype(str).unique().tolist())
                if "source" in frame
                else [],
            }
        if not self.series.empty:
            summary["series"]["metrics"] = sorted(self.series["metric"].unique().tolist())
        return summary


def load_data_bundle(input_dir: str | Path) -> DataBundle:
    directory = Path(input_dir)
    if not directory.exists():
        raise FileNotFoundError(directory)
    if not directory.is_dir():
        raise DataContractError(f"input path must be a directory: {directory}")

    return DataBundle(
        series=normalize_series(_load_optional(directory, "series")),
        holders=normalize_holders(_load_optional(directory, "holders")),
        holder_relations=normalize_holder_relations(_load_optional(directory, "holder_relations")),
        predictions=normalize_predictions(_load_optional(directory, "prediction_markets")),
        macro_events=normalize_macro_events(_load_optional(directory, "macro_events")),
    )


def normalize_series(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return _empty(SERIES_COLUMNS)
    values = _snake_columns(frame)
    values = _rename(
        values,
        {
            "timestamp": "observed_at",
            "observation_date": "observed_at",
            "date": "observed_at",
            "datetime": "observed_at",
            "time": "observed_at",
            "source_time": "available_at",
            "ingested_at": "available_at",
            "published_at": "available_at",
            "symbol": "scope",
            "asset": "scope",
            "series_id": "metric",
            "indicator": "metric",
            "metric_name": "metric",
            "latest_price": "value",
            "price": "value",
            "close": "value",
            "backfilled": "is_backfilled",
            "repaired": "is_backfilled",
            "anomaly": "anomaly_flag",
        },
    )
    if "observed_at" not in values:
        raise DataContractError("series requires observed_at/timestamp/date")

    if "metric" not in values or "value" not in values:
        metadata = {
            "observed_at",
            "available_at",
            "source",
            "scope",
            "unit",
            "dimension_type",
            "dimension_value",
            "exchange",
            "is_backfilled",
            "anomaly_flag",
        }
        value_columns = [column for column in values.columns if column not in metadata]
        if not value_columns:
            raise DataContractError("series requires metric/value columns or a wide metric layout")
        values = values.melt(
            id_vars=[column for column in values.columns if column in metadata],
            value_vars=value_columns,
            var_name="metric",
            value_name="value",
        )

    values = _with_common_columns(values, observed_column="observed_at", default_source="unknown")
    values["metric"] = values["metric"].map(_canonical_metric)
    if "dimension_type" not in values:
        values["dimension_type"] = ""
    if "dimension_value" not in values:
        values["dimension_value"] = ""
    if "exchange" in values:
        empty_dimension = values["dimension_value"].astype(str).eq("")
        values.loc[empty_dimension, "dimension_type"] = "exchange"
        values.loc[empty_dimension, "dimension_value"] = values.loc[
            empty_dimension, "exchange"
        ].astype(str)
    if "unit" not in values:
        values["unit"] = ""
    values["value"] = _numeric(values["value"], "series.value")
    values = values.dropna(subset=["value"])
    values["scope"] = values["scope"].fillna("BTC").astype(str).str.upper()
    values["dimension_type"] = values["dimension_type"].fillna("").astype(str).str.lower()
    values["dimension_value"] = values["dimension_value"].fillna("").astype(str)
    values["unit"] = values["unit"].fillna("").astype(str)
    values = values.loc[:, SERIES_COLUMNS].sort_values("observed_at", kind="stable")
    _reject_duplicates(
        values,
        ["observed_at", "source", "scope", "metric", "dimension_type", "dimension_value"],
        "series",
    )
    return values.reset_index(drop=True)


def normalize_holders(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return _empty(HOLDER_COLUMNS)
    values = _snake_columns(frame)
    values = _rename(
        values,
        {
            "timestamp": "observed_at",
            "date": "observed_at",
            "updated_at": "observed_at",
            "source_time": "available_at",
            "ingested_at": "available_at",
            "token": "scope",
            "symbol": "scope",
            "address": "holder_address",
            "holder": "holder_address",
            "percentage": "percentage_supply",
            "holder_percentage": "percentage_supply",
            "holding_percentage": "percentage_supply",
            "node_label": "node_type",
            "backfilled": "is_backfilled",
            "anomaly": "anomaly_flag",
        },
    )
    required = {"observed_at", "holder_address", "percentage_supply"}
    _require(values, required, "holders")
    values = _with_common_columns(values, observed_column="observed_at", default_source="holder")
    values["percentage_supply"] = _numeric(values["percentage_supply"], "holders.percentage_supply")
    maximum = values["percentage_supply"].dropna().max()
    if pd.notna(maximum) and maximum > 1:
        if maximum <= 100:
            values["percentage_supply"] = values["percentage_supply"] / 100.0
        else:
            raise DataContractError("holders.percentage_supply must be a ratio or percentage")
    for column, default in (
        ("token_address", ""),
        ("chain", ""),
        ("cluster_id", ""),
        ("node_type", "wallet"),
        ("balance", np.nan),
        ("rank", np.nan),
    ):
        if column not in values:
            values[column] = default
    values["balance"] = _numeric(values["balance"], "holders.balance")
    values["rank"] = _numeric(values["rank"], "holders.rank")
    values["scope"] = values["scope"].fillna("BTC").astype(str).str.upper()
    values["node_type"] = values["node_type"].fillna("wallet").astype(str).str.lower()
    values = values.loc[:, HOLDER_COLUMNS].sort_values("observed_at", kind="stable")
    _reject_duplicates(
        values,
        ["observed_at", "source", "scope", "holder_address"],
        "holders",
    )
    return values.reset_index(drop=True)


def normalize_holder_relations(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return _empty(RELATION_COLUMNS)
    values = _snake_columns(frame)
    values = _rename(
        values,
        {
            "timestamp": "observed_at",
            "date": "observed_at",
            "transfer_time": "observed_at",
            "source_time": "available_at",
            "ingested_at": "available_at",
            "token": "scope",
            "symbol": "scope",
            "amount": "transfer_amount",
            "backfilled": "is_backfilled",
            "anomaly": "anomaly_flag",
        },
    )
    _require(
        values, {"observed_at", "from_address", "to_address", "transfer_amount"}, "holder_relations"
    )
    values = _with_common_columns(values, observed_column="observed_at", default_source="holder")
    for column, default in (
        ("from_node_type", "unknown"),
        ("to_node_type", "unknown"),
        ("cluster_id", ""),
        ("relation_type", "transfer"),
    ):
        if column not in values:
            values[column] = default
    values["transfer_amount"] = _numeric(
        values["transfer_amount"], "holder_relations.transfer_amount"
    )
    values["scope"] = values["scope"].fillna("BTC").astype(str).str.upper()
    values["from_node_type"] = values["from_node_type"].astype(str).str.lower()
    values["to_node_type"] = values["to_node_type"].astype(str).str.lower()
    values = values.loc[:, RELATION_COLUMNS].sort_values("observed_at", kind="stable")
    return values.reset_index(drop=True)


def normalize_predictions(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return _empty(PREDICTION_COLUMNS)
    values = _snake_columns(frame)
    values = _rename(
        values,
        {
            "timestamp": "observed_at",
            "date": "observed_at",
            "source_time": "available_at",
            "ingested_at": "available_at",
            "enddate": "end_date",
            "end_time": "end_date",
            "eventid": "event_id",
            "marketid": "market_id",
            "outcome_price": "probability",
            "outcomeprices": "outcome_prices",
            "openinterest": "open_interest",
            "status_active": "active",
            "backfilled": "is_backfilled",
            "anomaly": "anomaly_flag",
        },
    )
    if "observed_at" not in values:
        raise DataContractError("prediction_markets requires observed_at/timestamp")
    values = _explode_prediction_outcomes(values)
    _require(values, {"market_id", "probability"}, "prediction_markets")
    values = _with_common_columns(
        values, observed_column="observed_at", default_source="polymarket"
    )
    for column, default in (
        ("event_id", ""),
        ("outcome", "YES"),
        ("volume", np.nan),
        ("liquidity", np.nan),
        ("open_interest", np.nan),
        ("end_date", pd.NaT),
        ("active", True),
    ):
        if column not in values:
            values[column] = default
    for column in ("probability", "volume", "liquidity", "open_interest"):
        values[column] = _numeric(values[column], f"prediction_markets.{column}")
    if values["probability"].dropna().gt(1).any():
        if values["probability"].dropna().le(100).all():
            values["probability"] = values["probability"] / 100.0
        else:
            raise DataContractError("prediction probability must be in [0,1] or [0,100]")
    if values["probability"].dropna().lt(0).any():
        raise DataContractError("prediction probability cannot be negative")
    values["end_date"] = pd.to_datetime(values["end_date"], utc=True, errors="coerce")
    values["active"] = values["active"].map(_as_bool).fillna(True).astype(bool)
    values["scope"] = values["scope"].fillna("BTC").astype(str).str.upper()
    values["outcome"] = values["outcome"].fillna("YES").astype(str)
    values = values.loc[:, PREDICTION_COLUMNS].sort_values("observed_at", kind="stable")
    _reject_duplicates(
        values,
        ["observed_at", "source", "market_id", "outcome"],
        "prediction_markets",
    )
    return values.reset_index(drop=True)


def normalize_macro_events(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return _empty(MACRO_COLUMNS)
    values = _snake_columns(frame)
    values = _rename(
        values,
        {
            "id": "event_id",
            "date": "event_time",
            "timestamp": "event_time",
            "publish_time": "available_at",
            "published_at": "available_at",
            "ingested_at": "available_at",
            "event": "event_name",
            "name": "event_name",
            "importance_level": "importance",
            "revised_previous": "revised",
            "vintage": "vintage_id",
            "backfilled": "is_backfilled",
            "anomaly": "anomaly_flag",
        },
    )
    _require(values, {"event_time", "event_name"}, "macro_events")
    values["event_time"] = _datetime(values["event_time"], "macro_events.event_time")
    availability_assumed = "available_at" not in values
    if availability_assumed:
        values["available_at"] = values["event_time"]
    values["available_at"] = _datetime(values["available_at"], "macro_events.available_at")
    values["availability_assumed"] = availability_assumed
    for column, default in (
        ("event_id", ""),
        ("source", "trading_economics"),
        ("country", ""),
        ("category", ""),
        ("actual", np.nan),
        ("forecast", np.nan),
        ("previous", np.nan),
        ("revised", np.nan),
        ("importance", 0),
        ("unit", ""),
        ("vintage_id", ""),
        ("is_backfilled", False),
        ("anomaly_flag", False),
    ):
        if column not in values:
            values[column] = default
    for column in ("actual", "forecast", "previous", "revised"):
        values[column] = _numeric(values[column], f"macro_events.{column}")
    values["importance"] = values["importance"].map(_importance)
    values["is_backfilled"] = values["is_backfilled"].map(_as_bool).fillna(False).astype(bool)
    values["anomaly_flag"] = values["anomaly_flag"].map(_as_bool).fillna(False).astype(bool)
    values["source"] = values["source"].fillna("trading_economics").astype(str).str.lower()
    values["event_id"] = values["event_id"].fillna("").astype(str)
    empty_ids = values["event_id"].eq("")
    values.loc[empty_ids, "event_id"] = (
        values.loc[empty_ids, "source"].astype(str)
        + "_"
        + values.loc[empty_ids, "event_name"].map(_snake_case)
        + "_"
        + values.loc[empty_ids, "event_time"].dt.strftime("%Y%m%d%H%M")
    )
    values = values.loc[:, MACRO_COLUMNS].sort_values("event_time", kind="stable")
    _reject_duplicates(values, ["event_id", "available_at", "vintage_id"], "macro_events")
    return values.reset_index(drop=True)


def _load_optional(directory: Path, stem: str) -> pd.DataFrame | None:
    matches = [
        path
        for suffix in (".parquet", ".pq", ".csv", ".json", ".jsonl")
        if (path := directory / f"{stem}{suffix}").exists()
    ]
    if len(matches) > 1:
        raise DataContractError(
            f"multiple files found for {stem}: {[str(path) for path in matches]}"
        )
    if not matches:
        return None
    path = matches[0]
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".jsonl":
        return pd.read_json(path, lines=True)
    return pd.read_json(path)


def _with_common_columns(
    frame: pd.DataFrame,
    *,
    observed_column: str,
    default_source: str,
) -> pd.DataFrame:
    values = frame.copy()
    values[observed_column] = _datetime(values[observed_column], observed_column)
    availability_assumed = "available_at" not in values
    if availability_assumed:
        values["available_at"] = values[observed_column]
    values["available_at"] = _datetime(values["available_at"], "available_at")
    values["availability_assumed"] = availability_assumed
    if "source" not in values:
        values["source"] = default_source
    if "scope" not in values:
        values["scope"] = "BTC"
    if "is_backfilled" not in values:
        values["is_backfilled"] = False
    if "anomaly_flag" not in values:
        values["anomaly_flag"] = False
    values["source"] = values["source"].fillna(default_source).astype(str).str.lower()
    values["is_backfilled"] = values["is_backfilled"].map(_as_bool).fillna(False).astype(bool)
    values["anomaly_flag"] = values["anomaly_flag"].map(_as_bool).fillna(False).astype(bool)
    return values


def _explode_prediction_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    if "probability" in frame:
        return frame
    if "outcome_prices" not in frame:
        return frame
    exploded: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        prices = _parse_list(row.get("outcome_prices"))
        outcomes = _parse_list(row.get("outcomes")) or [
            f"OUTCOME_{index}" for index in range(len(prices))
        ]
        if len(prices) != len(outcomes):
            raise DataContractError("prediction outcomes and outcome_prices have different lengths")
        for outcome, probability in zip(outcomes, prices, strict=True):
            expanded = dict(row)
            expanded["outcome"] = outcome
            expanded["probability"] = probability
            exploded.append(expanded)
    return pd.DataFrame(exploded)


def _parse_list(value: Any) -> list[Any]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise DataContractError(f"cannot parse list value: {value!r}") from exc
    return parsed if isinstance(parsed, list) else [parsed]


def _snake_columns(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.copy()
    values.columns = [_snake_case(column) for column in values.columns]
    return values


def _rename(frame: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    mapping = {
        column: aliases[column]
        for column in frame.columns
        if column in aliases and aliases[column] not in frame.columns
    }
    return frame.rename(columns=mapping)


def _canonical_metric(value: Any) -> str:
    normalized = _snake_case(value)
    return METRIC_ALIASES.get(normalized, normalized)


def _snake_case(value: Any) -> str:
    text = str(value).strip()
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return text


def _datetime(series: pd.Series, field: str) -> pd.Series:
    values = pd.to_datetime(series, utc=True, errors="coerce")
    if values.isna().any() and series.notna().any():
        raise DataContractError(f"{field} contains invalid timestamps")
    return values


def _numeric(series: pd.Series, field: str) -> pd.Series:
    def parse(value: Any) -> float:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return np.nan
        if isinstance(value, (int, float, np.number)):
            return float(value)
        text = str(value).strip().replace(",", "")
        if text in {"", ".", "-", "null", "None", "nan"}:
            return np.nan
        percentage = text.endswith("%")
        if percentage:
            text = text[:-1]
        multiplier = 1.0
        if text and text[-1].upper() in {"K", "M", "B", "T"}:
            multiplier = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[text[-1].upper()]
            text = text[:-1]
        try:
            number = float(text) * multiplier
        except ValueError as exc:
            raise DataContractError(f"{field} contains a non-numeric value: {value!r}") from exc
        return number / 100.0 if percentage else number

    return series.map(parse)


def _importance(value: Any) -> int:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    if isinstance(value, (int, float, np.number)):
        return int(np.clip(round(float(value)), 0, 3))
    normalized = str(value).strip().lower()
    return {"low": 1, "medium": 2, "high": 3, "低": 1, "中": 2, "高": 3}.get(normalized, 0)


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, np.integer)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "active", "open", "是"}:
        return True
    if normalized in {"false", "0", "no", "n", "inactive", "closed", "否"}:
        return False
    return None


def _require(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise DataContractError(f"{name} is missing required columns: {sorted(missing)}")


def _reject_duplicates(frame: pd.DataFrame, keys: list[str], name: str) -> None:
    duplicate = frame.duplicated(keys, keep=False)
    if duplicate.any():
        sample = frame.loc[duplicate, keys].head(3).to_dict(orient="records")
        raise DataContractError(f"{name} contains duplicate point-in-time keys: {sample}")


def _empty(columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _utc_timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _pit_filter(
    frame: pd.DataFrame,
    cutoff: pd.Timestamp,
    *,
    observed_column: str | None,
) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    mask = frame["available_at"] <= cutoff
    if observed_column:
        mask &= frame[observed_column] <= cutoff
    return frame.loc[mask].copy().reset_index(drop=True)


def _iso_or_none(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).isoformat().replace("+00:00", "Z")
