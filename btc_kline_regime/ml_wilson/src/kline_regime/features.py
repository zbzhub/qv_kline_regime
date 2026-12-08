from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


CORE_WINDOWS = (3, 5, 7, 10, 14, 20, 30, 60)
LONG_WINDOWS = (90, 120)


@dataclass(frozen=True)
class FeatureBundle:
    frame: pd.DataFrame
    groups: dict[str, list[str]]

    def columns_for(self, feature_set: str) -> list[str]:
        mapping = {
            "core": ("core",),
            "core_lag": ("core", "lag"),
            "core_smooth": ("core", "smooth"),
            "core_lag_smooth": ("core", "lag", "smooth"),
            "core_structure": ("core", "structure"),
            "core_structure_lag_smooth": ("core", "structure", "lag", "smooth"),
            "lean_lag_smooth": ("lean", "lag", "smooth"),
            "long_core_lag_smooth": ("long_core", "lag", "smooth"),
            "core_long_lag_smooth": ("core", "long", "lag", "smooth"),
            "core_lag_smooth_intraday": ("core", "lag", "smooth", "intraday"),
            "core_lag_smooth_intraday_raw": ("core", "lag", "smooth", "intraday_raw"),
            "lean_lag_smooth_intraday": ("lean", "lag", "smooth", "intraday"),
            "all_activity": ("core", "lag", "smooth", "activity"),
            "all_structure_activity": ("core", "structure", "lag", "smooth", "activity"),
        }
        if feature_set not in mapping:
            raise KeyError(f"Unknown feature set {feature_set}")
        columns: list[str] = []
        for group in mapping[feature_set]:
            columns.extend(self.groups[group])
        return columns


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0)
    return _safe_divide(series - mean, std)


def _add_adx_features(
    output: dict[str, pd.Series],
    high: pd.Series,
    low: pd.Series,
    true_range: pd.Series,
    window: int,
) -> None:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    plus_di = 100 * _safe_divide(
        plus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean(), atr
    )
    minus_di = 100 * _safe_divide(
        minus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean(), atr
    )
    dx = 100 * _safe_divide((plus_di - minus_di).abs(), plus_di + minus_di)
    output[f"adx_{window}"] = dx.ewm(
        alpha=1 / window, adjust=False, min_periods=window
    ).mean()
    output[f"dmi_balance_{window}"] = _safe_divide(plus_di - minus_di, plus_di + minus_di)


def _build_intraday_daily_features(intraday: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    source = intraday.sort_values("date").copy()
    source["day"] = pd.to_datetime(source["date"]).dt.normalize()
    rows: list[dict[str, float | pd.Timestamp]] = []
    for day, group in source.groupby("day", sort=True):
        if len(group) != 6:
            continue
        open_values = group["open"].to_numpy(dtype=float)
        high_values = group["high"].to_numpy(dtype=float)
        low_values = group["low"].to_numpy(dtype=float)
        close_values = group["close"].to_numpy(dtype=float)
        volume_values = group["volume"].to_numpy(dtype=float)
        taker_values = group["taker_buy_base_volume"].to_numpy(dtype=float)
        path = np.r_[open_values[0], close_values]
        moves = np.diff(np.log(path))
        signs = np.sign(moves)
        reversals = signs[1:] != signs[:-1]
        running_high = np.maximum.accumulate(path)
        running_low = np.minimum.accumulate(path)
        volume_total = volume_values.sum()
        volume_share = volume_values / volume_total if volume_total > 0 else np.zeros_like(volume_values)
        day_high = high_values.max()
        day_low = low_values.min()
        day_range = max(day_high - day_low, 1e-12)
        rows.append(
            {
                "date": day,
                "intra_realized_vol": float(np.sqrt(np.sum(moves**2))),
                "intra_abs_move": float(np.sum(np.abs(moves))),
                "intra_efficiency": float(abs(np.sum(moves)) / max(np.sum(np.abs(moves)), 1e-12)),
                "intra_direction_score": float(np.mean(signs)),
                "intra_up_share": float(np.mean(moves > 0)),
                "intra_reversal_rate": float(np.mean(reversals)),
                "intra_range_pct": float(day_high / day_low - 1),
                "intra_max_bar_range": float(np.max((high_values - low_values) / open_values)),
                "intra_close_location": float((close_values[-1] - day_low) / day_range),
                "intra_max_drawdown": float(np.max(1 - path / running_high)),
                "intra_max_runup": float(np.max(path / running_low - 1)),
                "intra_return_std": float(np.std(moves)),
                "intra_return_skew": float(pd.Series(moves).skew()),
                "intra_volume_hhi": float(np.sum(volume_share**2)),
                "intra_max_volume_share": float(np.max(volume_share)),
                "intra_taker_buy_ratio": float(taker_values.sum() / max(volume_total, 1e-12)),
                "intra_second_half_volume_share": float(volume_share[3:].sum()),
                "intra_first_half_return": float(moves[:3].sum()),
                "intra_second_half_return": float(moves[3:].sum()),
                "intra_half_return_spread": float(moves[3:].sum() - moves[:3].sum()),
            }
        )
    daily = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    raw_columns = [column for column in daily if column != "date"]
    feature_columns = list(raw_columns)
    rolling_sources = (
        "intra_realized_vol",
        "intra_efficiency",
        "intra_direction_score",
        "intra_reversal_rate",
        "intra_range_pct",
        "intra_volume_hhi",
    )
    for source_name in rolling_sources:
        for window in (7, 14, 30):
            name = f"{source_name}_mean_{window}"
            daily[name] = daily[source_name].rolling(window, min_periods=window).mean()
            feature_columns.append(name)
    for source_name in (
        "intra_realized_vol",
        "intra_efficiency",
        "intra_direction_score",
        "intra_range_pct",
    ):
        delta_name = f"{source_name}_delta_1"
        ewm_name = f"{source_name}_ewm_hl_7"
        daily[delta_name] = daily[source_name].diff()
        daily[ewm_name] = daily[source_name].ewm(
            halflife=7,
            adjust=False,
            min_periods=7,
        ).mean()
        feature_columns.extend([delta_name, ewm_name])
    daily[feature_columns] = daily[feature_columns].replace([np.inf, -np.inf], np.nan)
    return daily, feature_columns


def build_features(ohlcv: pd.DataFrame, intraday_ohlcv: pd.DataFrame | None = None) -> FeatureBundle:
    """Build features available at the close of each UTC daily candle.

    Every rolling window is backward-looking and includes at most the current completed candle.
    """

    data = ohlcv.sort_values("date").reset_index(drop=True).copy()
    feature_values: dict[str, pd.Series] = {}
    groups: dict[str, list[str]] = {
        "core": [],
        "lean": [],
        "long": [],
        "long_core": [],
        "structure": [],
        "lag": [],
        "smooth": [],
        "activity": [],
        "intraday": [],
        "intraday_raw": [],
    }

    open_ = data["open"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    close = data["close"].astype(float)
    volume = data["volume"].astype(float)
    quote_volume = data["quote_volume"].astype(float)
    trades = data["trades"].astype(float)
    taker_buy = data["taker_buy_base_volume"].astype(float)

    prev_close = close.shift(1)
    log_close = np.log(close)
    ret_1 = log_close.diff()
    candle_range = (high - low).replace(0.0, np.nan)
    true_range = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    core_base = {
        "ret_1": ret_1,
        "ret_abs_1": ret_1.abs(),
        "gap_pct": _safe_divide(open_, prev_close) - 1,
        "body_pct": _safe_divide(close - open_, prev_close),
        "true_range_pct": _safe_divide(true_range, prev_close),
        "upper_wick_share": _safe_divide(high - pd.concat([open_, close], axis=1).max(axis=1), candle_range),
        "lower_wick_share": _safe_divide(pd.concat([open_, close], axis=1).min(axis=1) - low, candle_range),
        "body_share": _safe_divide((close - open_).abs(), candle_range),
        "close_location": _safe_divide(close - low, candle_range),
    }
    for name, values in core_base.items():
        feature_values[name] = values
        groups["core"].append(name)

    sign = np.sign(ret_1)
    reversal = sign.ne(sign.shift(1)).astype(float)
    reversal.loc[ret_1.isna() | ret_1.shift(1).isna()] = np.nan

    for window in CORE_WINDOWS + LONG_WINDOWS:
        rolling_high = high.rolling(window, min_periods=window).max()
        rolling_low = low.rolling(window, min_periods=window).min()
        rolling_mean = close.rolling(window, min_periods=window).mean()
        rolling_std = close.rolling(window, min_periods=window).std(ddof=0)
        window_return = log_close - log_close.shift(window)
        realized_vol = ret_1.rolling(window, min_periods=window).std(ddof=0) * np.sqrt(365)
        downside_vol = ret_1.clip(upper=0).rolling(window, min_periods=window).std(ddof=0) * np.sqrt(365)
        upside_vol = ret_1.clip(lower=0).rolling(window, min_periods=window).std(ddof=0) * np.sqrt(365)
        window_features = {
            f"return_{window}": window_return,
            f"return_z_{window}": _safe_divide(window_return, realized_vol * np.sqrt(window / 365)),
            f"realized_vol_{window}": realized_vol,
            f"vol_asymmetry_{window}": _safe_divide(upside_vol - downside_vol, realized_vol),
            f"range_pct_{window}": _safe_divide(rolling_high, rolling_low) - 1,
            f"close_position_{window}": _safe_divide(close - rolling_low, rolling_high - rolling_low),
            f"drawdown_{window}": _safe_divide(close, rolling_high) - 1,
            f"rebound_{window}": _safe_divide(close, rolling_low) - 1,
            f"efficiency_ratio_{window}": _safe_divide(window_return.abs(), ret_1.abs().rolling(window, min_periods=window).sum()),
            f"direction_score_{window}": sign.rolling(window, min_periods=window).mean(),
            f"up_day_share_{window}": ret_1.gt(0).astype(float).rolling(window, min_periods=window).mean(),
            f"reversal_rate_{window}": reversal.rolling(max(window - 1, 2), min_periods=max(window - 1, 2)).mean(),
            f"ma_distance_{window}": _safe_divide(close, rolling_mean) - 1,
            f"bollinger_position_{window}": _safe_divide(close - rolling_mean, rolling_std),
            f"atr_pct_{window}": _safe_divide(true_range.rolling(window, min_periods=window).mean(), close),
        }
        for name, values in window_features.items():
            feature_values[name] = values
            groups["core" if window in CORE_WINDOWS else "long"].append(name)

    feature_values["volatility_ratio_5_30"] = _safe_divide(
        feature_values["realized_vol_5"], feature_values["realized_vol_30"]
    )
    groups["core"].append("volatility_ratio_5_30")

    for window in (7, 14, 30):
        before = set(feature_values)
        _add_adx_features(feature_values, high, low, true_range, window)
        groups["core"].extend([name for name in feature_values if name not in before])

    for window in (10, 20, 60):
        prior_high = high.shift(1).rolling(window, min_periods=window).max()
        prior_low = low.shift(1).rolling(window, min_periods=window).min()
        up_name = f"breakout_up_{window}"
        down_name = f"breakout_down_{window}"
        feature_values[up_name] = (_safe_divide(close, prior_high) - 1).clip(lower=0)
        feature_values[down_name] = (_safe_divide(prior_low, close) - 1).clip(lower=0)
        groups["core"].extend([up_name, down_name])

    # Compact, label-agnostic alternative that keeps representative horizons
    # instead of all highly correlated rolling-window variants.
    lean_windows = (5, 10, 20, 60)
    groups["lean"].extend(core_base)
    for window in lean_windows:
        groups["lean"].extend(
            [
                f"return_{window}",
                f"return_z_{window}",
                f"realized_vol_{window}",
                f"vol_asymmetry_{window}",
                f"range_pct_{window}",
                f"close_position_{window}",
                f"drawdown_{window}",
                f"rebound_{window}",
                f"efficiency_ratio_{window}",
                f"direction_score_{window}",
                f"up_day_share_{window}",
                f"reversal_rate_{window}",
                f"ma_distance_{window}",
                f"bollinger_position_{window}",
                f"atr_pct_{window}",
            ]
        )
    groups["lean"].append("volatility_ratio_5_30")
    for window in (7, 14, 30):
        groups["lean"].extend([f"adx_{window}", f"dmi_balance_{window}"])
    for window in (10, 20, 60):
        groups["lean"].extend([f"breakout_up_{window}", f"breakout_down_{window}"])

    # Same dimensionality as the original core set: replace the very short
    # 3/7-day rolling bundles with 90/120-day state descriptors.
    long_core_windows = (5, 10, 14, 20, 30, 60, 90, 120)
    groups["long_core"].extend(core_base)
    rolling_feature_prefixes = (
        "return",
        "return_z",
        "realized_vol",
        "vol_asymmetry",
        "range_pct",
        "close_position",
        "drawdown",
        "rebound",
        "efficiency_ratio",
        "direction_score",
        "up_day_share",
        "reversal_rate",
        "ma_distance",
        "bollinger_position",
        "atr_pct",
    )
    for window in long_core_windows:
        groups["long_core"].extend(f"{prefix}_{window}" for prefix in rolling_feature_prefixes)
    groups["long_core"].append("volatility_ratio_5_30")
    for window in (7, 14, 30):
        groups["long_core"].extend([f"adx_{window}", f"dmi_balance_{window}"])
    for window in (10, 20, 60):
        groups["long_core"].extend([f"breakout_up_{window}", f"breakout_down_{window}"])

    # Objective OHLC path structure. These are not handcrafted regime scores:
    # each value describes the observed path and is useful for the second-stage
    # unilateral-vs-choppy classifiers.
    upper_wick = high - pd.concat([open_, close], axis=1).max(axis=1)
    lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low
    higher_high = high.gt(high.shift(1)).astype(float)
    higher_low = low.gt(low.shift(1)).astype(float)
    for window in (10, 20, 60):
        rolling_high = high.rolling(window, min_periods=window).max()
        rolling_low = low.rolling(window, min_periods=window).min()
        tr_sum = true_range.rolling(window, min_periods=window).sum()
        choppiness = 100 * np.log10(_safe_divide(tr_sum, rolling_high - rolling_low)) / np.log10(window)
        max_drawdown = close.rolling(window, min_periods=window).apply(
            lambda values: float(np.max(1 - values / np.maximum.accumulate(values))),
            raw=True,
        )
        max_runup = close.rolling(window, min_periods=window).apply(
            lambda values: float(np.max(values / np.minimum.accumulate(values) - 1)),
            raw=True,
        )
        high_age = high.rolling(window, min_periods=window).apply(
            lambda values: float((window - 1 - np.argmax(values)) / (window - 1)),
            raw=True,
        )
        low_age = low.rolling(window, min_periods=window).apply(
            lambda values: float((window - 1 - np.argmin(values)) / (window - 1)),
            raw=True,
        )
        structure_features = {
            f"choppiness_index_{window}": choppiness,
            f"max_drawdown_path_{window}": max_drawdown,
            f"max_runup_path_{window}": max_runup,
            f"high_age_{window}": high_age,
            f"low_age_{window}": low_age,
            f"extreme_order_{window}": low_age - high_age,
            f"higher_high_share_{window}": higher_high.rolling(window, min_periods=window).mean(),
            f"higher_low_share_{window}": higher_low.rolling(window, min_periods=window).mean(),
            f"body_pressure_{window}": _safe_divide(
                (close - open_).rolling(window, min_periods=window).sum(), tr_sum
            ),
            f"wick_pressure_{window}": _safe_divide(
                (lower_wick - upper_wick).rolling(window, min_periods=window).sum(), tr_sum
            ),
        }
        for name, values in structure_features.items():
            feature_values[name] = values
            groups["structure"].append(name)

    activity_base = {
        "log_volume": np.log1p(volume),
        "log_quote_volume": np.log1p(quote_volume),
        "log_trades": np.log1p(trades),
        "taker_buy_ratio": _safe_divide(taker_buy, volume),
        "volume_change_1": np.log(volume.replace(0, np.nan)).diff(),
        "quote_volume_change_1": np.log(quote_volume.replace(0, np.nan)).diff(),
    }
    for name, values in activity_base.items():
        feature_values[name] = values
        groups["activity"].append(name)
    for window in (5, 20, 60):
        for source_name in ("log_volume", "log_quote_volume", "log_trades", "taker_buy_ratio"):
            name = f"{source_name}_z_{window}"
            feature_values[name] = _rolling_zscore(feature_values[source_name], window)
            groups["activity"].append(name)

    lag_bases = [
        "ret_1",
        "return_5",
        "realized_vol_10",
        "atr_pct_14",
        "efficiency_ratio_20",
        "reversal_rate_20",
        "close_position_20",
        "volatility_ratio_5_30",
        "dmi_balance_14",
    ]
    for base in lag_bases:
        for lag in (1, 3):
            name = f"{base}_lag_{lag}"
            feature_values[name] = feature_values[base].shift(lag)
            groups["lag"].append(name)

    for base, half_lives in {
        "ret_1": (3, 7, 14),
        "ret_abs_1": (3, 7, 14),
        "true_range_pct": (7, 14),
        "dmi_balance_14": (5,),
        "efficiency_ratio_20": (5,),
    }.items():
        for half_life in half_lives:
            name = f"{base}_ewm_hl_{half_life}"
            feature_values[name] = feature_values[base].ewm(
                halflife=half_life,
                adjust=False,
                min_periods=max(3, half_life),
            ).mean()
            groups["smooth"].append(name)

    for base, lag in (
        ("return_5", 1),
        ("realized_vol_10", 3),
        ("efficiency_ratio_20", 3),
        ("reversal_rate_20", 3),
        ("close_position_20", 3),
    ):
        name = f"{base}_delta_{lag}"
        feature_values[name] = feature_values[base] - feature_values[base].shift(lag)
        groups["smooth"].append(name)

    feature_values["ret_ewm_spread_3_14"] = (
        feature_values["ret_1_ewm_hl_3"] - feature_values["ret_1_ewm_hl_14"]
    )
    feature_values["range_ewm_ratio_7_14"] = _safe_divide(
        feature_values["true_range_pct_ewm_hl_7"],
        feature_values["true_range_pct_ewm_hl_14"],
    ) - 1
    groups["smooth"].extend(["ret_ewm_spread_3_14", "range_ewm_ratio_7_14"])

    feature_columns = (
        groups["core"]
        + groups["long"]
        + groups["structure"]
        + groups["lag"]
        + groups["smooth"]
        + groups["activity"]
    )
    output = pd.DataFrame({"date": pd.to_datetime(data["date"]), **feature_values})
    if intraday_ohlcv is not None:
        intraday_daily, intraday_columns = _build_intraday_daily_features(intraday_ohlcv)
        groups["intraday"].extend(intraday_columns)
        groups["intraday_raw"].extend(intraday_columns[:20])
        output = output.merge(intraday_daily, on="date", how="left", validate="one_to_one")
        feature_columns += groups["intraday"]
    output[feature_columns] = output[feature_columns].replace([np.inf, -np.inf], np.nan)
    if len(feature_columns) != len(set(feature_columns)):
        raise RuntimeError("Duplicate feature names generated")
    return FeatureBundle(output, groups)
