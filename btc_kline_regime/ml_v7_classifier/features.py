from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DAY_SECONDS = 86_400
EPSILON = 1e-12
REQUIRED_COLUMNS = {
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trade_count",
}
WINDOWS = (3, 5, 7, 10, 14, 20, 30, 45, 60, 90, 120)
SLOPE_WINDOWS = (5, 10, 20, 30, 45, 60, 90, 120)
VISUAL_WINDOWS = (5, 10, 20, 30, 60)
DMI_WINDOWS = (7, 14, 30)


@dataclass(frozen=True)
class FeatureBundle:
    frame: pd.DataFrame
    feature_sets: dict[str, list[str]]
    feature_metadata: dict[str, dict[str, Any]]


def build_features(bars: pd.DataFrame) -> FeatureBundle:
    """Build strictly trailing, scale-invariant OHLCV features for each daily close."""
    missing = REQUIRED_COLUMNS - set(bars.columns)
    if missing:
        raise ValueError(f"K-line input is missing columns: {sorted(missing)}")
    frame = bars.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame = frame.sort_values("timestamp", kind="stable").drop_duplicates("timestamp")
    if frame.empty:
        raise ValueError("K-line input is empty")
    intervals = frame["timestamp"].diff().dropna().dt.total_seconds()
    if not intervals.eq(DAY_SECONDS).all():
        raise ValueError("K-line timestamps must be continuous UTC daily bars")
    if "is_closed" in frame and not frame["is_closed"].astype(bool).all():
        raise ValueError("feature input contains an unclosed K-line")
    for column in REQUIRED_COLUMNS - {"timestamp"}:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")

    feature_values: dict[str, pd.Series] = {}
    metadata: dict[str, dict[str, Any]] = {}

    def add(name: str, values: pd.Series | np.ndarray, *, family: str, window: int = 1) -> None:
        feature_values[name] = pd.Series(values, index=frame.index, dtype=float)
        metadata[name] = {"family": family, "window": int(window)}

    open_price = frame["open"]
    high = frame["high"]
    low = frame["low"]
    close = frame["close"]
    volume = frame["volume"].clip(lower=EPSILON)
    quote_volume = frame["quote_volume"].clip(lower=EPSILON)
    trades = frame["trade_count"].clip(lower=1.0)
    previous_close = close.shift(1)
    log_close = np.log(close)
    log_return = log_close.diff()
    simple_return = close.pct_change()
    true_range = pd.concat(
        [(high - low), (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    candle_range = (high - low).clip(lower=EPSILON)
    body_high = pd.concat([open_price, close], axis=1).max(axis=1)
    body_low = pd.concat([open_price, close], axis=1).min(axis=1)
    upper_wick = high.sub(body_high).clip(lower=0.0)
    lower_wick = body_low.sub(low).clip(lower=0.0)
    signed_direction = np.sign(log_return).replace(0.0, np.nan).ffill().fillna(0.0)
    reversal = signed_direction.ne(signed_direction.shift(1)).astype(float)

    add("ret_1", log_return, family="price_core")
    add("ret_abs_1", log_return.abs(), family="price_core")
    add("gap_pct", open_price.div(previous_close).sub(1.0), family="candle")
    add("body_pct", close.sub(open_price).div(previous_close), family="candle")
    add("true_range_pct", true_range.div(previous_close), family="candle")
    add("upper_wick_share", high.sub(body_high).div(candle_range), family="candle")
    add("lower_wick_share", body_low.sub(low).div(candle_range), family="candle")
    add("body_share", close.sub(open_price).abs().div(candle_range), family="candle")
    add("close_location", close.sub(low).div(candle_range), family="candle")

    for window in WINDOWS:
        rolling_return = log_return.rolling(window, min_periods=window)
        rolling_close = close.rolling(window, min_periods=window)
        rolling_high = high.rolling(window, min_periods=window)
        rolling_low = low.rolling(window, min_periods=window)
        total_path = log_return.abs().rolling(window, min_periods=window).sum()
        net_move = log_close.diff(window)
        realized_volatility = rolling_return.std(ddof=0) * np.sqrt(365.0)
        downside_volatility = log_return.clip(upper=0.0).rolling(window).std(ddof=0) * np.sqrt(
            365.0
        )
        upside_volatility = log_return.clip(lower=0.0).rolling(window).std(ddof=0) * np.sqrt(365.0)
        range_high = rolling_high.max()
        range_low = rolling_low.min()
        family = "price_core" if window <= 30 else "price_long"

        add(f"return_{window}", net_move, family=family, window=window)
        add(
            f"return_z_{window}",
            net_move.div(rolling_return.std(ddof=0).mul(np.sqrt(window)).replace(0.0, np.nan)),
            family=family,
            window=window,
        )
        add(f"realized_vol_{window}", realized_volatility, family="volatility", window=window)
        add(f"downside_vol_{window}", downside_volatility, family="volatility", window=window)
        add(f"upside_vol_{window}", upside_volatility, family="volatility", window=window)
        add(
            f"vol_asymmetry_{window}",
            upside_volatility.sub(downside_volatility).div(realized_volatility),
            family="volatility",
            window=window,
        )
        add(f"range_pct_{window}", range_high.div(range_low).sub(1.0), family="path", window=window)
        add(
            f"close_position_{window}",
            close.sub(range_low).div(range_high.sub(range_low)),
            family="path",
            window=window,
        )
        add(f"drawdown_{window}", close.div(range_high).sub(1.0), family="path", window=window)
        add(f"rebound_{window}", close.div(range_low).sub(1.0), family="path", window=window)
        add(
            f"efficiency_ratio_{window}",
            net_move.abs().div(total_path.replace(0.0, np.nan)),
            family=family,
            window=window,
        )
        add(
            f"direction_score_{window}",
            signed_direction.rolling(window, min_periods=window).mean(),
            family=family,
            window=window,
        )
        add(
            f"up_day_share_{window}",
            simple_return.gt(0.0).astype(float).rolling(window, min_periods=window).mean(),
            family=family,
            window=window,
        )
        add(
            f"reversal_rate_{window}",
            reversal.rolling(window, min_periods=window).mean(),
            family="path",
            window=window,
        )
        moving_average = rolling_close.mean()
        moving_std = rolling_close.std(ddof=0)
        add(
            f"ma_distance_{window}",
            close.div(moving_average).sub(1.0),
            family=family,
            window=window,
        )
        add(
            f"bollinger_position_{window}",
            close.sub(moving_average).div(moving_std.replace(0.0, np.nan)),
            family=family,
            window=window,
        )
        add(
            f"atr_pct_{window}",
            true_range.rolling(window, min_periods=window).mean().div(close),
            family="volatility",
            window=window,
        )
        add(
            f"momentum_vol_{window}",
            net_move.div(realized_volatility.mul(np.sqrt(window / 365.0)).replace(0.0, np.nan)),
            family="interaction",
            window=window,
        )

    for window in SLOPE_WINDOWS:
        slope, r_squared, slope_t = _rolling_regression(log_close, window)
        family = "price_core" if window <= 30 else "price_long"
        add(f"slope_return_{window}", slope * window, family=family, window=window)
        add(f"trend_r2_{window}", r_squared, family=family, window=window)
        add(f"slope_t_{window}", slope_t, family=family, window=window)
        add(
            f"trend_quality_{window}",
            np.sign(slope) * r_squared * np.sqrt(window),
            family="interaction",
            window=window,
        )

    parkinson_variance = np.log(high.div(low)).pow(2).div(4.0 * np.log(2.0))
    log_open_close = np.log(close.div(open_price))
    garman_klass_variance = (
        0.5 * np.log(high.div(low)).pow(2) - (2.0 * np.log(2.0) - 1.0) * log_open_close.pow(2)
    ).clip(lower=0.0)
    for window in (5, 10, 20, 30, 60, 90):
        add(
            f"parkinson_vol_{window}",
            np.sqrt(parkinson_variance.rolling(window).mean() * 365.0),
            family="volatility",
            window=window,
        )
        add(
            f"garman_klass_vol_{window}",
            np.sqrt(garman_klass_variance.rolling(window).mean() * 365.0),
            family="volatility",
            window=window,
        )

    log_volume = np.log(volume)
    log_quote_volume = np.log(quote_volume)
    log_trades = np.log(trades)
    add("log_volume_change_1", log_volume.diff(), family="activity")
    add("log_quote_volume_change_1", log_quote_volume.diff(), family="activity")
    add("log_trade_count_change_1", log_trades.diff(), family="activity")
    add("quote_per_trade_log", np.log(quote_volume.div(trades)), family="activity")
    add("base_per_trade_log", np.log(volume.div(trades)), family="activity")
    signed_volume = volume * np.sign(simple_return).fillna(0.0)
    for window in (5, 10, 20, 30, 60, 90):
        for name, series in (
            ("volume", log_volume),
            ("quote_volume", log_quote_volume),
            ("trade_count", log_trades),
        ):
            mean = series.rolling(window).mean()
            std = series.rolling(window).std(ddof=0).replace(0.0, np.nan)
            add(f"{name}_z_{window}", series.sub(mean).div(std), family="activity", window=window)
        add(
            f"return_volume_corr_{window}",
            log_return.rolling(window).corr(log_volume.diff()),
            family="activity",
            window=window,
        )
        add(
            f"signed_volume_pressure_{window}",
            signed_volume.rolling(window).sum().div(volume.rolling(window).sum()),
            family="activity",
            window=window,
        )
        add(
            f"amihud_proxy_{window}",
            log_return.abs().div(quote_volume).rolling(window).mean().mul(1e10),
            family="activity",
            window=window,
        )

    add(
        "volatility_ratio_5_30",
        feature_values["realized_vol_5"].div(feature_values["realized_vol_30"]),
        family="interaction",
        window=30,
    )
    add(
        "volatility_ratio_10_60",
        feature_values["realized_vol_10"].div(feature_values["realized_vol_60"]),
        family="interaction",
        window=60,
    )
    add(
        "trend_spread_10_60",
        feature_values["return_10"].sub(feature_values["return_60"]),
        family="interaction",
        window=60,
    )
    add(
        "trend_spread_30_120",
        feature_values["return_30"].sub(feature_values["return_120"]),
        family="interaction",
        window=120,
    )
    add(
        "range_ratio_10_60",
        feature_values["range_pct_10"].div(feature_values["range_pct_60"]),
        family="interaction",
        window=60,
    )
    add(
        "efficiency_spread_10_60",
        feature_values["efficiency_ratio_10"].sub(feature_values["efficiency_ratio_60"]),
        family="interaction",
        window=60,
    )

    higher_high = high.gt(high.shift(1)).astype(float)
    higher_low = low.gt(low.shift(1)).astype(float)
    for window in VISUAL_WINDOWS:
        path_statistics = _rolling_visual_path_statistics(
            high=high,
            low=low,
            close=close,
            true_range=true_range,
            window=window,
        )
        for name, values in path_statistics.items():
            add(
                f"visual_{name}_{window}",
                values,
                family="visual_path",
                window=window,
            )
        rolling_true_range = true_range.rolling(window, min_periods=window).sum()
        add(
            f"visual_body_pressure_{window}",
            close.sub(open_price)
            .rolling(window, min_periods=window)
            .sum()
            .div(rolling_true_range.replace(0.0, np.nan)),
            family="visual_candle",
            window=window,
        )
        add(
            f"visual_wick_pressure_{window}",
            lower_wick.sub(upper_wick)
            .rolling(window, min_periods=window)
            .sum()
            .div(rolling_true_range.replace(0.0, np.nan)),
            family="visual_candle",
            window=window,
        )
        add(
            f"visual_higher_high_share_{window}",
            higher_high.rolling(window, min_periods=window).mean(),
            family="visual_path",
            window=window,
        )
        add(
            f"visual_higher_low_share_{window}",
            higher_low.rolling(window, min_periods=window).mean(),
            family="visual_path",
            window=window,
        )
        add(
            f"visual_return_skew_{window}",
            log_return.rolling(window, min_periods=window).skew(),
            family="visual_volatility",
            window=window,
        )
        prior_high = high.shift(1).rolling(window, min_periods=window).max()
        prior_low = low.shift(1).rolling(window, min_periods=window).min()
        add(
            f"visual_breakout_up_{window}",
            close.div(prior_high).sub(1.0).clip(lower=0.0),
            family="visual_trend",
            window=window,
        )
        add(
            f"visual_breakout_down_{window}",
            prior_low.div(close).sub(1.0).clip(lower=0.0),
            family="visual_trend",
            window=window,
        )

    up_move = high.diff()
    down_move = low.shift(1).sub(low)
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
    for window in DMI_WINDOWS:
        tr_sum = true_range.rolling(window, min_periods=window).sum().replace(0.0, np.nan)
        plus_di = plus_dm.rolling(window, min_periods=window).sum().div(tr_sum).mul(100.0)
        minus_di = minus_dm.rolling(window, min_periods=window).sum().div(tr_sum).mul(100.0)
        dmi_total = plus_di.add(minus_di).replace(0.0, np.nan)
        dx = plus_di.sub(minus_di).abs().div(dmi_total).mul(100.0)
        add(
            f"visual_adx_{window}",
            dx.rolling(window, min_periods=window).mean(),
            family="visual_trend",
            window=window,
        )
        add(
            f"visual_dmi_balance_{window}",
            plus_di.sub(minus_di).div(dmi_total),
            family="visual_trend",
            window=window,
        )

    visual_interactions = {
        "visual_trend_acceleration_5_20": feature_values["return_5"]
        .div(5.0)
        .sub(feature_values["return_20"].div(20.0)),
        "visual_trend_acceleration_10_30": feature_values["return_10"]
        .div(10.0)
        .sub(feature_values["return_30"].div(30.0)),
        "visual_trend_acceleration_20_60": feature_values["return_20"]
        .div(20.0)
        .sub(feature_values["return_60"].div(60.0)),
        "visual_choppiness_spread_10_30": feature_values["visual_choppiness_10"].sub(
            feature_values["visual_choppiness_30"]
        ),
        "visual_signed_efficiency_spread_10_30": feature_values["visual_signed_efficiency_10"].sub(
            feature_values["visual_signed_efficiency_30"]
        ),
        "visual_adx_spread_7_30": feature_values["visual_adx_7"].sub(
            feature_values["visual_adx_30"]
        ),
    }
    for name, values in visual_interactions.items():
        add(name, values, family="visual_interaction", window=60)

    prototype_scores: dict[str, list[pd.Series]] = {
        "unilateral_up": [],
        "choppy_up": [],
        "narrow_range": [],
        "wide_range": [],
        "choppy_down": [],
        "unilateral_down": [],
    }
    for window in VISUAL_WINDOWS:
        range_rank = _rolling_percentile_rank(feature_values[f"range_pct_{window}"], 252)
        volatility_rank = _rolling_percentile_rank(feature_values[f"realized_vol_{window}"], 252)
        atr_rank = _rolling_percentile_rank(feature_values[f"atr_pct_{window}"], 252)
        width_rank = pd.concat([range_rank, volatility_rank, atr_rank], axis=1).mean(axis=1)
        add(
            f"visual_range_rank_{window}_252",
            range_rank,
            family="visual_context",
            window=252,
        )
        add(
            f"visual_volatility_rank_{window}_252",
            volatility_rank,
            family="visual_context",
            window=252,
        )
        add(
            f"visual_atr_rank_{window}_252",
            atr_rank,
            family="visual_context",
            window=252,
        )
        add(
            f"visual_width_rank_{window}_252",
            width_rank,
            family="visual_context",
            window=252,
        )

        signed_efficiency = feature_values[f"visual_signed_efficiency_{window}"].clip(-1.0, 1.0)
        net_range_ratio = feature_values[f"visual_net_range_ratio_{window}"].clip(-1.0, 1.0)
        choppiness = feature_values[f"visual_choppiness_{window}"].div(100.0).clip(0.0, 1.0)
        return_strength = feature_values[f"return_z_{window}"].abs().div(4.0).clip(0.0, 1.0)
        directional_strength = return_strength.mul(0.35 + 0.65 * signed_efficiency.abs()).mul(
            0.35 + 0.65 * (1.0 - choppiness)
        )
        max_drawdown = feature_values[f"visual_max_drawdown_{window}"]
        max_runup = feature_values[f"visual_max_runup_{window}"]
        excursion_total = max_drawdown.add(max_runup).replace(0.0, np.nan)
        up_cleanliness = max_runup.sub(max_drawdown).div(excursion_total).clip(0.0, 1.0)
        down_cleanliness = max_drawdown.sub(max_runup).div(excursion_total).clip(0.0, 1.0)
        range_strength = net_range_ratio.abs().rsub(1.0).clip(0.0, 1.0).mul(choppiness)

        scores = {
            "unilateral_up": directional_strength.mul(net_range_ratio.clip(lower=0.0)).mul(
                0.40 + 0.60 * up_cleanliness.fillna(0.0)
            ),
            "choppy_up": return_strength.mul(net_range_ratio.clip(lower=0.0)).mul(
                0.35 + 0.65 * choppiness
            ),
            "narrow_range": range_strength.mul(width_rank.rsub(1.0).clip(0.0, 1.0)),
            "wide_range": range_strength.mul(width_rank.clip(0.0, 1.0)),
            "choppy_down": return_strength.mul(net_range_ratio.mul(-1.0).clip(lower=0.0)).mul(
                0.35 + 0.65 * choppiness
            ),
            "unilateral_down": directional_strength.mul(
                net_range_ratio.mul(-1.0).clip(lower=0.0)
            ).mul(0.40 + 0.60 * down_cleanliness.fillna(0.0)),
        }
        for state, values in scores.items():
            add(
                f"visual_{state}_score_{window}",
                values,
                family="visual_prototype",
                window=window,
            )
            prototype_scores[state].append(values)

    for state, candidates in prototype_scores.items():
        score_frame = pd.concat(candidates, axis=1)
        add(
            f"visual_{state}_score_max",
            score_frame.max(axis=1),
            family="visual_prototype",
            window=max(VISUAL_WINDOWS),
        )
        add(
            f"visual_{state}_score_mean",
            score_frame.mean(axis=1),
            family="visual_prototype",
            window=max(VISUAL_WINDOWS),
        )

    output = pd.DataFrame({"timestamp": frame["timestamp"], **feature_values}, index=frame.index)
    feature_columns = list(feature_values)
    output[feature_columns] = output[feature_columns].replace([np.inf, -np.inf], np.nan)
    price_families = {"price_core", "price_long", "candle", "volatility", "path", "interaction"}
    core_families = {"price_core", "candle", "volatility", "path", "interaction"}
    price_core = [
        column
        for column in feature_columns
        if metadata[column]["family"] in core_families and metadata[column]["window"] <= 30
    ]
    price_multiscale = [
        column for column in feature_columns if metadata[column]["family"] in price_families
    ]
    activity_features = [
        column for column in feature_columns if metadata[column]["family"] == "activity"
    ]
    visual_features = [
        column for column in feature_columns if metadata[column]["family"].startswith("visual_")
    ]
    visual_summary_families = {
        "candle",
        "visual_context",
        "visual_interaction",
        "visual_prototype",
        "visual_trend",
    }
    v7_visual_summary = [
        column
        for column in feature_columns
        if metadata[column]["family"] in visual_summary_families
    ]
    all_multiscale = price_multiscale + activity_features
    v7_visual_core = price_core + visual_features
    v7_visual_multiscale = price_multiscale + visual_features
    v7_visual_activity = all_multiscale + visual_features
    return FeatureBundle(
        frame=output.reset_index(drop=True),
        feature_sets={
            "price_core": price_core,
            "price_multiscale": price_multiscale,
            "all_multiscale": all_multiscale,
            "v7_visual_summary": v7_visual_summary,
            "v7_visual_core": v7_visual_core,
            "v7_visual_multiscale": v7_visual_multiscale,
            "v7_visual_activity": v7_visual_activity,
        },
        feature_metadata=metadata,
    )


def _rolling_visual_path_statistics(
    *,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    true_range: pd.Series,
    window: int,
) -> dict[str, pd.Series]:
    """Describe the trailing price path in the same terms used during visual review."""
    names = (
        "signed_efficiency",
        "net_range_ratio",
        "max_drawdown",
        "max_runup",
        "excursion_balance",
        "high_age",
        "low_age",
        "extreme_order",
        "impulse_share",
        "choppiness",
    )
    output = {name: np.full(len(close), np.nan) for name in names}
    high_values = high.to_numpy(dtype=float)
    low_values = low.to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    true_range_values = true_range.to_numpy(dtype=float)
    denominator = max(window - 1, 1)
    for end in range(window - 1, len(close_values)):
        start = end - window + 1
        close_path = close_values[start : end + 1]
        high_path = high_values[start : end + 1]
        low_path = low_values[start : end + 1]
        range_path = true_range_values[start : end + 1]
        if not (
            np.isfinite(close_path).all()
            and np.isfinite(high_path).all()
            and np.isfinite(low_path).all()
            and np.isfinite(range_path).all()
        ):
            continue
        log_path = np.log(close_path)
        changes = np.diff(log_path)
        total_path = float(np.abs(changes).sum())
        net_move = float(log_path[-1] - log_path[0])
        price_range = float(np.log(high_path.max() / low_path.min()))
        running_peak = np.maximum.accumulate(close_path)
        running_trough = np.minimum.accumulate(close_path)
        max_drawdown = float(np.max(1.0 - close_path / running_peak))
        max_runup = float(np.max(close_path / running_trough - 1.0))
        excursion_total = max_drawdown + max_runup
        high_index = int(np.argmax(high_path))
        low_index = int(np.argmin(low_path))
        high_low_range = float(high_path.max() - low_path.min())
        tr_total = float(range_path.sum())

        output["signed_efficiency"][end] = net_move / max(total_path, EPSILON)
        output["net_range_ratio"][end] = net_move / max(price_range, EPSILON)
        output["max_drawdown"][end] = max_drawdown
        output["max_runup"][end] = max_runup
        output["excursion_balance"][end] = (max_runup - max_drawdown) / max(
            excursion_total, EPSILON
        )
        output["high_age"][end] = (window - 1 - high_index) / denominator
        output["low_age"][end] = (window - 1 - low_index) / denominator
        output["extreme_order"][end] = (high_index - low_index) / denominator
        output["impulse_share"][end] = (
            float(np.abs(changes).max()) / max(total_path, EPSILON) if len(changes) else 0.0
        )
        output["choppiness"][end] = np.clip(
            100.0 * np.log10(max(tr_total / max(high_low_range, EPSILON), 1.0)) / np.log10(window),
            0.0,
            100.0,
        )
    return {name: pd.Series(values, index=close.index) for name, values in output.items()}


def _rolling_percentile_rank(
    series: pd.Series,
    lookback: int,
    *,
    minimum_observations: int = 126,
) -> pd.Series:
    """Rank the current value against its trailing history without looking ahead."""

    def current_rank(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        if len(finite) < minimum_observations or not np.isfinite(values[-1]):
            return np.nan
        return float(np.mean(finite <= values[-1]))

    return series.rolling(lookback, min_periods=minimum_observations).apply(current_rank, raw=True)


def _rolling_regression(series: pd.Series, window: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    x = np.arange(window, dtype=float)
    x_centered = x - x.mean()
    denominator = float(np.dot(x_centered, x_centered))

    def statistics(values: np.ndarray) -> tuple[float, float, float]:
        y = np.asarray(values, dtype=float)
        y_centered = y - y.mean()
        slope = float(np.dot(x_centered, y_centered) / denominator)
        fitted = slope * x_centered
        total = float(np.dot(y_centered, y_centered))
        residual = float(np.dot(y_centered - fitted, y_centered - fitted))
        r_squared = 0.0 if total <= EPSILON else max(0.0, min(1.0, 1.0 - residual / total))
        if window <= 2 or residual <= EPSILON:
            slope_t = np.sign(slope) * 20.0 if abs(slope) > EPSILON else 0.0
        else:
            standard_error = np.sqrt((residual / (window - 2)) / denominator)
            slope_t = float(slope / max(standard_error, EPSILON))
        return slope, r_squared, float(np.clip(slope_t, -20.0, 20.0))

    values = series.to_numpy(dtype=float)
    slopes = np.full(len(series), np.nan)
    r_squared = np.full(len(series), np.nan)
    slope_t = np.full(len(series), np.nan)
    for end in range(window - 1, len(series)):
        sample = values[end - window + 1 : end + 1]
        if np.isfinite(sample).all():
            slopes[end], r_squared[end], slope_t[end] = statistics(sample)
    return (
        pd.Series(slopes, index=series.index),
        pd.Series(r_squared, index=series.index),
        pd.Series(slope_t, index=series.index),
    )
