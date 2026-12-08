from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import RegimeConfig
from .models import FeatureSnapshot

EPSILON = 1e-12


def compute_feature_frame(bars: pd.DataFrame, config: RegimeConfig) -> pd.DataFrame:
    windows = config.windows
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    log_close = np.log(close)
    log_return = log_close.diff()

    output = pd.DataFrame(index=bars.index)
    output["timestamp"] = bars["timestamp"]

    horizons = {
        "10": windows.trend_fast,
        "20": windows.trend_medium,
        "30": windows.trend_slow,
        "45": windows.trend_extended,
        "60": windows.trend_context,
    }
    for label, horizon in horizons.items():
        net_return = log_close - log_close.shift(horizon - 1)
        realized = log_return.rolling(horizon - 1, min_periods=horizon - 1).std(ddof=1)
        output[f"ret_z_{label}"] = net_return / (realized * math.sqrt(horizon - 1) + EPSILON)
        output[f"net_return_{label}"] = net_return

    output["legacy_trend_score"] = 100.0 * (
        config.trend.weight_fast * np.tanh(output["ret_z_10"] / config.trend.score_scale)
        + config.trend.weight_medium * np.tanh(output["ret_z_20"] / config.trend.score_scale)
        + config.trend.weight_slow * np.tanh(output["ret_z_30"] / config.trend.score_scale)
    )

    adaptive = config.adaptive_trend
    z10 = np.tanh(output["ret_z_10"] / config.trend.score_scale)
    z20 = np.tanh(output["ret_z_20"] / config.trend.score_scale)
    z30 = np.tanh(output["ret_z_30"] / config.trend.score_scale)
    z45 = np.tanh(output["ret_z_45"] / config.trend.score_scale)
    z60 = np.tanh(output["ret_z_60"] / config.trend.score_scale)
    output["short_trend_score"] = 100.0 * (
        adaptive.short_fast_weight * z10 + adaptive.short_medium_weight * z20
    )
    output["medium_trend_score"] = 100.0 * (
        adaptive.medium_medium_weight * z20 + adaptive.medium_slow_weight * z30
    )
    output["long_trend_score"] = 100.0 * (
        adaptive.long_slow_weight * z30
        + adaptive.long_extended_weight * z45
        + adaptive.long_context_weight * z60
    )
    regular_score = (
        adaptive.score_short_weight * output["short_trend_score"]
        + adaptive.score_medium_weight * output["medium_trend_score"]
        + adaptive.score_long_weight * output["long_trend_score"]
    )
    conflict_score = (
        adaptive.conflict_short_weight * output["short_trend_score"]
        + adaptive.conflict_medium_weight * output["medium_trend_score"]
        + adaptive.conflict_long_weight * output["long_trend_score"]
    )
    short_long_conflict = (
        np.sign(output["short_trend_score"]) != np.sign(output["long_trend_score"])
    ) & (output["short_trend_score"].abs() >= adaptive.conflict_activation)
    output["adaptive_trend_score"] = regular_score.where(~short_long_conflict, conflict_score)
    output["trend_score"] = output["adaptive_trend_score"]

    output["slope_20"] = log_close.rolling(
        windows.trend_medium, min_periods=windows.trend_medium
    ).apply(_ols_slope, raw=True)
    output["slope_30"] = log_close.rolling(windows.shape, min_periods=windows.shape).apply(
        _ols_slope, raw=True
    )
    output["r2_20"] = log_close.rolling(
        windows.trend_medium, min_periods=windows.trend_medium
    ).apply(_ols_r2, raw=True)
    output["r2_30"] = log_close.rolling(windows.shape, min_periods=windows.shape).apply(
        _ols_r2, raw=True
    )
    output["slope_return_30"] = np.expm1(output["slope_30"] * (windows.shape - 1))

    for label, horizon in {
        "10": windows.trend_fast,
        "20": windows.trend_medium,
        "30": windows.trend_slow,
    }.items():
        path = close.diff().abs().rolling(horizon - 1, min_periods=horizon - 1).sum()
        displacement = (close - close.shift(horizon - 1)).abs()
        output[f"er_{label}"] = _safe_divide(displacement, path)
        output[f"displacement_{label}"] = displacement
    output["adaptive_er"] = 0.45 * output["er_10"] + 0.35 * output["er_20"] + 0.20 * output["er_30"]

    atr, plus_di, minus_di, adx = directional_movement(high, low, close, period=windows.adx)
    output["atr_14"] = atr
    output["natr_14"] = _safe_divide(atr, close)
    output["plus_di_14"] = plus_di
    output["minus_di_14"] = minus_di
    output["adx_14"] = adx
    for label in ("10", "20", "30"):
        output[f"move_atr_{label}"] = _safe_divide(output[f"displacement_{label}"], atr)
    output["effective_move_atr"] = (
        0.45 * output["move_atr_10"] + 0.35 * output["move_atr_20"] + 0.20 * output["move_atr_30"]
    )

    adaptive_vote_frame = pd.DataFrame(
        {
            "fast": np.sign(output["net_return_10"]),
            "medium": np.sign(output["net_return_20"]),
            "slow": np.sign(output["net_return_30"]),
            "extended": np.sign(output["net_return_45"]),
            "context": np.sign(output["net_return_60"]),
            "slope_medium": np.sign(output["slope_20"]),
            "slope_slow": np.sign(output["slope_30"]),
        },
        index=bars.index,
    )
    valid_votes = adaptive_vote_frame.notna().sum(axis=1)
    up_votes = adaptive_vote_frame.gt(0).sum(axis=1)
    down_votes = adaptive_vote_frame.lt(0).sum(axis=1)
    output["majority_direction"] = np.select(
        [up_votes > down_votes, down_votes > up_votes], [1, -1], default=0
    )
    output["vote_agreement"] = np.maximum(up_votes, down_votes) / valid_votes.replace(0, np.nan)

    return_sign = np.sign(log_return).replace(0.0, np.nan).ffill()
    reversal = (
        return_sign.notna() & return_sign.shift(1).notna() & return_sign.ne(return_sign.shift(1))
    ).astype(float)
    reversal_window = windows.shape - 2
    output["reversal_count_30"] = reversal.rolling(
        reversal_window, min_periods=reversal_window
    ).sum()
    output["reversal_rate_30"] = output["reversal_count_30"] / reversal_window

    rolling_high = high.rolling(windows.shape, min_periods=windows.shape).max()
    rolling_low = low.rolling(windows.shape, min_periods=windows.shape).min()
    rolling_median = close.rolling(windows.shape, min_periods=windows.shape).median()
    output["range_pct_30"] = _safe_divide(rolling_high - rolling_low, rolling_median)
    output["rv_30"] = log_return.rolling(windows.shape - 1, min_periods=windows.shape - 1).std(
        ddof=1
    ) * math.sqrt(365.0)
    output["rv_7"] = log_return.rolling(
        windows.volatility_fast - 1, min_periods=windows.volatility_fast - 1
    ).std(ddof=1) * math.sqrt(365.0)
    output["volatility_ratio"] = _safe_divide(output["rv_7"], output["rv_30"])
    output["range_rank"] = historical_percentile(
        output["range_pct_30"], windows.percentile, windows.percentile_min_history
    )
    output["rv_rank"] = historical_percentile(
        output["rv_30"], windows.percentile, windows.percentile_min_history
    )
    output["historical_width_score"] = 100.0 * (
        0.50 * output["range_rank"] + 0.50 * output["rv_rank"]
    )
    output["local_width_score"] = 100.0 * (
        (output["range_pct_30"] - config.range.local_narrow)
        / (config.range.local_wide - config.range.local_narrow)
    ).clip(0.0, 1.0)
    output["expansion_width_score"] = 100.0 * (
        (output["volatility_ratio"] - config.range.volatility_ratio_low)
        / (config.range.volatility_ratio_high - config.range.volatility_ratio_low)
    ).clip(0.0, 1.0)
    adaptive_width_score = (
        config.range.history_weight * output["historical_width_score"]
        + config.range.local_weight * output["local_width_score"]
        + config.range.expansion_weight * output["expansion_width_score"]
    )
    output["width_score"] = adaptive_width_score
    width_window = config.range.absolute_window
    output["range_mean_window"] = width_window
    output["range_window_high"] = high.rolling(width_window).max()
    output["range_window_low"] = low.rolling(width_window).min()
    output["range_mean_close"] = close.rolling(width_window).mean()
    output["range_mean_pct"] = _safe_divide(
        output["range_window_high"] - output["range_window_low"],
        output["range_mean_close"],
    )
    if config.range.absolute_enabled:
        # Map absolute width to the existing 0..100 score and hysteresis gates.
        width = output["range_mean_pct"]
        settings = config.range
        below = settings.raw_split + (width - settings.absolute_split) * (
            (settings.raw_split - settings.narrow_enter)
            / (settings.absolute_split - settings.absolute_narrow_enter)
        )
        above = settings.raw_split + (width - settings.absolute_split) * (
            (settings.wide_enter - settings.raw_split)
            / (settings.absolute_wide_enter - settings.absolute_split)
        )
        output["width_score"] = below.where(width < settings.absolute_split, above).clip(0, 100)

    swing_frame = confirmed_swing_features(
        high=high,
        low=low,
        close=close,
        atr=atr,
        window=windows.swing,
        pivot_lookback=config.swings.pivot_lookback,
        prominence_atr=config.swings.prominence_atr,
        break_buffer_atr=config.swings.break_buffer_atr,
    )
    output = output.join(swing_frame)
    pullback_frame = rolling_pullback_features(
        high=high, low=low, close=close, window=windows.shape
    )
    output = output.join(pullback_frame)

    adx_component = ((output["adx_14"] - 15.0) / 25.0).clip(0.0, 1.0)
    adaptive_er_component = ((output["adaptive_er"] - 0.15) / 0.45).clip(0.0, 1.0)
    adaptive_r2_component = ((output[["r2_20", "r2_30"]].max(axis=1) - 0.20) / 0.60).clip(0.0, 1.0)
    up_pullback_quality = (1.0 - output["up_pullback_ratio"]).clip(0.0, 1.0)
    down_rebound_quality = (1.0 - output["down_rebound_ratio"]).clip(0.0, 1.0)
    output["up_path_score"] = 100.0 * (
        config.swings.er_weight * adaptive_er_component
        + config.swings.adx_weight * adx_component
        + config.swings.r2_weight * adaptive_r2_component
        + config.swings.structure_weight * output["swing_up_score"] / 100.0
        + config.swings.pullback_weight * up_pullback_quality
    )
    output["down_path_score"] = 100.0 * (
        config.swings.er_weight * adaptive_er_component
        + config.swings.adx_weight * adx_component
        + config.swings.r2_weight * adaptive_r2_component
        + config.swings.structure_weight * output["swing_down_score"] / 100.0
        + config.swings.pullback_weight * down_rebound_quality
    )
    directional_path_score = output["up_path_score"].where(
        output["trend_score"] >= 0.0, output["down_path_score"]
    )
    output["monotonic_score"] = directional_path_score

    direction_component = ((output["trend_score"].abs() - 15.0) / 50.0).clip(0.0, 1.0)
    move_component = ((output["effective_move_atr"] - 0.80) / 3.0).clip(0.0, 1.0)
    efficiency_component = ((output["adaptive_er"] - 0.08) / 0.35).clip(0.0, 1.0)
    evidence_adx_component = ((output["adx_14"] - 12.0) / 25.0).clip(0.0, 1.0)
    vote_component = ((output["vote_agreement"] - 0.50) / 0.50).clip(0.0, 1.0)
    neutral_structure = output["swing_direction_score"].abs() < adaptive.structure_neutral_band
    matching_structure = np.sign(output["swing_direction_score"]) == np.sign(output["trend_score"])
    structure_component = pd.Series(
        np.where(neutral_structure, 0.50, np.where(matching_structure, 1.0, 0.0)),
        index=output.index,
    )
    output["trend_evidence_score"] = 100.0 * (
        0.30 * direction_component
        + 0.20 * move_component
        + 0.15 * efficiency_component
        + 0.15 * evidence_adx_component
        + 0.10 * vote_component
        + 0.10 * structure_component
    )

    output["trend_score_delta"] = output["trend_score"].diff()
    output["monotonic_score_delta"] = output["monotonic_score"].diff()
    output["width_score_delta"] = output["width_score"].diff()
    output["adx_delta"] = output["adx_14"].diff()
    return output


def confirmed_swing_features(
    *,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atr: pd.Series,
    window: int,
    pivot_lookback: int,
    prominence_atr: float,
    break_buffer_atr: float,
) -> pd.DataFrame:
    """Build causal swing features; a pivot becomes visible after right-side confirmation."""
    high_values = high.to_numpy(dtype=float)
    low_values = low.to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    atr_values = atr.to_numpy(dtype=float)
    size = len(close_values)
    direction = np.zeros(size, dtype=float)
    up_score = np.full(size, 50.0, dtype=float)
    down_score = np.full(size, 50.0, dtype=float)
    swing_count = np.zeros(size, dtype=int)
    break_below = np.zeros(size, dtype=bool)
    break_above = np.zeros(size, dtype=bool)
    events: list[tuple[int, int, str, float]] = []

    for confirmation_index in range(size):
        pivot_index = confirmation_index - pivot_lookback
        if pivot_index >= pivot_lookback and np.isfinite(atr_values[pivot_index]):
            left = slice(pivot_index - pivot_lookback, pivot_index)
            right = slice(pivot_index + 1, confirmation_index + 1)
            pivot_atr = max(atr_values[pivot_index], EPSILON)
            is_high = high_values[pivot_index] >= np.max(high_values[left]) and high_values[
                pivot_index
            ] >= np.max(high_values[right])
            high_prominence = (
                min(
                    high_values[pivot_index] - np.min(low_values[left]),
                    high_values[pivot_index] - np.min(low_values[right]),
                )
                / pivot_atr
            )
            is_low = low_values[pivot_index] <= np.min(low_values[left]) and low_values[
                pivot_index
            ] <= np.min(low_values[right])
            low_prominence = (
                min(
                    np.max(high_values[left]) - low_values[pivot_index],
                    np.max(high_values[right]) - low_values[pivot_index],
                )
                / pivot_atr
            )
            high_valid = is_high and high_prominence >= prominence_atr
            low_valid = is_low and low_prominence >= prominence_atr
            if high_valid and (not low_valid or high_prominence >= low_prominence):
                events.append((confirmation_index, pivot_index, "H", high_values[pivot_index]))
            elif low_valid:
                events.append((confirmation_index, pivot_index, "L", low_values[pivot_index]))

        active = [event for event in events if event[0] >= confirmation_index - window + 1]
        compressed = _compress_swing_events(active)
        swing_count[confirmation_index] = len(compressed)
        current_atr = max(atr_values[confirmation_index], EPSILON)
        if np.isfinite(current_atr):
            comparisons: list[float] = []
            for kind in ("H", "L"):
                prices = [event[3] for event in compressed if event[2] == kind]
                recent_prices = prices[-3:]
                for previous, current in zip(recent_prices[:-1], recent_prices[1:], strict=False):
                    comparisons.append(math.tanh((current - previous) / (0.75 * current_atr)))
            if comparisons:
                direction[confirmation_index] = 100.0 * float(np.mean(comparisons))
                up_score[confirmation_index] = 50.0 + 0.5 * direction[confirmation_index]
                down_score[confirmation_index] = 50.0 - 0.5 * direction[confirmation_index]

            last_low = next((event[3] for event in reversed(compressed) if event[2] == "L"), None)
            last_high = next((event[3] for event in reversed(compressed) if event[2] == "H"), None)
            buffer = break_buffer_atr * current_atr
            if last_low is not None:
                break_below[confirmation_index] = (
                    close_values[confirmation_index] < last_low - buffer
                )
            if last_high is not None:
                break_above[confirmation_index] = (
                    close_values[confirmation_index] > last_high + buffer
                )

    return pd.DataFrame(
        {
            "swing_direction_score": direction,
            "swing_up_score": np.clip(up_score, 0.0, 100.0),
            "swing_down_score": np.clip(down_score, 0.0, 100.0),
            "swing_count": swing_count,
            "break_below_swing_low": break_below,
            "break_above_swing_high": break_above,
        },
        index=high.index,
    )


def rolling_pullback_features(
    *, high: pd.Series, low: pd.Series, close: pd.Series, window: int
) -> pd.DataFrame:
    high_values = high.to_numpy(dtype=float)
    low_values = low.to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    up_pullback = np.full(close_values.size, np.nan, dtype=float)
    down_rebound = np.full(close_values.size, np.nan, dtype=float)
    for index in range(window - 1, close_values.size):
        start = index - window + 1
        closes = close_values[start : index + 1]
        price_span = np.max(high_values[start : index + 1]) - np.min(low_values[start : index + 1])
        if price_span <= EPSILON:
            up_pullback[index] = 0.0
            down_rebound[index] = 0.0
            continue
        drawdown = np.maximum.accumulate(closes) - closes
        rebound = closes - np.minimum.accumulate(closes)
        up_pullback[index] = float(np.clip(np.max(drawdown) / price_span, 0.0, 1.0))
        down_rebound[index] = float(np.clip(np.max(rebound) / price_span, 0.0, 1.0))
    return pd.DataFrame(
        {
            "up_pullback_ratio": up_pullback,
            "down_rebound_ratio": down_rebound,
        },
        index=high.index,
    )


def _compress_swing_events(
    events: list[tuple[int, int, str, float]],
) -> list[tuple[int, int, str, float]]:
    compressed: list[tuple[int, int, str, float]] = []
    for event in events:
        if not compressed or compressed[-1][2] != event[2]:
            compressed.append(event)
            continue
        previous = compressed[-1]
        more_extreme = event[3] > previous[3] if event[2] == "H" else event[3] < previous[3]
        if more_extreme:
            compressed[-1] = event
    return compressed


def directional_movement(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    if period < 2:
        raise ValueError("period must be >= 2")
    high_values = high.to_numpy(dtype=float)
    low_values = low.to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    size = len(close_values)

    previous_close = np.roll(close_values, 1)
    previous_close[0] = close_values[0]
    true_range = np.maximum.reduce(
        [
            high_values - low_values,
            np.abs(high_values - previous_close),
            np.abs(low_values - previous_close),
        ]
    )

    up_move = np.diff(high_values, prepend=high_values[0])
    down_move = -np.diff(low_values, prepend=low_values[0])
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    atr_values = wilder_average(true_range, period)
    plus_smoothed = wilder_average(plus_dm, period)
    minus_smoothed = wilder_average(minus_dm, period)
    plus_di_values = 100.0 * _safe_divide_array(plus_smoothed, atr_values)
    minus_di_values = 100.0 * _safe_divide_array(minus_smoothed, atr_values)
    denominator = plus_di_values + minus_di_values
    dx = 100.0 * _safe_divide_array(np.abs(plus_di_values - minus_di_values), denominator)

    adx_values = np.full(size, np.nan, dtype=float)
    first_adx = 2 * period - 2
    if size > first_adx:
        seed = dx[period - 1 : first_adx + 1]
        if np.isfinite(seed).all():
            adx_values[first_adx] = float(seed.mean())
            for index in range(first_adx + 1, size):
                if np.isfinite(dx[index]):
                    adx_values[index] = (adx_values[index - 1] * (period - 1) + dx[index]) / period

    index = high.index
    return (
        pd.Series(atr_values, index=index, name="atr"),
        pd.Series(plus_di_values, index=index, name="plus_di"),
        pd.Series(minus_di_values, index=index, name="minus_di"),
        pd.Series(adx_values, index=index, name="adx"),
    )


def wilder_average(values: np.ndarray | pd.Series, period: int) -> np.ndarray:
    source = np.asarray(values, dtype=float)
    result = np.full(source.size, np.nan, dtype=float)
    if source.size < period:
        return result
    seed = source[:period]
    if not np.isfinite(seed).all():
        return result
    result[period - 1] = float(seed.mean())
    for index in range(period, source.size):
        if np.isfinite(source[index]) and np.isfinite(result[index - 1]):
            result[index] = (result[index - 1] * (period - 1) + source[index]) / period
    return result


def historical_percentile(series: pd.Series, window: int, min_history: int) -> pd.Series:
    values = series.to_numpy(dtype=float)
    result = np.full(values.size, np.nan, dtype=float)
    for index, current in enumerate(values):
        if not np.isfinite(current):
            continue
        start = max(0, index - window)
        history = values[start:index]
        history = history[np.isfinite(history)]
        if history.size < min_history:
            continue
        less = np.count_nonzero(history < current)
        equal = np.count_nonzero(history == current)
        result[index] = (less + 0.5 * equal) / history.size
    return pd.Series(result, index=series.index)


def snapshot_from_row(row: pd.Series) -> FeatureSnapshot:
    timestamp = pd.Timestamp(row["timestamp"])
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return FeatureSnapshot(
        as_of_time=timestamp.to_pydatetime(),
        trend_score=float(row["trend_score"]),
        ret_z_10=float(row["ret_z_10"]),
        ret_z_20=float(row["ret_z_20"]),
        ret_z_30=float(row["ret_z_30"]),
        slope_30=float(row["slope_30"]),
        slope_return_30=float(row["slope_return_30"]),
        r2_30=float(row["r2_30"]),
        er_30=float(row["er_30"]),
        atr_14=float(row["atr_14"]),
        natr_14=float(row["natr_14"]),
        move_atr_30=float(row["move_atr_30"]),
        adx_14=float(row["adx_14"]),
        plus_di_14=float(row["plus_di_14"]),
        minus_di_14=float(row["minus_di_14"]),
        majority_direction=int(row["majority_direction"]),
        vote_agreement=float(row["vote_agreement"]),
        reversal_count_30=float(row["reversal_count_30"]),
        reversal_rate_30=float(row["reversal_rate_30"]),
        monotonic_score=float(row["monotonic_score"]),
        range_pct_30=float(row["range_pct_30"]),
        rv_30=float(row["rv_30"]),
        range_rank=float(row["range_rank"]),
        rv_rank=float(row["rv_rank"]),
        width_score=float(row["width_score"]),
        trend_score_delta=float(row["trend_score_delta"]),
        monotonic_score_delta=float(row["monotonic_score_delta"]),
        width_score_delta=float(row["width_score_delta"]),
        adx_delta=float(row["adx_delta"]),
        v2_ready=True,
        legacy_trend_score=float(row["legacy_trend_score"]),
        short_trend_score=float(row["short_trend_score"]),
        medium_trend_score=float(row["medium_trend_score"]),
        long_trend_score=float(row["long_trend_score"]),
        trend_evidence_score=float(row["trend_evidence_score"]),
        ret_z_45=float(row["ret_z_45"]),
        ret_z_60=float(row["ret_z_60"]),
        er_10=float(row["er_10"]),
        er_20=float(row["er_20"]),
        adaptive_er=float(row["adaptive_er"]),
        r2_20=float(row["r2_20"]),
        move_atr_10=float(row["move_atr_10"]),
        move_atr_20=float(row["move_atr_20"]),
        effective_move_atr=float(row["effective_move_atr"]),
        swing_direction_score=float(row["swing_direction_score"]),
        swing_up_score=float(row["swing_up_score"]),
        swing_down_score=float(row["swing_down_score"]),
        swing_count=int(row["swing_count"]),
        up_pullback_ratio=float(row["up_pullback_ratio"]),
        down_rebound_ratio=float(row["down_rebound_ratio"]),
        up_path_score=float(row["up_path_score"]),
        down_path_score=float(row["down_path_score"]),
        break_below_swing_low=bool(row["break_below_swing_low"]),
        break_above_swing_high=bool(row["break_above_swing_high"]),
        rv_7=float(row["rv_7"]),
        volatility_ratio=float(row["volatility_ratio"]),
        historical_width_score=float(row["historical_width_score"]),
        local_width_score=float(row["local_width_score"]),
        expansion_width_score=float(row["expansion_width_score"]),
        range_mean_window=int(row["range_mean_window"]),
        range_window_high=float(row["range_window_high"]),
        range_window_low=float(row["range_window_low"]),
        range_mean_close=float(row["range_mean_close"]),
        range_mean_pct=float(row["range_mean_pct"]),
    )


def _ols_slope(values: np.ndarray) -> float:
    x_values = np.arange(values.size, dtype=float)
    centered_x = x_values - x_values.mean()
    denominator = float(np.dot(centered_x, centered_x))
    if denominator <= EPSILON:
        return np.nan
    centered_y = values - values.mean()
    return float(np.dot(centered_x, centered_y) / denominator)


def _ols_r2(values: np.ndarray) -> float:
    x_values = np.arange(values.size, dtype=float)
    if np.std(values) <= EPSILON:
        return 0.0
    correlation = np.corrcoef(x_values, values)[0, 1]
    return float(correlation * correlation) if np.isfinite(correlation) else 0.0


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator.astype(float) / denominator.astype(float).replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _safe_divide_array(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(np.broadcast(numerator, denominator).shape, np.nan, dtype=float)
    np.divide(numerator, denominator, out=result, where=np.abs(denominator) > EPSILON)
    return result
