from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_HORIZONS = (3, 5, 10, 20, 30, 60, 120, 240)


def build_causal_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build compact price-path features using only each row and its history."""
    out = pd.DataFrame(index=frame.index)
    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    open_ = frame["open"].astype(float)
    volume = frame["volume"].astype(float)
    log_close = np.log(close.clip(lower=1e-12))
    log_return = log_close.diff()
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    candle_range = (high - low).replace(0, np.nan)

    out["return_1d"] = close.pct_change()
    out["gap_1d"] = open_ / previous_close - 1.0
    out["body_pct"] = (close - open_) / open_.replace(0, np.nan)
    out["range_pct"] = candle_range / close
    out["upper_wick_share"] = (high - pd.concat([open_, close], axis=1).max(axis=1)) / candle_range
    out["lower_wick_share"] = (pd.concat([open_, close], axis=1).min(axis=1) - low) / candle_range
    out["close_location"] = (close - low) / candle_range

    for horizon in FEATURE_HORIZONS:
        rolling_high = high.rolling(horizon, min_periods=horizon).max()
        rolling_low = low.rolling(horizon, min_periods=horizon).min()
        rolling_path = log_return.abs().rolling(horizon, min_periods=horizon).sum()
        signed_move = log_close - log_close.shift(horizon - 1)
        mean_volume = volume.rolling(horizon, min_periods=horizon).mean()
        std_volume = volume.rolling(horizon, min_periods=horizon).std(ddof=0)
        out[f"return_{horizon}d"] = close / close.shift(horizon - 1) - 1.0
        out[f"volatility_{horizon}d"] = log_return.rolling(horizon, min_periods=horizon).std(ddof=0)
        out[f"atr_{horizon}d"] = true_range.rolling(horizon, min_periods=horizon).mean() / close
        out[f"range_width_{horizon}d"] = (rolling_high - rolling_low) / close
        out[f"range_location_{horizon}d"] = (close - rolling_low) / (rolling_high - rolling_low)
        out[f"efficiency_{horizon}d"] = signed_move.abs() / rolling_path.replace(0, np.nan)
        out[f"volume_z_{horizon}d"] = (volume - mean_volume) / std_volume.replace(0, np.nan)
        out[f"drawdown_{horizon}d"] = close / rolling_high - 1.0

    for span in (10, 20, 60, 120):
        ema = close.ewm(span=span, adjust=False, min_periods=span).mean()
        out[f"ema_gap_{span}d"] = close / ema - 1.0

    gains = log_return.clip(lower=0).rolling(14, min_periods=14).mean()
    losses = (-log_return.clip(upper=0)).rolling(14, min_periods=14).mean()
    relative_strength = gains / losses.replace(0, np.nan)
    out["rsi_14"] = 100.0 - 100.0 / (1.0 + relative_strength)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.astype(np.float32)


def feature_snapshot_is_causal(frame: pd.DataFrame, cut_index: int) -> bool:
    """Test helper: later rows must not alter historical feature values."""
    full = build_causal_features(frame).iloc[: cut_index + 1]
    truncated = build_causal_features(frame.iloc[: cut_index + 1])
    return np.allclose(full.to_numpy(), truncated.to_numpy(), equal_nan=True)
