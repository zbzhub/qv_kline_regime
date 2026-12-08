from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd


def difference(series: pd.Series, periods: int = 1) -> float | None:
    values = _clean_series(series)
    if len(values) <= periods:
        return None
    return _finite_or_none(values.iloc[-1] - values.iloc[-periods - 1])


def pct_change(series: pd.Series, periods: int = 1) -> float | None:
    values = _clean_series(series)
    if len(values) <= periods:
        return None
    previous = values.iloc[-periods - 1]
    if previous == 0:
        return None
    return _finite_or_none(values.iloc[-1] / previous - 1.0)


def log_change(series: pd.Series, periods: int = 1) -> float | None:
    values = _clean_series(series)
    if len(values) <= periods:
        return None
    current = values.iloc[-1]
    previous = values.iloc[-periods - 1]
    if current <= 0 or previous <= 0:
        return None
    return _finite_or_none(math.log(current / previous))


def moving_mean(series: pd.Series, window: int) -> float | None:
    values = _clean_series(series).tail(window)
    return _finite_or_none(values.mean()) if len(values) else None


def rolling_std(series: pd.Series, window: int, min_periods: int = 2) -> float | None:
    values = _clean_series(series).tail(window)
    if len(values) < min_periods:
        return None
    return _finite_or_none(values.std(ddof=1))


def robust_z(
    series: pd.Series,
    window: int = 365,
    min_history: int = 90,
    *,
    exclude_current: bool = True,
) -> float | None:
    values = _clean_series(series)
    if len(values) < min_history + int(exclude_current):
        return None
    current = float(values.iloc[-1])
    baseline = values.iloc[:-1] if exclude_current else values
    baseline = baseline.tail(window)
    if len(baseline) < min_history:
        return None
    median = float(baseline.median())
    mad = float((baseline - median).abs().median())
    if mad <= 1e-12:
        std = float(baseline.std(ddof=1))
        if not math.isfinite(std) or std <= 1e-12:
            return 0.0 if math.isclose(current, median) else None
        return _finite_or_none((current - median) / std)
    return _finite_or_none(0.6745 * (current - median) / mad)


def historical_percentile(
    series: pd.Series,
    window: int = 365,
    min_history: int = 90,
    *,
    exclude_current: bool = True,
) -> float | None:
    values = _clean_series(series)
    if len(values) < min_history + int(exclude_current):
        return None
    current = float(values.iloc[-1])
    baseline = values.iloc[:-1] if exclude_current else values
    baseline = baseline.tail(window)
    if len(baseline) < min_history:
        return None
    less = float((baseline < current).sum())
    equal = float((baseline == current).sum())
    return (less + 0.5 * equal) / len(baseline)


def winsorize_point(
    series: pd.Series,
    lower: float = 0.01,
    upper: float = 0.99,
    window: int = 365,
) -> float | None:
    values = _clean_series(series)
    if values.empty:
        return None
    baseline = values.tail(window)
    low, high = baseline.quantile([lower, upper])
    return float(np.clip(values.iloc[-1], low, high))


def safe_divide(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return _finite_or_none(numerator / denominator)


def hhi(values: pd.Series | list[float]) -> float | None:
    series = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    series = series.loc[series >= 0]
    total = float(series.sum())
    if series.empty or total <= 0:
        return None
    shares = series / total
    return float((shares**2).sum())


def top_n_share(values: pd.Series | list[float], n: int) -> float | None:
    series = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    series = series.loc[series >= 0]
    total = float(series.sum())
    if series.empty or total <= 0:
        return None
    return float(series.nlargest(n).sum() / total)


def positive_breadth(values: pd.Series | list[float]) -> float | None:
    series = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        return None
    return float((series > 0).mean())


def direction_agreement(values: pd.Series | list[float]) -> float | None:
    series = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    series = series.loc[series != 0]
    if series.empty:
        return None
    positive = int((series > 0).sum())
    negative = int((series < 0).sum())
    return abs(positive - negative) / len(series)


def normalized_entropy(probabilities: pd.Series | list[float]) -> float | None:
    values = pd.Series(probabilities, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    values = values.loc[values > 0]
    if len(values) < 2:
        return None
    probabilities = values / values.sum()
    entropy = -float((probabilities * np.log(probabilities)).sum())
    return 100.0 * entropy / math.log(len(probabilities))


def signed_streak(series: pd.Series) -> tuple[int, float]:
    values = _clean_series(series)
    if values.empty or values.iloc[-1] == 0:
        return 0, 0.0
    sign = 1 if values.iloc[-1] > 0 else -1
    count = 0
    cumulative = 0.0
    for value in reversed(values.tolist()):
        if value == 0 or (1 if value > 0 else -1) != sign:
            break
        count += 1
        cumulative += float(value)
    return sign * count, cumulative


def directional_score(z_score: float | None, *, direction: float = 1.0, scale: float = 2.0):
    if z_score is None or not math.isfinite(z_score):
        return None
    return float(100.0 * math.tanh(direction * z_score / scale))


def risk_score(z_score: float | None, *, z_cap: float = 3.0) -> float | None:
    if z_score is None or not math.isfinite(z_score):
        return None
    return float(100.0 * min(1.0, abs(z_score) / z_cap))


def weighted_score(
    components: Mapping[str, float | None],
    weights: Mapping[str, float],
    *,
    lower: float = -100.0,
    upper: float = 100.0,
) -> tuple[float | None, float]:
    numerator = 0.0
    denominator = 0.0
    configured = sum(abs(value) for value in weights.values())
    for name, weight in weights.items():
        value = components.get(name)
        if value is None or not math.isfinite(float(value)):
            continue
        numerator += float(value) * weight
        denominator += abs(weight)
    if denominator == 0 or configured == 0:
        return None, 0.0
    score = float(np.clip(numerator / denominator, lower, upper))
    return score, float(np.clip(denominator / configured, 0.0, 1.0))


def surprise_z(actual: pd.Series, forecast: pd.Series, min_history: int = 8) -> float | None:
    frame = pd.concat([actual, forecast], axis=1).dropna()
    if len(frame) < min_history + 1:
        return None
    surprises = frame.iloc[:, 0] - frame.iloc[:, 1]
    current = float(surprises.iloc[-1])
    baseline = surprises.iloc[:-1]
    standard_deviation = float(baseline.std(ddof=1))
    if not math.isfinite(standard_deviation) or standard_deviation <= 1e-12:
        return None
    return _finite_or_none(current / standard_deviation)


def _clean_series(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None
