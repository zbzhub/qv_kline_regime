from __future__ import annotations

import numpy as np
import pandas as pd


def generate_demo_bars(size: int = 900, seed: int = 7) -> pd.DataFrame:
    if size < 120:
        raise ValueError("demo requires at least 120 bars")
    rng = np.random.default_rng(seed)
    segments = [
        (0.0002, 0.012),
        (0.0060, 0.006),
        (0.0015, 0.024),
        (-0.0060, 0.006),
        (-0.0015, 0.024),
        (0.0000, 0.006),
    ]
    segment_length = int(np.ceil(size / len(segments)))
    returns: list[float] = []
    for drift, volatility in segments:
        returns.extend(rng.normal(drift, volatility, segment_length).tolist())
    returns_array = np.asarray(returns[:size])
    close = 20_000.0 * np.exp(np.cumsum(returns_array))
    open_price = np.r_[close[0], close[:-1]]
    intraday = np.maximum(np.abs(returns_array), 0.004) + rng.uniform(0.001, 0.008, size)
    high = np.maximum(open_price, close) * (1.0 + intraday * 0.5)
    low = np.minimum(open_price, close) * (1.0 - intraday * 0.5)
    timestamp = pd.date_range("2023-01-01", periods=size, freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.lognormal(10.0, 0.4, size),
            "is_closed": True,
            "quality_level": 0,
            "anomaly_flags": 0,
            "repaired": False,
            "source_status": 0,
        }
    )
