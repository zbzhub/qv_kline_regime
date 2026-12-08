from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_regime.features import build_features
from kline_regime.modeling import decode_probabilities, decode_transition_probabilities
from kline_regime.splits import assert_no_segment_overlap, build_segment_split


def sample_ohlcv(days: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    returns = rng.normal(0.001, 0.02, days)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, days))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.02, days))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.02, days))
    volume = rng.lognormal(8, 0.4, days)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "trades": rng.integers(1000, 10000, days),
            "taker_buy_base_volume": volume * rng.uniform(0.35, 0.65, days),
            "taker_buy_quote_volume": volume * close * 0.5,
        }
    )


class CausalityTests(unittest.TestCase):
    def test_future_ohlcv_does_not_change_past_features(self) -> None:
        source = sample_ohlcv()
        cutoff = 150
        original = build_features(source).frame.iloc[:cutoff].reset_index(drop=True)
        changed = source.copy()
        changed.loc[cutoff:, ["open", "high", "low", "close", "volume", "quote_volume"]] *= 10
        rebuilt = build_features(changed).frame.iloc[:cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(original, rebuilt, check_exact=False, rtol=1e-12, atol=1e-12)

    def test_future_probabilities_do_not_change_past_decoding(self) -> None:
        rng = np.random.default_rng(2)
        probabilities = rng.dirichlet(np.ones(6), size=80)
        first, _ = decode_probabilities(probabilities, alpha=0.35, margin=0.06, confirm_days=3)
        changed = probabilities.copy()
        changed[50:] = rng.dirichlet(np.ones(6), size=30)
        second, _ = decode_probabilities(changed, alpha=0.35, margin=0.06, confirm_days=3)
        np.testing.assert_array_equal(first[:50], second[:50])

    def test_transition_filter_is_causal(self) -> None:
        rng = np.random.default_rng(3)
        probabilities = rng.dirichlet(np.ones(6), size=80)
        switch = np.ones((6, 6), dtype=float) - np.eye(6)
        switch /= switch.sum(axis=1, keepdims=True)
        first, _ = decode_transition_probabilities(probabilities, switch, 0.96, 1.5)
        changed = probabilities.copy()
        changed[50:] = rng.dirichlet(np.ones(6), size=30)
        second, _ = decode_transition_probabilities(changed, switch, 0.96, 1.5)
        np.testing.assert_array_equal(first[:50], second[:50])


class SplitTests(unittest.TestCase):
    def test_segment_split_has_no_overlap(self) -> None:
        rows = []
        date = pd.Timestamp("2018-01-01")
        regimes = ["UNILATERAL_UP", "CHOPPY_UP", "NARROW_RANGE", "WIDE_RANGE", "CHOPPY_DOWN", "UNILATERAL_DOWN"]
        for segment_id in range(1, 81):
            for _ in range(10):
                rows.append({"date": date, "segment_id": segment_id, "regime_code": regimes[segment_id % 6]})
                date += pd.Timedelta(days=1)
        frame = pd.DataFrame(rows)
        hint = frame.loc[frame["segment_id"].eq(65), "date"].iloc[3]
        split = build_segment_split(
            frame,
            test_date_hint=hint.strftime("%Y-%m-%d"),
            validation_folds=3,
            validation_segments=10,
            minimum_train_segments=20,
        )
        assert_no_segment_overlap(split)
        self.assertEqual(split.test_segments[0], 65)
        self.assertTrue(set(split.pretest_segments).isdisjoint(split.test_segments))


if __name__ == "__main__":
    unittest.main()
