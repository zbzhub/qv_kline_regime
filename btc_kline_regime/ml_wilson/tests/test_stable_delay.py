from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_regime.stable_delay import assign_fixed_splits, boundary_tolerant_accuracy


class StableDelayTests(unittest.TestCase):
    def test_fixed_split_rejects_a_cut_segment(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=8, freq="D"),
                "segment_id": [1, 1, 2, 2, 2, 3, 3, 3],
            }
        )
        with self.assertRaisesRegex(ValueError, "cuts Stable segment"):
            assign_fixed_splits(
                frame,
                validation_start="2025-01-04",
                test_start="2025-01-07",
            )

    def test_boundary_tolerance_accepts_nearby_truth(self) -> None:
        truth = np.array(["A", "A", "B", "B"], dtype=object)
        prediction = np.array(["A", "B", "B", "B"], dtype=object)
        self.assertEqual(
            boundary_tolerant_accuracy(truth, prediction, days=1),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
