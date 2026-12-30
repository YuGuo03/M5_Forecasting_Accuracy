"""诊断表的序列对齐、层级差值和每周误差。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from workspace.functions.evaluation.forecast_diagnostics import level_gap, read_prediction, weekly_errors
from workspace.functions.evaluation.wrmsse import LEVELS


class DiagnosticsTest(unittest.TestCase):
    def test_read_prediction_preserves_evaluation_order(self):
        ids = pd.DataFrame({"id": ["a", "b"]})
        frame = pd.DataFrame(np.tile([[2], [1]], (1, 28)), columns=[f"d_{d}" for d in range(41, 69)])
        frame.insert(0, "id", ["b", "a"])
        with TemporaryDirectory() as temp:
            file = Path(temp) / "pred.csv"
            frame.to_csv(file, index=False)
            values = read_prediction(file, ids, 40)
            self.assertEqual(values.shape, (28, 2))
            np.testing.assert_array_equal(values[0], [1, 2])
            frame.loc[0, "id"] = "c"
            frame.to_csv(file, index=False)
            with self.assertRaises(ValueError):
                read_prediction(file, ids, 40)

    def test_layer_contributions_sum_to_total_gap(self):
        first = {name: 0.8 for name, _ in LEVELS}
        second = dict(first, total=0.2)
        frames = [dict(wrmsse=sum(p.values())/12, per_level=p) for p in (first, second)]
        gap = level_gap(*frames)
        self.assertAlmostEqual(gap.loc[gap.level == "total", "gap"].item(), 0.05)
        self.assertAlmostEqual(gap.gap.sum(), 0.05)

    def test_errors_cancel_only_after_aggregation(self):
        ids = pd.DataFrame({"store_id": ["S", "S"], "cat_id": ["C", "C"], "item_id": ["a", "b"]})
        actual = np.full((28, 2), 4.0)
        result = weekly_errors(ids, actual, {"fixture": actual + [1, -1]})
        self.assertTrue((result.query("level == 'cat_store'").absolute_error_pct == 0).all())
        self.assertTrue((result.query("level == 'item_store'").absolute_error_pct == 25).all())
        self.assertTrue((result.bias_pct == 0).all())
