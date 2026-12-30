"""直接多步模型的时间边界、行序和抽样测试。"""

from importlib.util import find_spec
import unittest

import numpy as np
import pandas as pd

@unittest.skipUnless(find_spec("lightgbm"), "需要 LightGBM")
class DirectFeaturesTest(unittest.TestCase):
    def setUp(self):
        from workspace.functions.models.lightgbm.direct import CATEGORIES, Panel

        p = self.panel = Panel.__new__(Panel)
        p.n, p.end = 3, 476
        p.sales = np.arange(3 * 476).reshape(3, 476)
        p.codes = {key: np.zeros(3, dtype=int)
                   for key in CATEGORIES + ["dept_store", "cat_store"]}
        p.codes["item_id"] = np.arange(3)
        p.cal = pd.DataFrame({"day": np.arange(1, 505)})
        p.calendar = {"test_day": p.cal.day}
        p.snap = np.zeros((3, 504))
        p.week = np.arange(504) // 7
        p.price = np.tile(np.arange(1, 73), (3, 1))

    def test_no_sales_after_origin(self):
        p = self.panel
        x, names, scale, rows, days = p.block(420)
        p.sales[:, 420:] = 30000
        other = p.block(420)
        np.testing.assert_array_equal(x, other[0])
        np.testing.assert_array_equal(scale, other[2])
        np.testing.assert_array_equal(rows, np.tile(np.arange(3), 28))
        np.testing.assert_array_equal(days, np.repeat(np.arange(420, 448), 3))
        np.testing.assert_array_equal(x[:, names.index("lag_28")], p.sales[rows, days-28])
        np.testing.assert_array_equal(x[:, names.index("test_day")], days + 1)
        np.testing.assert_array_equal(x[:, names.index("price")], p.price[rows, p.week[days]])
        self.assertEqual(x[0, names.index("weekday_4")], np.mean([392, 399, 406, 413]))

    def test_training_target_alignment(self):
        p = self.panel
        x, names, y, scale = p.training(476, 2, 2, 42)
        self.assertEqual(x.shape, (112, len(names)))
        np.testing.assert_array_equal(y % 476, np.repeat(np.arange(420, 476), 2))
        np.testing.assert_array_equal(y, x[:, names.index("lag_28")] + 28)
        np.testing.assert_array_equal(p.training(476, 2, 2, 42)[2], y)
        self.assertTrue((scale > 0).all())
        with self.assertRaises(ValueError):
            p.training(477, 2, 2, 42)

    def test_ablation_drops_same_columns_without_changing_rows(self):
        from workspace.functions.models.lightgbm.ablation import keep_columns

        p = self.panel
        full = p.training(476, 2, 2, 42)
        reduced = keep_columns(full, ("horizon", "lag_28"))
        self.assertEqual(reduced[1], [name for name in full[1] if name not in {"horizon", "lag_28"}])
        self.assertEqual(reduced[0].shape, (len(full[2]), len(full[1]) - 2))
        self.assertIs(reduced[2], full[2])
        self.assertIs(reduced[3], full[3])

    def test_history_trials_separate_date_range_from_sample_count(self):
        from workspace.functions.models.lightgbm.ablation import key_trials, trial_sampling

        sample = dict(blocks=40, per_day=1536, seed=42)
        trials = key_trials(sample)
        self.assertEqual(trial_sampling(sample, trials["full"]), (40, 1536))
        self.assertEqual(trial_sampling(sample, trials["short_same_daily"]), (13, 1536))
        blocks, per_day = trial_sampling(sample, trials["short_same_rows"])
        self.assertEqual(blocks, 13)
        self.assertLess(abs(blocks * per_day - 40 * 1536), blocks)

    def test_add_inputs_preserves_base_and_requested_column_order(self):
        from workspace.functions.models.lightgbm.matched_comparison import NAMES, add_inputs

        small = np.arange(30).reshape(2, 15)
        full = np.array([[10, 20, 30], [40, 50, 60]])
        x, names = add_inputs(small, full, ["x", "y", "z"], ("z", "x"))
        self.assertEqual(names, [*NAMES, "z", "x"])
        np.testing.assert_array_equal(x[:, :15], small)
        np.testing.assert_array_equal(x[:, 15:], full[:, [2, 0]])
        with self.assertRaises(ValueError):
            add_inputs(small, full, ["x", "y", "z"], ("x", "x"))

    def test_small_direct_features_keep_same_weekday_and_use_only_known_sales(self):
        from workspace.functions.models.lightgbm.matched_comparison import MatchedPanel

        p = MatchedPanel.__new__(MatchedPanel)
        p.sales = np.arange(90).reshape(3, 30)
        names = ["lag_28", "mean_28", "wday", "snap", "Sporting", "Cultural", "National", "Religious",
                 "after_event", "before_event"]
        idx = np.array([0, 0, 0])
        day = np.array([28, 35, 55])
        codes = (np.zeros(3, dtype=int),)*3
        args = (np.ones((3, len(names))), names, idx, day, 28, codes)
        result = p.small_direct_features(*args)
        np.testing.assert_array_equal(result[:, 0], [21, 21, 27])
        self.assertEqual(result.shape, (3, 15))
        p.sales[:, 28:] = 9000
        np.testing.assert_array_equal(p.small_direct_features(*args), result)
