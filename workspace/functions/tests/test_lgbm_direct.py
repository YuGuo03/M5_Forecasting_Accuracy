"""直接多步模型的时间边界、行序和抽样测试。"""

import unittest

import numpy as np
import pandas as pd

from workspace.functions.models.lightgbm.direct import CATEGORIES, Panel


class DirectFeaturesTest(unittest.TestCase):
    def setUp(self):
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
