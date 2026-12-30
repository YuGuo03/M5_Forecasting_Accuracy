"""在项目根目录运行 python -m unittest discover -s workspace/functions/tests。"""

import unittest

import numpy as np
import pandas as pd

from workspace.functions.evaluation import wrmsse as m5


class TestWRMSSE(unittest.TestCase):
    def setUp(self):
        # 同门店、同部门的两件商品。前三天不在销售额窗口内。
        self.ids = pd.DataFrame({
            "state_id": ["CA", "CA"], "store_id": ["S", "S"],
            "cat_id": ["C", "C"], "dept_id": ["D", "D"], "item_id": ["A", "B"],
        })
        history = [0, 0, 1] + [2, 1] * 14
        self.sales = np.array([history + [5] * 28] * 2, dtype=np.int16)
        self.preds = np.tile([7.0, 4.0], (28, 1))
        # 只提供历史日历和价格。第 0 周 B 的高售价不应进入权重。
        self.cal = pd.DataFrame({
            "day": np.arange(1, 32), "wm_yr_wk": [0] * 3 + list(np.repeat([1, 2, 3, 4], 7)),
        })
        self.prices = pd.DataFrame({
            "store_id": ["S"] * 10, "item_id": ["A"] * 5 + ["B"] * 5,
            "wm_yr_wk": list(range(5)) * 2, "sell_price": [1, 1, 1, 5, 5, 100, 1, 1, 1, 1],
        })

    def score(self):
        return m5.score(self.sales, self.ids, self.cal, self.prices, self.preds, 32, 59, False)

    def test_hierarchy_and_revenue(self):
        result = self.score()
        # 每个商品的差分均方为 1，合并后为 4。历史销售额 A:B = 126:42。
        self.assertEqual(list(result["per_level"]), [
            "total", "total_state", "total_store", "cat", "dept", "cat_state",
            "dept_state", "cat_store", "dept_store", "item", "item_state", "item_store",
        ])
        for name, value in result["per_level"].items():
            # 两个商品误差相抵后总误差为 1，分商品时为 2 和 1。
            self.assertAlmostEqual(value, 1.75 if name.startswith("item") else 0.5)
        self.assertAlmostEqual(result["wrmsse"], (9 * 0.5 + 3 * 1.75) / 12)

    def test_scale_keeps_zeros_after_first_sale(self):
        scale = m5._naive_scale(np.array([[0, 0, 4, 0, 2], [0, 0, 0, 0, 0]]))
        np.testing.assert_allclose(scale, [10.0, 0.0])

    def test_zero_weight_and_no_price_before_launch(self):
        self.sales[1, :31] = 0
        self.prices = self.prices[self.prices.item_id == "A"]
        result = self.score()
        self.assertAlmostEqual(result["per_level"]["item_store"], 2.0)
        self.assertAlmostEqual(result["per_level"]["total"], 1.0)

    def test_perfect_forecast(self):
        self.preds = self.sales[:, 31:].T
        self.assertEqual(self.score()["wrmsse"], 0.0)

    def test_repeated_scoring_reuses_prepared_history(self):
        evaluate = m5.prepare_score(self.sales, self.ids, self.cal, self.prices, 32, 59)
        self.assertEqual(evaluate(self.preds), self.score())
        self.assertEqual(evaluate(self.sales[:, 31:].T)["wrmsse"], 0.0)
        np.testing.assert_allclose(evaluate(self.preds)["wrmsse"], (9 * 0.5 + 3 * 1.75) / 12)

    def test_missing_price_for_sales(self):
        self.prices = self.prices[self.prices.wm_yr_wk != 4]
        with self.assertRaisesRegex(ValueError, "售价"):
            self.score()

    def test_undefined_score_is_not_zero(self):
        self.sales[0, :31] = 1
        with self.assertRaisesRegex(ValueError, "差分均方"):
            self.score()
        self.sales[:, :31] = 0
        with self.assertRaisesRegex(ValueError, "总销售额"):
            self.score()

    def test_invalid_predictions(self):
        self.preds[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            self.score()
        self.preds = self.preds.T
        with self.assertRaisesRegex(ValueError, "维度"):
            self.score()

    def test_invalid_windows(self):
        for start, end in [(32, 58), (28, 55), (33, 60)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                m5._check_window(start, end, 59)
