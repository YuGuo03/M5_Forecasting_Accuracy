"""最终测试的归档归属、预测时间边界和可选评分。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from workspace.functions.evaluation import final_test as final


class FinalTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.run = self.root / "run-a"
        self.run.mkdir()
        self.model = self.run / "latest.txt"
        self.model.touch()
        self.config = self.run / "config.json"
        self.config.write_text('{"model": "latest.txt", "origin": 1885}', encoding="utf-8")
        n = final.LAST
        days = [f"d_{d}" for d in range(1, n + 1)]
        known = 1 + (np.arange(n) % 4)
        all_sales = pd.DataFrame([known, known + 1], columns=days)
        identifiers = pd.DataFrame(dict(id=["a_S_evaluation", "b_S_evaluation"],
                                        item_id=["a", "b"], dept_id="D", cat_id="C",
                                        store_id="S", state_id="CA"))
        pd.concat([identifiers, all_sales], axis=1).to_csv(self.data / "sales_train_evaluation.csv", index=False)
        calendar = pd.DataFrame(dict(d=days, wm_yr_wk=np.arange(n) // 7))
        calendar.to_csv(self.data / "calendar.csv", index=False)
        pd.DataFrame([(item, week) for item in ("a", "b") for week in calendar.wm_yr_wk.unique()],
                     columns=["item_id", "wm_yr_wk"]).assign(store_id="S", sell_price=1.0).to_csv(
                         self.data / "sell_prices.csv", index=False)
        self.pred = all_sales[final.TARGETS].to_numpy().T
        self.truth = self.data / "truth.csv"
        (all_sales[final.TARGETS].assign(id=["a_S_validation", "b_S_validation"])
         .iloc[::-1].to_csv(self.truth, index=False))

    def test_source_variants_resolve_same_run(self):
        for source in (self.run, self.config, self.model):
            self.assertEqual(final.resolve_model(source)[:2], (self.run, self.model))
        best = self.run / "best.pt"
        best.touch()
        self.config.write_text('{"best_model": "best.pt", "latest_model": "latest.txt"}', encoding="utf-8")
        self.assertEqual(final.resolve_model(self.run)[1], best)
        self.assertEqual(final.resolve_model(self.model)[1], self.model)

    def test_prediction_only_and_rerun_writes_next_subfolder(self):
        with patch.object(final, "predict_saved", return_value=self.pred) as predict:
            first, result = final.run_final_test(self.config, root=self.root)
            second, _ = final.run_final_test(self.model, root=self.root)
        self.assertIsNone(result)
        self.assertEqual(first, self.run / "final_test/latest_1942_1969")
        self.assertEqual(second, self.run / "final_test/latest_1942_1969_2")
        self.assertEqual(predict.call_args.args[3].shape, (2, 1941))
        self.assertFalse((first / "scores_1942_1969.json").exists())
        pred = pd.read_csv(first / "pred_1942_1969.csv")
        self.assertEqual(list(pred), ["id", *final.TARGETS])
        meta = json.loads((first / "test_run.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["model_file"], meta["forecast_origin"], meta["training_label_end"], meta["status"]),
                         ("latest.txt", 1941, 1885, "prediction_only"))

    def test_scores_final_truth_only_when_provided(self):
        with patch.object(final, "predict_saved", return_value=self.pred):
            folder, result = final.run_final_test(self.run, root=self.root, truth_path=self.truth)
        self.assertEqual((result["wrmsse"], result["rmse"], result["mae"]), (0.0, 0.0, 0.0))
        self.assertEqual(len(result["per_level"]), 12)
        scores = json.loads((folder / "scores_1942_1969.json").read_text(encoding="utf-8"))
        self.assertEqual((scores["start_day"], scores["end_day"]), (1942, 1969))

    def test_reject_model_trained_into_final_window(self):
        self.config.write_text('{"model": "latest.txt", "origin": 1942}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "训练标签"):
            final.run_final_test(self.run, root=self.root)
        self.assertFalse((self.run / "final_test").exists())
