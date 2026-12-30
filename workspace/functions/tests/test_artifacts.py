"""不依赖模型库或原始数据，检查运行目录和产物可读性。"""

import csv
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from workspace.functions.artifacts import lightgbm_logger, save_forecast
from workspace.functions.config import paths
from workspace.functions.evaluation.lightgbm import compare_recursive


class RunDirectoryTests(unittest.TestCase):
    def test_default_date_uses_local_today(self):
        class LocalDate(date):
            @classmethod
            def today(cls):
                return cls(2026, 12, 23)

        with TemporaryDirectory() as temp, patch.object(paths, "date", LocalDate):
            self.assertEqual(paths.create_run(paths.TCN_DEFAULT, outputs=temp).name,
                             "2026_12_23_tcn_42ch_res_1")

    def test_date_number_and_no_overwrite(self):
        with TemporaryDirectory() as temp:
            day = date(2026, 12, 23)
            model = paths.LGBM_365D
            first = paths.create_run(model, run_date=day, outputs=temp)
            self.assertEqual(first.name, "2026_12_23_lightgbm_11feat_365d_res_1")
            self.assertEqual(first.parent, Path(temp))
            (first / "original.txt").write_text("original", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                paths.create_run(model, run_date=day, run_number=1, outputs=temp)
            self.assertEqual((first / "original.txt").read_text(encoding="utf-8"), "original")
            paths.create_run(model, run_date=day, run_number=9, outputs=temp)
            self.assertEqual(paths.create_run(model, run_date=day, outputs=temp).name[-6:], "res_10")
            self.assertTrue(paths.create_run(paths.LGBM_BASELINE, run_date=day, outputs=temp).name.endswith("res_1"))
            self.assertTrue(paths.create_run(model, run_date=date(2026, 12, 24), outputs=temp).name.endswith("res_1"))

    def test_find_latest_skips_runs_without_required_files_and_supports_legacy(self):
        with TemporaryDirectory() as temp:
            model = paths.LGBM_DIRECT
            required = ("config.json", "lgbm_direct_1913.txt")
            legacy = Path(temp) / "2026_12_15_lightgbm_74feat_direct_28d_cv_and_test"
            legacy.mkdir()
            for filename in required:
                (legacy / filename).touch()
            day = date(2026, 12, 23)
            incomplete = paths.create_run(model, run_date=day, run_number=11, outputs=temp)
            (incomplete / required[0]).touch()
            self.assertEqual(paths.find_run(model, *required, outputs=temp), legacy)
            for n in (2, 10):
                complete = paths.create_run(model, run_date=day, run_number=n, outputs=temp)
                for filename in required:
                    (complete / filename).touch()
            self.assertEqual(paths.find_run(model, *required, outputs=temp), complete)

    def test_checkpoint_prefers_new_names_and_keeps_legacy_readable(self):
        with TemporaryDirectory() as temp:
            model = paths.LGBM_DIRECT
            legacy = Path(temp) / "2026_12_15_lightgbm_74feat_direct_28d_cv_and_test"
            legacy.mkdir()
            old_weight = legacy / "lgbm_direct_1913.txt"
            old_weight.touch()
            (legacy / "config.json").touch()
            new = paths.create_run(model, run_date=date(2026, 12, 23), outputs=temp)
            new_weight = new / "latest.txt"
            new_weight.touch()
            self.assertEqual(paths.find_checkpoint(model, required=("config.json",), outputs=temp), old_weight)
            (new / "config.json").touch()
            self.assertEqual(paths.find_checkpoint(model, required=("config.json",), outputs=temp), new_weight)
            self.assertEqual(paths.find_checkpoint(model, run_dir=legacy), old_weight)
            with self.assertRaises(ValueError):
                paths.find_checkpoint(model, "best", outputs=temp)

    def test_tcn_checkpoint_kinds(self):
        with TemporaryDirectory() as temp:
            run = paths.create_run(paths.TCN_DEFAULT, outputs=temp)
            for name in ("best.pt", "latest.pt"):
                (run / name).touch()
            self.assertEqual(paths.find_checkpoint(paths.TCN_DEFAULT, "best", outputs=temp), run / "best.pt")
            self.assertEqual(paths.find_checkpoint(paths.TCN_DEFAULT, outputs=temp), run / "latest.pt")


class ArtifactTests(unittest.TestCase):
    def test_recursive_evaluation_exports_current_model_and_comparison(self):
        ids = pd.DataFrame({"id": ["a", "b"], "item_id": ["A", "B"], "store_id": ["S", "S"],
                            "state_id": ["CA", "CA"], "cat_id": ["C", "C"], "dept_id": ["D", "D"]})
        sales = np.tile([1, 2], (2, 28))
        cal = pd.DataFrame({"day": np.arange(1, 57), "wm_yr_wk": np.repeat(np.arange(8), 7)})
        prices = pd.DataFrame({"store_id": "S", "item_id": np.repeat(["A", "B"], 4),
                               "wm_yr_wk": np.tile(np.arange(4), 2), "sell_price": 1.0})
        pred = sales[:, 28:].T
        with TemporaryDirectory() as temp, patch(
            "workspace.functions.evaluation.lightgbm.rollout", return_value=pred
        ) as rollout:
            result = compare_recursive(None, "model", ids, sales, cal, prices, origin=28, output_dir=temp)
            self.assertEqual(rollout.call_args.args[1].shape, (2, 28))
            self.assertEqual(result.loc["model", "WRMSSE"], 0.0)
            self.assertEqual(set(result.index), {"lag_7", "model"})
            self.assertTrue((Path(temp) / "validation_comparison.csv").is_file())
            frame = pd.read_csv(Path(temp) / "pred_29_56.csv")
            np.testing.assert_array_equal(frame.iloc[:, 1:].to_numpy(), pred.T)

    def test_forecast_rows_and_dates(self):
        ids = pd.DataFrame({"id": ["item_b", "item_a"]})
        predictions = np.array([[1.0, 3.0], [2.0, 4.0]])
        with TemporaryDirectory() as temp:
            path = save_forecast(temp, ids, predictions, 1886, {"wrmsse": 0.3, "per_level": {"total": 0.1}})
            frame = pd.read_csv(path)
            self.assertEqual(path.name, "pred_1886_1887.csv")
            self.assertEqual(list(frame), ["id", "d_1886", "d_1887"])
            self.assertEqual(frame["id"].tolist(), ids["id"].tolist())
            np.testing.assert_array_equal(frame.iloc[:, 1:].to_numpy(), predictions.T)
            result = json.loads((path.parent / "scores_1886_1887.json").read_text(encoding="utf-8"))
            self.assertEqual((result["start_day"], result["end_day"]), (1886, 1887))
            self.assertEqual(result["per_level"], {"total": 0.1})
            with self.assertRaises(ValueError):
                save_forecast(temp, ids, np.ones((2, 3)), 1886)

    def test_lightgbm_log_has_one_header_and_clear_validation_label(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "training_log.csv"
            callback = lightgbm_logger(path, phase="fit", origin=1885, model="lgbm")
            callback(SimpleNamespace(iteration=0, evaluation_result_list=[("train", "rmse", 1.1, False)]))
            callback(SimpleNamespace(iteration=1, evaluation_result_list=[("valid_one_step", "rmse", 1.0, False)]))
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([(row["iteration"], row["dataset"], row["value"]) for row in rows],
                             [("1", "train", "1.1"), ("2", "valid_one_step", "1.0")])
