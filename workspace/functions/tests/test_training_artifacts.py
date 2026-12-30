"""模型库存在时用小型合成销量运行真实训练，验证产物契约。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


def fixture(end):
    n = 10
    ids = pd.DataFrame(dict(id=[f"id{i}" for i in range(n)], item_id=[f"item{i}" for i in range(n)],
                            store_id=[f"store{i}" for i in range(n)], state_id="CA",
                            cat_id=[f"cat{i % 3}" for i in range(n)], dept_id=[f"dept{i % 7}" for i in range(n)]))
    sales = (np.arange(n)[:, None] + np.arange(end)[None, :] % 4 + 1).astype(np.int16)
    cal = pd.DataFrame(dict(day=np.arange(1, end + 1), wm_yr_wk=np.arange(end) // 7,
                            date=pd.date_range("2015-01-01", periods=end), wday=np.arange(end) % 7 + 1,
                            snap_CA=0, snap_TX=0, snap_WI=0, event_type_1=None, event_type_2=None))
    prices = pd.DataFrame([(store, item, int(week), 1.0)
                           for store, item in zip(ids.store_id, ids.item_id)
                           for week in cal.wm_yr_wk.unique()],
                          columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])
    return ids, sales, cal, prices


class TrainingArtifacts(unittest.TestCase):
    @unittest.skipUnless(find_spec("lightgbm"), "需要 LightGBM")
    def test_tree_selection_and_refit_use_distinct_label_endpoints(self):
        from workspace.functions.models.lightgbm import experiment as workflow

        ids, sales, cal, prices = fixture(84)
        configs = {
            "small": dict(normalize=False, params=dict(objective="tweedie", num_leaves=4,
                          min_data_in_leaf=5, num_threads=1, verbosity=-1, tweedie_variance_power=1.1)),
            "large": dict(normalize=False, params=dict(objective="tweedie", num_leaves=8,
                          min_data_in_leaf=5, num_threads=1, verbosity=-1, tweedie_variance_power=1.1)),
        }
        experiment = workflow.Experiment(15, 28, configs, (2, 3))
        with TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(workflow, "training_matrix", wraps=workflow.training_matrix) as matrix:
                result = workflow.select_and_refit(experiment, ids, sales, cal, prices, out, valid_origin=56)
            self.assertEqual([call.args[0].shape[1] for call in matrix.call_args_list], [56, 84])
            self.assertEqual([p.name for p in out.glob("*.txt")], ["latest.txt"])
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            best = json.loads((out / "best_config.json").read_text(encoding="utf-8"))
            results = pd.read_csv(out / "validation_log.csv")
            self.assertEqual(len(results), 4)
            self.assertEqual((config["train_start"], config["origin"]), (57, 84))
            self.assertEqual((best["candidate_train_end"], best["refit_end"]), (56, 84))
            self.assertEqual(config["validation"]["metric"], "wrmsse")
            self.assertAlmostEqual(best["validation_wrmsse"], results.wrmsse.min())
            self.assertAlmostEqual(config["validation"]["wrmsse"], result["wrmsse"])
            self.assertEqual(config["params"], configs[best["candidate"]]["params"])
            for file in ("training_log.csv", "validation_log.csv", "pred_57_84.csv", "scores_57_84.json",
                         "feature_importance.csv", "search_config.json"):
                self.assertTrue((out / file).is_file(), file)

    @unittest.skipUnless(find_spec("lightgbm"), "需要 LightGBM")
    def test_direct_cv_keeps_predictions_from_the_validation_fold(self):
        from workspace.functions.models.lightgbm.direct import Panel, cross_validate

        ids, sales, cal, prices = fixture(504)
        panel = Panel.__new__(Panel)
        panel.ids, panel.sales, panel.cal, panel.prices = ids, sales, cal, prices
        panel.n, panel.end = sales.shape
        panel.codes = {name: pd.factorize(ids[name], sort=True)[0]
                       for name in ("state_id", "store_id", "cat_id", "dept_id", "item_id")}
        panel.codes["cat_store"] = panel.codes["store_id"]
        panel.codes["dept_store"] = panel.codes["store_id"]
        panel.calendar = {"wday": cal.wday}
        panel.week = cal.wm_yr_wk.to_numpy()
        panel.snap = np.zeros((3, len(cal)))
        panel.price = np.ones((panel.n, panel.week.max() + 1))
        config = dict(normalize=False, params=dict(objective="tweedie", metric="None", num_threads=1,
                                                    verbosity=-1, tweedie_variance_power=1.1))
        with TemporaryDirectory() as directory:
            out = Path(directory)
            last_fold = {}
            result = cross_validate(panel, [476], {"raw": config}, [2, 3],
                                    dict(blocks=1, per_day=5, seed=42), out, last_fold=last_fold)
            self.assertEqual(set(last_fold), {("raw", 2), ("raw", 3)})
            for row in result.itertuples():
                pred = last_fold[(row.model, row.rounds)]
                self.assertEqual(pred.shape, (28, panel.n))
                self.assertAlmostEqual(row.wrmsse, panel.score(476, pred)["wrmsse"])
            self.assertTrue((out / "training_log.csv").is_file())
            self.assertTrue((out / "cv_scores.csv").is_file())

    def test_tcn_uses_same_split_as_lightgbm(self):
        from workspace.functions.models.lightgbm.experiment import VALID_ORIGIN
        from workspace.functions.models.tcn import training as workflow

        self.assertEqual(workflow.VALID_ORIGIN, VALID_ORIGIN)
        self.assertEqual((workflow.VALID_ORIGIN, workflow.TEST_ORIGIN), (1913, 1941))
        first = workflow.training_origins(1913, 28)
        refit = workflow.training_origins(1941, 28)
        self.assertEqual(first, list(range(373, 1886, 28)))
        self.assertEqual(refit, [*first, 1913])
        self.assertEqual(workflow.training_origins(393, 28), [365])
        for end, step in ((392, 28), (1941, 0)):
            with self.assertRaises(ValueError):
                workflow.training_origins(end, step)

    def test_tcn_selection_and_refit_use_distinct_label_endpoints(self):
        from workspace.functions.evaluation import tcn
        from workspace.functions.models.tcn import training as workflow

        ids, sales, cal, prices = fixture(458)
        config = workflow.TrainConfig(epochs=2, batch=5, eval_batch=5)
        candidate_model, refit_model = object(), object()
        truth = sales[:, 430:458].T.astype(np.float32)

        def fit(tables, origins, config, epochs, out, device, *, phase, on_epoch=None):
            if phase == "refit":
                self.assertIsNone(on_epoch)
                return refit_model
            for epoch in range(1, epochs + 1):
                on_epoch(candidate_model, epoch)
            return candidate_model

        with TemporaryDirectory() as directory, patch(
            "workspace.functions.models.tcn.training._fit", side_effect=fit
        ) as train, patch.object(tcn, "predict_model", side_effect=(truth, truth + 1)) as predict, patch.object(
            workflow, "_save_model"
        ) as save:
            out = Path(directory)
            result = workflow.select_and_refit(config, ids, sales, cal, prices, out, "cpu", valid_origin=430)
            self.assertEqual(result["wrmsse"], 0.0)
            self.assertEqual([(call.args[0]["sales"].shape[1], call.args[1][-1] + 28, call.args[3])
                              for call in train.call_args_list], [(430, 430, 2), (458, 458, 1)])
            self.assertEqual(predict.call_count, 2)
            self.assertTrue(all(call.args[1]["sales"].shape[1] == call.args[2] == 430
                                for call in predict.call_args_list))
            save.assert_called_once_with(refit_model, out / "latest.pt")
            best = json.loads((out / "best_config.json").read_text(encoding="utf-8"))
            self.assertEqual((best["candidate_train_end"], best["validation_start"], best["refit_end"],
                              best["selected_epochs"]), (430, 431, 458, 1))
            results = pd.read_csv(out / "validation_log.csv")
            self.assertEqual(results.is_best.tolist(), [1, 0])
            exported = pd.read_csv(out / "pred_431_458.csv").iloc[:, 1:].to_numpy().T
            np.testing.assert_array_equal(exported, truth)

    def test_tcn_experiment_scores_final_window_with_refit_checkpoint(self):
        from workspace.functions.config import paths
        from workspace.functions.evaluation import final_test, tcn
        from workspace.functions.models.tcn import training as workflow

        ids, sales, cal, prices = fixture(final_test.LAST)
        days = [f"d_{day}" for day in cal.day]
        final_truth = sales[:, final_test.ORIGIN:].T.astype(np.float32)
        validation_truth = sales[:, workflow.VALID_ORIGIN:final_test.ORIGIN].T.astype(np.float32)

        def fit(tables, origins, config, epochs, out, device, *, phase, on_epoch=None):
            if on_epoch is not None:
                on_epoch(object(), 1)
            return object()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            (root / "workspace" / "outputs").mkdir(parents=True)
            data.mkdir()
            cal.assign(d=days).to_csv(data / "calendar.csv", index=False)
            prices.to_csv(data / "sell_prices.csv", index=False)
            wide = pd.concat([ids, pd.DataFrame(sales, columns=days)], axis=1)
            # 即使原始历史表意外包含最终标签，也只能读取到 d_1941。
            wide.to_csv(data / paths.SALES_EVAL.name, index=False)
            wide[["id", *final_test.TARGETS]].to_csv(data / final_test.TRUTH_FILENAME, index=False)
            with patch.object(workflow, "_fit", side_effect=fit), patch.object(
                workflow, "_save_model", side_effect=lambda _, path: path.touch()
            ), patch.object(tcn, "predict_model", return_value=validation_truth), patch.object(
                tcn, "predict", return_value=final_truth
            ) as final_predict:
                out, scores = workflow.run_tcn_experiment(workflow.TrainConfig(epochs=1), root=root, device="cpu")
            checkpoint, tables, origin = final_predict.call_args.args
            self.assertEqual((checkpoint, origin), (out / "latest.pt", 1941))
            self.assertEqual(tables["sales"].shape[1], 1941)
            np.testing.assert_array_equal(scores.to_numpy(), np.zeros((2, 3)))
            summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
            meta = json.loads((out / summary["final_test"] / "test_run.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["training_label_end"], meta["start_day"], meta["end_day"]), (1941, 1942, 1969))

    @unittest.skipUnless(find_spec("torch"), "需要 PyTorch")
    def test_tcn_refit_checkpoint_can_predict(self):
        import torch
        from workspace.functions.evaluation.final_test import resolve_model
        from workspace.functions.evaluation.tcn import predict
        from workspace.functions.models.tcn.features import build_tables
        from workspace.functions.models.tcn.training import TrainConfig, select_and_refit

        torch.set_num_threads(1)
        ids, sales, cal, prices = fixture(458 + 28)
        config = TrainConfig(epochs=2, batch=5, eval_batch=5, hidden=2, dilations=(1,))
        with TemporaryDirectory() as directory:
            out = Path(directory)
            result = select_and_refit(config, ids, sales, cal, prices, out, "cpu", valid_origin=430)
            _, checkpoint, settings = resolve_model(out)
            self.assertEqual((checkpoint.name, settings["origin"]), ("latest.pt", 458))
            log = pd.read_csv(out / "training_log.csv")
            self.assertEqual(log.phase.tolist(), ["validation_fit"] * 2 + ["refit"] * settings["selected_epochs"])
            scores = pd.read_csv(out / "validation_log.csv")
            self.assertAlmostEqual(result["wrmsse"], scores.wrmsse.min())
            pred = predict(checkpoint, build_tables(sales[:, :458], ids, cal), 458, "cpu", 5)
            self.assertEqual(pred.shape, (28, len(ids)))
            self.assertTrue(np.isfinite(pred).all())
