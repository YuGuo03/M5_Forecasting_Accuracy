"""五个 LightGBM 实验共用的时间留出验证、重训和最终测试。"""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from ...artifacts import append_log, lightgbm_logger, save_forecast, write_json
from ...config import paths
from ...evaluation.final_test import (
    ORIGIN as TEST_ORIGIN, TRUTH_FILENAME, load_known_sales, load_scoring_prices,
    point_errors, run_final_test,
)
from ...evaluation.wrmsse import M5_HORIZON, prepare_score
from ...pre_process.loaders import load_calendar
from .direct import CATEGORIES, Panel, fit, forecast
from .recursive import rollout, training_matrix

VALID_ORIGIN = TEST_ORIGIN - M5_HORIZON


@dataclass(frozen=True)
class Experiment:
    width: int
    train_days: int
    configs: dict
    rounds: tuple[int, ...]
    sample: dict | None = None


def experiments(num_threads=8):
    common = dict(objective="tweedie", verbosity=-1, num_threads=num_threads, seed=42,
                  deterministic=True, force_col_wise=True, bagging_freq=1)
    recursive = dict(common, max_bin=255, bagging_fraction=0.8, feature_fraction=0.9,
                     learning_rate=0.05, tweedie_variance_power=1.1)
    recursive_configs = {
        "leaves_63": dict(normalize=False, params=dict(recursive, num_leaves=63, min_data_in_leaf=100)),
        "leaves_128": dict(normalize=False, params=dict(recursive, num_leaves=128, min_data_in_leaf=100)),
    }
    direct = dict(common, max_bin=127, bagging_fraction=0.85)
    direct_configs = {
        "raw": dict(normalize=False, params=dict(direct, learning_rate=0.075, tweedie_variance_power=1.2,
                    num_leaves=95, min_data_in_leaf=150, feature_fraction=0.9, lambda_l2=2.0)),
        "scaled": dict(normalize=True, params=dict(direct, learning_rate=0.06, tweedie_variance_power=1.1,
                       num_leaves=63, min_data_in_leaf=250, feature_fraction=0.85, lambda_l2=5.0)),
    }
    return {
        paths.LGBM_BASELINE: Experiment(11, 180, recursive_configs, (150, 300)),
        paths.LGBM_365D: Experiment(11, 365, recursive_configs, (150, 300)),
        paths.LGBM_CALENDAR: Experiment(14, 180, recursive_configs, (150, 300)),
        paths.LGBM_HIERARCHICAL: Experiment(15, 365, recursive_configs, (150, 300)),
        paths.LGBM_DIRECT: Experiment(74, 40 * M5_HORIZON, direct_configs, (90, 180, 270, 360),
                                      dict(blocks=40, per_day=1536, seed=42)),
    }


def select_and_refit(experiment, ids, sales, cal, prices, out, *, valid_origin=VALID_ORIGIN, panel=None):
    """验证期内的销量只用于给候选预测评分，选定配置后才纳入重训。"""
    import lightgbm as lgb

    out = Path(out)
    refit_end = valid_origin + M5_HORIZON
    if sales.shape[1] < refit_end:
        raise ValueError("销量表需要覆盖完整的 28 天验证时段")
    known = sales[:, :valid_origin]
    actual = sales[:, valid_origin:refit_end].T
    evaluate = prepare_score(sales, ids, cal, prices, valid_origin + 1, refit_end)
    categories = CATEGORIES if panel is not None else []

    def training_data(end):
        if panel is not None:
            return panel.training(end, **experiment.sample)
        x, y, names = training_matrix(sales[:, :end], ids, cal, experiment.width, end, experiment.train_days)
        return x, names, y, None

    write_json(out / "search_config.json", dict(
        train_start=valid_origin - experiment.train_days + 1, train_end=valid_origin,
        validation_start=valid_origin + 1, validation_end=refit_end, metric="wrmsse",
        candidates=experiment.configs, rounds=experiment.rounds, sampling=experiment.sample,
    ))
    train = training_data(valid_origin)
    valid_block = panel.block(valid_origin) if panel is not None else None
    best = None
    for name, config in experiment.configs.items():
        started = monotonic()
        logger = lightgbm_logger(out / "training_log.csv", phase="validation_fit", origin=valid_origin, model=name)
        booster = fit(train, config, max(experiment.rounds), logger, categories=categories)
        fit_seconds = monotonic() - started
        for rounds in experiment.rounds:
            if rounds > booster.current_iteration():
                continue
            if panel is None:
                pred = rollout(booster, known, ids, cal, rounds=rounds, num_threads=config["params"]["num_threads"])
            else:
                pred = forecast(booster, valid_block, config, rounds)
            metrics = {**evaluate(pred), **point_errors(pred, actual)}
            value = metrics["wrmsse"]
            if not np.isfinite(value):
                raise ValueError("验证 WRMSSE 无效")
            append_log(out / "validation_log.csv", dict(candidate=name, rounds=rounds, origin=valid_origin,
                       wrmsse=value, rmse=metrics["rmse"], mae=metrics["mae"], fit_seconds=round(fit_seconds, 3)))
            print(f"{name} · {rounds} 轮 · 验证 WRMSSE {value:.6f}", flush=True)
            rank = (value, rounds, name)
            if best is None or rank < best[0]:
                best = rank, config, pred, metrics
        del booster
    del train, valid_block
    if best is None:
        raise RuntimeError("候选模型没有达到可评估的训练轮数")
    (_, rounds, name), selected, pred, validation = best
    save_forecast(out, ids, pred, valid_origin + 1, validation)
    write_json(out / "best_config.json", dict(
        candidate=name, config=selected, num_boost_round=rounds, validation_wrmsse=validation["wrmsse"],
        candidate_train_start=valid_origin - experiment.train_days + 1, candidate_train_end=valid_origin,
        validation_start=valid_origin + 1, validation_end=refit_end, refit_end=refit_end,
        feature_count=experiment.width, train_days=experiment.train_days, sampling=experiment.sample,
    ))

    train = training_data(refit_end)
    logger = lightgbm_logger(out / "training_log.csv", phase="refit", origin=refit_end, model=name)
    model = fit(train, selected, rounds, logger, categories=categories)
    settings = dict(model="latest.txt", latest_model="latest.txt", candidate=name,
                    params=selected["params"], config=selected, num_boost_round=rounds,
                    iterations_trained=model.current_iteration(), features=train[1], categorical=categories,
                    train_start=refit_end - experiment.train_days + 1, origin=refit_end, train_rows=len(train[2]),
                    sampling=experiment.sample, lightgbm_version=lgb.__version__,
                    validation=dict(metric="wrmsse", origin=valid_origin, start_day=valid_origin + 1,
                                    end_day=refit_end, wrmsse=validation["wrmsse"],
                                    selection="minimum_wrmsse"))
    del train
    importance = pd.DataFrame(dict(feature=model.feature_name(), gain=model.feature_importance(importance_type="gain"),
                                   split=model.feature_importance(importance_type="split")))
    gain = importance["gain"].sum()
    importance["gain_pct"] = 100 * importance["gain"] / gain if gain else 0.0
    importance.sort_values("gain", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    temporary = out / "latest.txt.tmp"
    model.save_model(str(temporary))
    write_json(out / "config.json", settings)
    temporary.replace(out / settings["model"])
    print(f"已用 {name} · {rounds} 轮重训至 d_{refit_end}", flush=True)
    return validation


def run_tree_experiment(model_name, *, run_date=None, run_number=None, root=paths.PROJECT_ROOT,
                        num_threads=8, truth_path=None):
    """运行一个树模型并在同一次运行目录保存验证与最终测试结果。"""
    root = Path(root).resolve()
    data = root / "data"
    truth_path = data / TRUTH_FILENAME if truth_path is None else Path(truth_path)
    if not truth_path.is_file():
        raise FileNotFoundError(f"最终测试需要真实销量：{truth_path}")
    experiment = experiments(num_threads)[model_name]
    ids, sales = load_known_sales(data / paths.SALES_EVAL.name)
    panel = Panel(root, ids=ids, sales=sales) if experiment.sample is not None else None
    cal = panel.cal if panel is not None else load_calendar(data)
    prices = load_scoring_prices(data, cal, VALID_ORIGIN)
    out = paths.create_run(model_name, run_date=run_date, run_number=run_number, outputs=root / "workspace" / "outputs")
    print(f"训练结果目录 {out}", flush=True)
    started = monotonic()
    validation = select_and_refit(experiment, ids, sales, cal, prices, out, panel=panel)
    del panel, ids, sales, cal, prices
    test_dir, final = run_final_test(out, truth_path=truth_path, root=root)
    write_json(out / "run_summary.json", dict(experiment=model_name, validation_wrmsse=validation["wrmsse"],
               final_wrmsse=final["wrmsse"], elapsed_seconds=round(monotonic() - started, 3),
               final_test=test_dir.relative_to(out).as_posix()))
    print(f"最终测试 WRMSSE {final['wrmsse']:.6f}", flush=True)
    return out, pd.DataFrame([validation, final], index=["验证", "最终测试"])[["wrmsse", "rmse", "mae"]]
