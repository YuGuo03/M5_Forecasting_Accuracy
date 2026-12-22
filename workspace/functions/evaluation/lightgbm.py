"""LightGBM 递归模型的离线验证及保存模型评分。"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..models.lightgbm.recursive import rollout
from ..pre_process.loaders import load_evaluation
from .wrmsse import M5_HORIZON, _check_window, score


def compare_recursive(model, name, ids, sales, cal, prices, baseline_path, origin=1885):
    """同一历史窗口比较 lag_7、可选的已保存基线和当前模型。"""
    import lightgbm as lgb

    end = origin + M5_HORIZON
    _check_window(origin + 1, end, sales.shape[1])
    history = sales[:, :origin]
    truth = sales[:, origin:end].T
    forecasts = {"lag_7": np.tile(history[:, -7:].T, (4, 1))}
    if Path(baseline_path).is_file():
        baseline = lgb.Booster(model_file=str(baseline_path))
        forecasts["11 特征 · 180 天"] = rollout(baseline, history, ids, cal)
    forecasts[name] = rollout(model, history, ids, cal)
    rows = []
    for label, pred in forecasts.items():
        result = score(sales, ids, cal, prices, pred, origin + 1, end, verbose=False)
        err = pred.astype(np.float64) - truth
        rows.append(dict(模型=label, WRMSSE=result["wrmsse"],
                         RMSE=np.sqrt(np.mean(err**2)), MAE=np.mean(np.abs(err))))
    return pd.DataFrame(rows).set_index("模型")


def _evaluate(model_path, sales_eval_path, width, start_day, end_day, verbose):
    import lightgbm as lgb

    ids, sales, cal, prices = load_evaluation(sales_eval_path)
    _check_window(start_day, end_day, sales.shape[1])
    model = lgb.Booster(model_file=str(model_path))
    if model.num_feature() != width:
        raise ValueError(f"期望 {width} 个特征，实际 {model.num_feature()} 个")
    pred = rollout(model, sales[:, :start_day - 1], ids, cal)
    return score(sales, ids, cal, prices, pred, start_day, end_day, verbose)


def test_simple_lgbm(model_path, sales_eval_path, start_day=1914, end_day=1941, verbose=True):
    """评估 11 特征基线。"""
    return _evaluate(model_path, sales_eval_path, 11, start_day, end_day, verbose)


def test_agg_lgbm(model_path, sales_eval_path, start_day=1914, end_day=1941, verbose=True):
    """评估 15 特征层级模型。"""
    return _evaluate(model_path, sales_eval_path, 15, start_day, end_day, verbose)
