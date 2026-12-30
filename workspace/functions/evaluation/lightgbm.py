"""LightGBM 递归模型的离线验证及保存模型评分。"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts import save_forecast
from ..models.lightgbm.recursive import rollout
from ..pre_process.loaders import load_evaluation
from .wrmsse import M5_HORIZON, _check_window, prepare_score, score


def compare_recursive(model, name, ids, sales, cal, prices, baseline_path=None, origin=1885, output_dir=None):
    """同一历史窗口比较 lag_7、可选的已保存基线和当前模型。"""
    end = origin + M5_HORIZON
    evaluate = prepare_score(sales, ids, cal, prices, origin + 1, end)
    history = sales[:, :origin]
    truth = sales[:, origin:end].T
    forecasts = {"lag_7": np.tile(history[:, -7:].T, (4, 1))}
    if baseline_path is not None and Path(baseline_path).is_file():
        import lightgbm as lgb

        baseline = lgb.Booster(model_file=str(baseline_path))
        forecasts["11 特征 · 180 天"] = rollout(baseline, history, ids, cal)
    forecasts[name] = rollout(model, history, ids, cal)
    rows = []
    for label, pred in forecasts.items():
        result = evaluate(pred)
        err = pred.astype(np.float64) - truth
        rmse, mae = float(np.sqrt(np.mean(err**2))), float(np.mean(np.abs(err)))
        rows.append(dict(模型=label, WRMSSE=result["wrmsse"], RMSE=rmse, MAE=mae))
        if output_dir is not None and label == name:
            save_forecast(output_dir, ids, pred, origin + 1, {**result, "rmse": rmse, "mae": mae})
    comparison = pd.DataFrame(rows).set_index("模型")
    if output_dir is not None:
        comparison.to_csv(Path(output_dir) / "validation_comparison.csv", encoding="utf-8-sig")
    return comparison


def evaluate_recursive(model_path, sales_eval_path, width, start_day=1914, end_day=1941, verbose=True):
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
    return evaluate_recursive(model_path, sales_eval_path, 11, start_day, end_day, verbose)


def test_agg_lgbm(model_path, sales_eval_path, start_day=1914, end_day=1941, verbose=True):
    """评估 15 特征层级模型。"""
    return evaluate_recursive(model_path, sales_eval_path, 15, start_day, end_day, verbose)
