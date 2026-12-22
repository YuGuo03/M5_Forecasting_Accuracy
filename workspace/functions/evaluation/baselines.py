"""朴素销量基线。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..pre_process.loaders import load_evaluation
from .wrmsse import M5_HORIZON, _check_window, score


def test_baseline(
    sales_eval_path: str | Path,
    start_day: int = 1914,
    end_day: int = 1941,
    verbose: bool = True,
) -> dict[str, float]:
    """计算几个**朴素基线**的 WRMSSE，用来和模型对比。

    与模型一样遵守严格口径：**特征只用预测起点（默认 d_1913）及之前的数据**，
    evaluation 文件里的答案只在最后评分时使用。

    包含的基线
    ----------
    ``last_value``
        把起点当天的值平铺 28 天（"什么都不变"）。
    ``mean_28``
        用起点之前 28 天的平均值平铺 28 天（"最近一个月的水平"）。
    ``lag_7``
        周内季节朴素：目标天 t 预测为 t-7 的值。t-7 超过起点时，
        用**自己已经给出的预测值**（即递归），所以它也是可交付的。
    ``zero``
        全 0 预测，作为"最差情况"的下界参考。

    Parameters
    ----------
    sales_eval_path : str | Path
        ``sales_train_evaluation.csv`` 的路径；同目录需有 calendar.csv、sell_prices.csv。
    start_day, end_day : int
        评估窗口，默认 1914–1941（public 窗口）。
    verbose : bool
        是否打印分数表。

    Returns
    -------
    dict[str, float]
        ``{基线名: WRMSSE}``，数值越小越好。
    """
    ids, sales, calendar, prices = load_evaluation(sales_eval_path)
    _check_window(start_day, end_day, sales.shape[1])
    horizon, n_series = M5_HORIZON, len(ids)
    origin = start_day - 1
    known = sales[:, :origin]                     # d_1 … d_origin，交卷时真正拥有的

    preds: dict[str, np.ndarray] = {}

    # ① 平铺起点当天的值
    preds["last_value"] = np.tile(known[:, -1].astype(np.float32), (horizon, 1))

    # ② 平铺最近 28 天的均值
    preds["mean_28"] = np.tile(
        known[:, -28:].mean(axis=1).astype(np.float32), (horizon, 1)
    )

    # ③ lag_7（周内季节朴素）：t-7 在历史内就用真实值，否则用自己之前的预测
    lag7 = np.empty((horizon, n_series), dtype=np.float32)
    for k, t in enumerate(range(start_day, end_day + 1)):
        j = t - 7                                  # 目标天往前 7 天的天序号
        if j <= origin:
            lag7[k] = sales[:, j - 1]
        else:
            lag7[k] = lag7[j - start_day]          # 已经预测过，直接复用
    preds["lag_7"] = lag7

    # ④ 全 0
    preds["zero"] = np.zeros((horizon, n_series), dtype=np.float32)

    scores: dict[str, float] = {}
    for name, p in preds.items():
        r = score(sales, ids, calendar, prices, p, start_day, end_day, verbose=False)
        scores[name] = r["wrmsse"]

    if verbose:
        print(f"基线评估  d_{start_day} … d_{end_day}（{horizon} 天，{n_series:,} 条序列）")
        print(f"销售额权重窗口 d_{start_day - M5_HORIZON} … d_{origin}")
        print(f"特征只用 d_≤{origin}，答案仅用于评分\n")
        print(f"{'基线':<14}{'WRMSSE':>10}")
        for name, value in scores.items():
            print(f"{name:<14}{value:>10.5f}")

    return scores
