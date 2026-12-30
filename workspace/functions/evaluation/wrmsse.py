"""模型测试：用官方指标 WRMSSE 评估已保存的模型。

本模块只做"评分"，不训练、不产出提交文件。

WRMSSE（官方定义）回顾
----------------------
按 M5 Competitors' Guide 表 1 和 Accuracy 指标定义，在 28 天预测期上计算误差。
每层权重 1/12，层内按各序列在预测起点之前最后 28 个已观测日的销售额占比加权。
例如预测 d_1914…d_1941 时，销售额取 d_1886…d_1913，scale 用 d_1…d_1913。

    WRMSSE = Σ_level (1/12) · Σ_s w_s · sqrt( mean_h (y - ŷ)² / scale_s )

    scale_s = 聚合后历史序列上"昨天→今天"的均方误差（去掉前导零）

先按商品、门店和周价格计算底层销售额，再按层级求和。scale 在各层聚合销量上计算。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# 12 个层级（顺序与官方的层级编号一致）
# --------------------------------------------------------------------------- #
M5_HORIZON = 28
LEVELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("total", ()),
    ("total_state", ("state_id",)),
    ("total_store", ("store_id",)),
    ("cat", ("cat_id",)),
    ("dept", ("dept_id",)),
    ("cat_state", ("state_id", "cat_id")),
    ("dept_state", ("state_id", "dept_id")),
    ("cat_store", ("store_id", "cat_id")),
    ("dept_store", ("store_id", "dept_id")),
    ("item", ("item_id",)),
    ("item_state", ("state_id", "item_id")),
    ("item_store", ("store_id", "item_id")),
)


def _check_window(start_day: int, end_day: int, n_days: int) -> None:
    """天序号从 1 开始，历史至少要覆盖权重窗口，实际销量要覆盖预测期。"""
    if end_day - start_day + 1 != M5_HORIZON:
        raise ValueError(f"M5 预测窗口必须为 {M5_HORIZON} 天，收到 d_{start_day}…d_{end_day}")
    if start_day <= M5_HORIZON:
        raise ValueError(f"计算 M5 权重至少需要 {M5_HORIZON} 天历史销量")
    if end_day > n_days:
        raise ValueError(f"数据只有 {n_days} 天，无法评估到 d_{end_day}")


# --------------------------------------------------------------------------- #
# 聚合工具
# --------------------------------------------------------------------------- #
def _codes(ids: pd.DataFrame, keys: tuple[str, ...]) -> tuple[np.ndarray, int, pd.DataFrame]:
    """把底层序列映射到某一层级的组编号。

    Returns
    -------
    codes : ndarray[int32], shape (n_series,)
        每条底层序列属于第几组。
    n_groups : int
        该层级的序列数。
    groups : DataFrame
        组编号与组合键的对应表（便于排查）。
    """
    if not keys:                                  # 最顶层：全部聚成 1 条
        return np.zeros(len(ids), dtype=np.int32), 1, pd.DataFrame({"group": [0]})

    key_df = ids[list(keys)].astype(str).agg("|".join, axis=1)
    codes, uniques = pd.factorize(key_df, sort=True)
    groups = pd.DataFrame({"group": np.arange(len(uniques)), "key": uniques})
    return codes.astype(np.int32), len(uniques), groups


def _aggregate(mat: np.ndarray, codes: np.ndarray, n_groups: int, chunk: int = 200) -> np.ndarray:
    """按组把 (n_series, n_cols) 的矩阵聚合成 (n_groups, n_cols)。

    做法：按组号排序后，用 np.add.reduceat 一次累加。分块处理列，控制内存。
    """
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    starts = np.searchsorted(sorted_codes, np.arange(n_groups), side="left")

    out = np.empty((n_groups, mat.shape[1]), dtype=np.float64)
    for c0 in range(0, mat.shape[1], chunk):
        c1 = min(c0 + chunk, mat.shape[1])
        block = mat[order, c0:c1]
        out[:, c0:c1] = np.add.reduceat(block, starts, axis=0, dtype=np.float64)
    return out


def _naive_scale(agg: np.ndarray) -> np.ndarray:
    """每条聚合序列的 scale：历史上一阶差分的均方，去掉前导零。

    从首次非零销量的次日开始计算差分，保留此后的所有零销量日。
    """
    t = agg.shape[1]
    scale = np.zeros(len(agg), dtype=np.float64)
    # 分批计算，避免在 30,490 条底层序列上同时分配多个全尺寸数组。
    for i in range(0, len(agg), 1024):
        block = np.asarray(agg[i:i + 1024], dtype=np.float64)
        first = (block != 0).argmax(axis=1)
        count = t - 1 - first
        diff = np.diff(block, axis=1)
        np.square(diff, out=diff)
        valid = np.arange(t - 1) >= first[:, None]
        # 全零序列的差分和为 0，只有最后一天非零的序列没有有效差分。
        scale[i:i + len(block)] = diff.sum(axis=1, where=valid) / np.maximum(count, 1)
    return scale


# --------------------------------------------------------------------------- #
# 销售额权重
# --------------------------------------------------------------------------- #
def _window_revenue(
    sales: np.ndarray,
    ids: pd.DataFrame,
    cal: pd.DataFrame,
    prices: pd.DataFrame,
    start: int,
    end: int,
) -> np.ndarray:
    """历史窗口 [start, end] 内每条底层序列的销售额（销量 × 对应周售价）。"""
    days = list(range(start, end + 1))
    week_of_day = cal.set_index("day").loc[days, "wm_yr_wk"].to_numpy()

    win_sales = sales[:, start - 1:end].astype(np.float64)     # (n_series, H)
    price_map = prices.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"]

    revenue = np.zeros(len(ids), dtype=np.float64)
    for week in np.unique(week_of_day):
        cols = np.where(week_of_day == week)[0]
        week_sales = win_sales[:, cols].sum(axis=1)
        idx = pd.MultiIndex.from_arrays([
            ids["store_id"].astype(str).to_numpy(),
            ids["item_id"].astype(str).to_numpy(),
            np.full(len(ids), week, dtype=np.int64),
        ])
        price = price_map.reindex(idx).to_numpy(dtype=np.float64)
        sold = week_sales > 0
        if np.any(sold & (~np.isfinite(price) | (price <= 0))):
            raise ValueError(f"第 {week} 周有销量的商品缺少有效售价，无法计算 M5 权重")
        revenue[sold] += week_sales[sold] * price[sold]
    return revenue


def prepare_score(
    sales: np.ndarray,
    ids: pd.DataFrame,
    calendar: pd.DataFrame,
    prices: pd.DataFrame,
    start_day: int,
    end_day: int,
):
    """预计算一个窗口的历史尺度与权重，供不同模型或轮次复用。"""
    _check_window(start_day, end_day, sales.shape[1])
    horizon = end_day - start_day + 1
    n_series = len(ids)
    if sales.shape[0] != n_series:
        raise ValueError("销量与身份表维度不匹配")
    origin = start_day - 1
    history = sales[:, :origin]
    actual = sales[:, origin:end_day].astype(np.float64)
    weight_start = origin - M5_HORIZON + 1
    revenue = _window_revenue(history, ids, calendar, prices, weight_start, origin)
    if revenue.sum() <= 0:
        raise ValueError("过去 28 天总销售额为零，无法归一化 M5 权重")

    levels = []
    for name, keys in LEVELS:
        codes, n_groups, _ = _codes(ids, keys)
        scale = _naive_scale(_aggregate(history, codes, n_groups))
        agg_rev = np.bincount(codes, weights=revenue, minlength=n_groups)
        active = agg_rev > 0
        if np.any(active & ((scale <= 0) | ~np.isfinite(scale))):
            raise ValueError(f"{name} 层存在正权重但历史差分均方为零或无效的序列")
        levels.append((name, codes, n_groups, active, scale[active], agg_rev[active] / agg_rev.sum()))

    def evaluate(preds, verbose=False):
        preds = np.asarray(preds)
        if preds.shape != (horizon, n_series):
            raise ValueError(f"预测维度不匹配，预测应为 ({horizon}, {n_series})")
        if not np.isfinite(preds).all():
            raise ValueError("预测值包含 NaN 或无穷大")
        # 先聚合误差再平方等价于「分别聚合销量后相减」。
        error = actual - preds.T
        per_level = {}
        for name, codes, n_groups, active, scale, weights in levels:
            agg_error = _aggregate(error, codes, n_groups)[active]
            per_level[name] = float(weights @ np.sqrt(np.mean(agg_error**2, axis=1) / scale))
        total = sum(per_level.values()) / len(LEVELS)
        if verbose:
            print(f"评估窗口 d_{start_day} … d_{end_day}（{horizon} 天，{n_series:,} 条序列）")
            print(f"销售额权重窗口 d_{weight_start} … d_{origin}")
            print(f"{'WRMSSE':<16}{total:.5f}\n")
            print(f"{'层级':<16}{'分数':>10}")
            for name, value in per_level.items():
                print(f"{name:<16}{value:>10.5f}")
        return {"wrmsse": total, "per_level": per_level, "n_series": n_series}

    return evaluate


def score(sales, ids, calendar, prices, preds, start_day, end_day, verbose=True):
    """按 M5 定义对 (28, n_series) 预测评分。"""
    return prepare_score(sales, ids, calendar, prices, start_day, end_day)(preds, verbose)
