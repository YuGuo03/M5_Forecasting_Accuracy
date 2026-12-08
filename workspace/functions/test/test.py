"""模型测试：用官方指标 WRMSSE 评估已保存的模型。

本模块只做"评分"，不训练、不产出提交文件。

WRMSSE（官方定义）回顾
----------------------
对 12 个聚合层级各算 RMSSE，每层权重 1/12，层内按该层各序列在预测窗口内的
**销售额占比**加权：

    WRMSSE = Σ_level (1/12) · Σ_s w_s · sqrt( mean_h (y - ŷ)² / scale_s )

    scale_s = 聚合后历史序列上"昨天→今天"的均方误差（去掉前导零）

注意：这里的 scale 和 revenue 都是在**聚合后**的序列上算的，不是先算底层再平均。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:                      # 作为包的一部分被 import
    from ..pre_process import FEATURE_NAMES, build_features
except ImportError:       # 直接当脚本运行时
    from functions.pre_process import FEATURE_NAMES, build_features


# --------------------------------------------------------------------------- #
# 12 个层级（顺序与官方的层级编号一致）
# --------------------------------------------------------------------------- #
LEVELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("item_store", ("store_id", "item_id")),
    ("item_state", ("state_id", "item_id")),
    ("item", ("item_id",)),
    ("dept_store", ("store_id", "dept_id")),
    ("dept_state", ("state_id", "dept_id")),
    ("dept", ("dept_id",)),
    ("cat_store", ("store_id", "cat_id")),
    ("cat_state", ("state_id", "cat_id")),
    ("cat", ("cat_id",)),
    ("total_store", ("store_id",)),
    ("total_state", ("state_id",)),
    ("total", ()),
)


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

    out = np.zeros((n_groups, mat.shape[1]), dtype=np.float32)
    for c0 in range(0, mat.shape[1], chunk):
        c1 = min(c0 + chunk, mat.shape[1])
        block = mat[order, c0:c1].astype(np.float32)
        out[:, c0:c1] = np.add.reduceat(block, starts, axis=0)
    return out


def _naive_scale(agg: np.ndarray) -> np.ndarray:
    """每条聚合序列的 scale：历史上一阶差分的均方，去掉前导零。

    官方定义：scale = 1/(n-1) · Σ_{t≥首个非零} (Y_t - Y_{t-1})²
    """
    t = agg.shape[1]
    d2 = np.diff(agg, axis=1) ** 2                       # (n_groups, t-1)
    nz = agg != 0
    first = np.where(nz.any(axis=1), nz.argmax(axis=1), t)   # 首个非零位置
    count = (t - 1) - first                                   # 有效差分个数
    mask = np.arange(t - 1)[None, :] >= first[:, None]
    scale = (d2 * mask).sum(axis=1) / np.maximum(count, 1)
    return np.where(count > 0, scale, 0.0)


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
    """预测窗口 [start, end] 内每条底层序列的销售额（销量 × 周价格）。"""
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
        revenue += np.nan_to_num(week_sales * price)
    return revenue


# --------------------------------------------------------------------------- #
# 主函数
# --------------------------------------------------------------------------- #
def test_simple_lgbm(
    model_path: str | Path,
    sales_eval_path: str | Path,
    start_day: int = 1914,
    end_day: int = 1941,
    verbose: bool = True,
) -> dict:
    """评估一个**最朴素的 LightGBM** 的 WRMSSE 分数（严格模式）。

    默认在 **d_1914 … d_1941（public 窗口，28 天）** 上考试：
    答案取自 ``sales_train_evaluation.csv``，但**只用于最后评分**。

    "严格"指：

    - **特征只用 d_≤1913**：那是交卷时真正拥有的历史，答案绝不进入特征；
    - **递归推进**：模型是"预测下一天"的单步模型，所以从第 2 天起
      把上一步的预测值写回历史再预测下一天——这就是不做任何特殊处理时
      的真实交付方式，分数里包含递推误差；
    - 不注入预测值、不按 horizon 分组、不做层级协调。

    因此这个分数是"朴素方案的真实水平"，可以和更严谨的方案
    （起点锚定 / 28 个模型 / 注入预测值）直接对比。

    1. 和同口径的朴素基线（如 `lag_7`）对比，判断模型是否真的学到东西；
    2. 作为后续更严谨方案（起点锚定 / 28 个模型 / 注入预测值）的对照分。

    Parameters
    ----------
    model_path : str | Path
        LightGBM 模型文件（booster.save_model 保存的 .txt）。
    sales_eval_path : str | Path
        sales_train_evaluation.csv 的路径（提供 d_1…d_1941 的真实值）。
        同目录下应存在 calendar.csv 与 sell_prices.csv。
    start_day, end_day : int
        要评估的目标天闭区间，默认 **1914–1941**（public 窗口）。
        预测起点固定为 ``start_day - 1``（默认 d_1913），
        特征只取该起点及之前的数据。
    verbose : bool
        是否打印总分与各层级分数。

    Returns
    -------
    dict
        {"wrmsse": 总分, "per_level": {层级名: 分数}, "n_series": 序列数}
    """
    import lightgbm as lgb

    model_path = Path(model_path)
    sales_eval_path = Path(sales_eval_path)
    data_dir = sales_eval_path.parent
    horizon = end_day - start_day + 1
    if horizon <= 0:
        raise ValueError(f"窗口非法：{start_day} .. {end_day}")

    # ---------- 1) 读真实值 ----------
    df = pd.read_csv(sales_eval_path)
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ids = df[id_cols].reset_index(drop=True)
    d_cols = [c for c in df.columns if c.startswith("d_")]
    sales = df[d_cols].to_numpy(dtype=np.int16)
    n_series = len(ids)
    if end_day > sales.shape[1]:
        raise ValueError(f"数据只有 {sales.shape[1]} 天，无法评估到 d_{end_day}")

    calendar = pd.read_csv(data_dir / "calendar.csv")
    calendar = calendar.assign(day=calendar["d"].str.removeprefix("d_").astype(int))
    prices = pd.read_csv(data_dir / "sell_prices.csv")

    # ---------- 2) 严格预测：特征只用 d_≤origin，答案绝不进特征 ----------
    booster = lgb.Booster(model_file=str(model_path))
    origin = start_day - 1
    known = sales[:, :origin].astype(np.float32)       # 交卷时真正拥有的历史 d_1 … d_origin

    preds = np.empty((horizon, n_series), dtype=np.float32)
    for k, t in enumerate(range(start_day, end_day + 1)):
        # 特征只用 known（origin 及之前），不碰 target 窗口里的任何真实值
        X, _, _ = build_features(t, known, ids, calendar, with_label=False)
        p = np.clip(booster.predict(X), 0, None).astype(np.float32)
        preds[k] = p
        known = np.column_stack([known, p])            # 把预测值写回历史，供下一天使用

    return _score(
        sales=sales, ids=ids, calendar=calendar, prices=prices,
        preds=preds, start_day=start_day, end_day=end_day,
        verbose=verbose,
    )


def _score(
    sales: np.ndarray,
    ids: pd.DataFrame,
    calendar: pd.DataFrame,
    prices: pd.DataFrame,
    preds: np.ndarray,
    start_day: int,
    end_day: int,
    verbose: bool = True,
) -> dict:
    """核心评分：给定 (horizon, n_series) 的预测，算 WRMSSE。"""
    horizon = end_day - start_day + 1
    # 入参 preds 是 (H, n_series)，转成 (n_series, H) 以便按序列聚合
    preds = np.clip(preds.astype(np.float32).T, 0, None)
    actual = sales[:, start_day - 1:end_day].astype(np.float32)    # (n_series, H)
    history = sales[:, :start_day - 1].astype(np.float32)          # d_1 … d_{start-1}

    revenue = _window_revenue(sales, ids, calendar, prices, start_day, end_day)

    per_level: dict[str, float] = {}
    total = 0.0

    for name, keys in LEVELS:
        codes, n_groups, _ = _codes(ids, keys)

        # 聚合历史 / 真实值 / 预测值 / 销售额（全部按同一组编号聚合）
        agg_hist = _aggregate(history, codes, n_groups)            # (n_groups, n_hist)
        agg_actual = _aggregate(actual, codes, n_groups)           # (n_groups, H)
        agg_pred = _aggregate(preds, codes, n_groups)              # (n_groups, H)
        agg_rev = np.bincount(codes, weights=revenue, minlength=n_groups)

        scale = _naive_scale(agg_hist)                             # (n_groups,)

        # 分子：每个聚合序列在 H 天上的均方误差
        num = ((agg_actual - agg_pred) ** 2).mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rmsse = np.sqrt(num / scale)

        # scale 为 0 的序列（历史无波动）没有定义，权重通常也是 0，直接记 0
        rmsse = np.where((scale > 0) & np.isfinite(rmsse), rmsse, 0.0)

        # 层内权重：销售额占比
        w = agg_rev / agg_rev.sum() if agg_rev.sum() > 0 else np.zeros_like(agg_rev)
        level_score = float((w * rmsse).sum())

        per_level[name] = level_score
        total += level_score

    total /= len(LEVELS)                                        # 每层 1/12

    if verbose:
        print(f"评估窗口 d_{start_day} … d_{end_day}（{horizon} 天，{len(ids):,} 条序列）")
        print(f"{'WRMSSE':<16}{total:.5f}\n")
        print(f"{'层级':<16}{'分数':>10}")
        for name, score in per_level.items():
            print(f"{name:<16}{score:>10.5f}")

    return {"wrmsse": total, "per_level": per_level, "n_series": len(ids)}


# --------------------------------------------------------------------------- #
# 基线
# --------------------------------------------------------------------------- #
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
    sales_eval_path = Path(sales_eval_path)
    data_dir = sales_eval_path.parent
    horizon = end_day - start_day + 1
    if horizon <= 0:
        raise ValueError(f"窗口非法：{start_day} .. {end_day}")

    # ---------- 读数据（答案只在最后评分时用） ----------
    df = pd.read_csv(sales_eval_path)
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ids = df[id_cols].reset_index(drop=True)
    d_cols = [c for c in df.columns if c.startswith("d_")]
    sales = df[d_cols].to_numpy(dtype=np.int16)
    n_series = len(ids)
    if end_day > sales.shape[1]:
        raise ValueError(f"数据只有 {sales.shape[1]} 天，无法评估到 d_{end_day}")

    calendar = pd.read_csv(data_dir / "calendar.csv")
    calendar = calendar.assign(day=calendar["d"].str.removeprefix("d_").astype(int))
    prices = pd.read_csv(data_dir / "sell_prices.csv")

    origin = start_day - 1
    known = sales[:, :origin]                     # d_1 … d_origin，交卷时真正拥有的
    if known.shape[1] < 28:
        raise ValueError("起点之前的有效历史不足 28 天")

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
        r = _score(sales, ids, calendar, prices, p, start_day, end_day, verbose=False)
        scores[name] = r["wrmsse"]

    if verbose:
        print(f"基线评估  d_{start_day} … d_{end_day}（{horizon} 天，{n_series:,} 条序列）")
        print(f"特征只用 d_≤{origin}，答案仅用于评分\n")
        print(f"{'基线':<14}{'WRMSSE':>10}")
        for name, score in scores.items():
            print(f"{name:<14}{score:>10.5f}")

    return scores


# --------------------------------------------------------------------------- #
# 15 特征模型（基础 11 + 层级聚合 4）的测试
# --------------------------------------------------------------------------- #
def _agg_block(ids: pd.DataFrame, hist: np.ndarray) -> np.ndarray:
    """按 (store) / (store,dept) / (store,cat) 三层聚合，返回 4 列特征。

    必须与 try_lightgbm.ipynb 里构造训练特征时的口径**完全一致**，
    否则模型看到的输入分布会变。

    Parameters
    ----------
    ids : DataFrame
        序列身份表（顺序与 hist 的行一致）。
    hist : ndarray, shape (n_series, n_days)
        历史销量矩阵，最后 28 列就是"目标天之前 28 天"。

    Returns
    -------
    ndarray, shape (n_series, 4)
        [store_28, dept_store_28, cat_store_28, share_in_dept]
    """
    store_code = pd.factorize(ids["store_id"].astype(str), sort=True)[0]
    ds_code = pd.factorize(ids["store_id"].astype(str) + "|" + ids["dept_id"].astype(str), sort=True)[0]
    cs_code = pd.factorize(ids["store_id"].astype(str) + "|" + ids["cat_id"].astype(str), sort=True)[0]

    s28 = hist[:, -28:].sum(axis=1).astype(np.float64)
    store_sum = np.bincount(store_code, weights=s28, minlength=store_code.max() + 1)
    dept_sum = np.bincount(ds_code, weights=s28, minlength=ds_code.max() + 1)
    cat_sum = np.bincount(cs_code, weights=s28, minlength=cs_code.max() + 1)

    store_f = store_sum[store_code]
    dept_f = dept_sum[ds_code]
    cat_f = cat_sum[cs_code]
    share = s28 / np.maximum(dept_f, 1e-6)
    return np.column_stack([store_f, dept_f, cat_f, share]).astype(np.float32)


def test_agg_lgbm(
    model_path: str | Path,
    sales_eval_path: str | Path,
    start_day: int = 1914,
    end_day: int = 1941,
    verbose: bool = True,
) -> dict:
    """评估 **15 特征 LightGBM**（基础 11 + 层级聚合 4）的官方 WRMSSE。

    严格口径，与 ``test_simple_lgbm`` 同一套逻辑：

    - 特征只用预测起点（默认 d_1913）及之前的数据；答案只用于最后评分；
    - 因为模型是单步模型，多步预测靠递归推进（预测值写回历史）；
    - 递归过程中层级聚合特征同样只用 ``known``，与训练时口径一致。

    Parameters
    ----------
    model_path : str | Path
        15 特征模型文件（``lgbm_15feat.txt``）。
    sales_eval_path : str | Path
        ``sales_train_evaluation.csv`` 路径；同目录需有 calendar.csv、sell_prices.csv。
    start_day, end_day : int
        评估窗口，默认 1914–1941（public）。

    Returns
    -------
    dict
        ``{"wrmsse": 总分, "per_level": {...}, "n_series": 30490}``
    """
    import lightgbm as lgb

    model_path = Path(model_path)
    sales_eval_path = Path(sales_eval_path)
    data_dir = sales_eval_path.parent
    horizon = end_day - start_day + 1
    if horizon <= 0:
        raise ValueError(f"窗口非法：{start_day} .. {end_day}")

    df = pd.read_csv(sales_eval_path)
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ids = df[id_cols].reset_index(drop=True)
    d_cols = [c for c in df.columns if c.startswith("d_")]
    sales = df[d_cols].to_numpy(dtype=np.int16)
    n_series = len(ids)
    if end_day > sales.shape[1]:
        raise ValueError(f"数据只有 {sales.shape[1]} 天，无法评估到 d_{end_day}")

    calendar = pd.read_csv(data_dir / "calendar.csv")
    calendar = calendar.assign(day=calendar["d"].str.removeprefix("d_").astype(int))
    prices = pd.read_csv(data_dir / "sell_prices.csv")

    booster = lgb.Booster(model_file=str(model_path))
    origin = start_day - 1
    known = sales[:, :origin].astype(np.float32)          # 交卷时真正拥有的历史

    preds = np.empty((horizon, n_series), dtype=np.float32)
    for k, t in enumerate(range(start_day, end_day + 1)):
        base, _, _ = build_features(t, known, ids, calendar, with_label=False)
        X = np.hstack([base, _agg_block(ids, known)]).astype(np.float32)
        p = np.clip(booster.predict(X), 0, None).astype(np.float32)
        preds[k] = p
        known = np.column_stack([known, p])               # 预测值写回

    return _score(
        sales=sales, ids=ids, calendar=calendar, prices=prices,
        preds=preds, start_day=start_day, end_day=end_day,
        verbose=verbose,
    )



# --------------------------------------------------------------------------- #
# TCN（42 通道 × 393 步）的测试
# --------------------------------------------------------------------------- #
HIST_TCN, FUT_TCN = 365, 28
N_CH_TCN = 42
HIDDEN_TCN = 64
DILATIONS_TCN = (1, 2, 4, 8, 16, 32, 64, 128)


def _build_tcn_tables(sales, ids, calendar):
    """预计算 TCN 需要的聚合矩阵、one-hot 与日历通道（与 try_TCN.ipynb 一致）。"""
    N, T = sales.shape

    store_code = pd.factorize(ids["store_id"].astype(str), sort=True)[0]
    dept_code = pd.factorize(ids["dept_id"].astype(str), sort=True)[0]
    cat_code = pd.factorize(ids["cat_id"].astype(str), sort=True)[0]
    state_code = pd.factorize(ids["state_id"].astype(str), sort=True)[0]
    ds_code = pd.factorize(ids["store_id"].astype(str) + "|" + ids["dept_id"].astype(str), sort=True)[0]
    cs_code = pd.factorize(ids["store_id"].astype(str) + "|" + ids["cat_id"].astype(str), sort=True)[0]

    def group_daily(mat, codes, k, chunk=200):
        order = np.argsort(codes, kind="stable")
        starts = np.searchsorted(codes[order], np.arange(k))
        out = np.zeros((k, T), dtype=np.float32)
        for c0 in range(0, T, chunk):
            c1 = min(c0 + chunk, T)
            out[:, c0:c1] = np.add.reduceat(mat[order, c0:c1].astype(np.float32), starts, axis=0)
        return out

    def one_hot(codes, k):
        m = np.zeros((len(codes), k), dtype=np.float32)
        m[np.arange(len(codes)), codes] = 1.0
        return m

    store_daily = group_daily(sales, store_code, store_code.max() + 1)
    dept_daily = group_daily(sales, ds_code, ds_code.max() + 1)
    cat_daily = group_daily(sales, cs_code, cs_code.max() + 1)

    cal = calendar.sort_values("day").reset_index(drop=True)
    D = len(cal)

    wday_oh = np.zeros((D, 7), dtype=np.float32)
    wday_oh[np.arange(D), cal["wday"].to_numpy() - 1] = 1.0

    snap = cal[["snap_CA", "snap_TX", "snap_WI"]].to_numpy(np.float32).T

    EVENT = {"Sporting": 0, "Cultural": 1, "National": 2, "Religious": 3}
    ev = np.zeros((D, 4), dtype=np.float32)
    for col in ["event_type_1", "event_type_2"]:
        for name, j in EVENT.items():
            ev[cal[col].eq(name).to_numpy(), j] = 1.0

    has = (ev.sum(axis=1) > 0).astype(np.float32)
    prev = np.r_[0.0, has[:-1]]
    nxt = np.r_[has[1:], 0.0]

    doy = pd.to_datetime(cal["date"]).dt.dayofyear.to_numpy()
    sin_t = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    cos_t = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)

    cal_indep = np.concatenate([wday_oh, ev, prev[:, None], nxt[:, None]], axis=1).astype(np.float32)

    return {
        "sales": sales.astype(np.float32),
        "store_code": store_code, "dept_code": dept_code, "cat_code": cat_code,
        "state_code": state_code, "ds_code": ds_code, "cs_code": cs_code,
        "store_daily": store_daily, "dept_daily": dept_daily, "cat_daily": cat_daily,
        "store_oh": one_hot(store_code, store_code.max() + 1),
        "dept_oh": one_hot(dept_code, dept_code.max() + 1),
        "cat_oh": one_hot(cat_code, cat_code.max() + 1),
        "cal_indep": cal_indep, "snap": snap, "sin_t": sin_t, "cos_t": cos_t,
    }


def _tcn_batch(tb, origin, idx):
    """构造某一起点下、给定序列子集的 (B, 42, 393) 张量，以及未来 28 天标签。"""
    seq = HIST_TCN + FUT_TCN
    days = np.arange(origin - HIST_TCN + 1, origin + FUT_TCN + 1)   # 1-based 天序号
    cols = days - 1
    hcols = cols[:HIST_TCN]

    hist = tb["sales"][idx[:, None], hcols]                          # (B, 365)
    scale = np.maximum(hist.mean(axis=1), 1.0)

    x = np.zeros((len(idx), N_CH_TCN, seq), dtype=np.float32)
    x[:, 0, :HIST_TCN] = hist / scale[:, None]
    x[:, 1, :HIST_TCN] = 1.0

    ci = tb["cal_indep"][cols]                                       # (393, 13)
    x[:, 2:9, :] = ci[None, :, 0:7].transpose(0, 2, 1)
    x[:, 10:14, :] = ci[None, :, 7:11].transpose(0, 2, 1)
    x[:, 14:16, :] = ci[None, :, 11:13].transpose(0, 2, 1)
    x[:, 9, :] = tb["snap"][tb["state_code"][idx][:, None], cols]

    x[:, 16:26, :] = tb["store_oh"][idx][:, :, None]
    x[:, 26:33, :] = tb["dept_oh"][idx][:, :, None]
    x[:, 33:36, :] = tb["cat_oh"][idx][:, :, None]

    s_agg = tb["store_daily"][tb["store_code"][idx][:, None], hcols]
    d_agg = tb["dept_daily"][tb["ds_code"][idx][:, None], hcols]
    c_agg = tb["cat_daily"][tb["cs_code"][idx][:, None], hcols]
    x[:, 36, :HIST_TCN] = np.log1p(s_agg)
    x[:, 37, :HIST_TCN] = np.log1p(d_agg)
    x[:, 38, :HIST_TCN] = np.log1p(c_agg)
    x[:, 39, :HIST_TCN] = hist / (d_agg + 1.0)

    x[:, 40, :] = tb["sin_t"][cols]
    x[:, 41, :] = tb["cos_t"][cols]

    y = tb["sales"][idx[:, None], origin + np.arange(0, FUT_TCN)[None, :]]
    return x, y.astype(np.float32), scale


def _make_tcn_class():
    """在函数内定义网络，避免 torch 成为模块级依赖（不装 torch 也能 import 本文件）。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CausalConv(nn.Module):
        def __init__(self, cin, cout, kernel=3, dilation=1):
            super().__init__()
            self.pad = (kernel - 1) * dilation
            self.conv = nn.Conv1d(cin, cout, kernel, dilation=dilation)

        def forward(self, x):
            return self.conv(F.pad(x, (self.pad, 0)))

    class ResBlock(nn.Module):
        def __init__(self, cin, cout, dilation, kernel=3, dropout=0.1):
            super().__init__()
            self.conv1 = CausalConv(cin, cout, kernel, dilation)
            self.conv2 = CausalConv(cout, cout, kernel, dilation)
            self.norm1 = nn.BatchNorm1d(cout)
            self.norm2 = nn.BatchNorm1d(cout)
            self.drop = nn.Dropout(dropout)
            self.proj = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

        def forward(self, x):
            h = self.drop(F.gelu(self.norm1(self.conv1(x))))
            h = self.drop(F.gelu(self.norm2(self.conv2(h))))
            return F.gelu(h + self.proj(x))

    class TCN(nn.Module):
        def __init__(self, n_ch=N_CH_TCN, hidden=HIDDEN_TCN, dilations=DILATIONS_TCN):
            super().__init__()
            self.blocks = nn.ModuleList()
            cin = n_ch
            for d in dilations:
                self.blocks.append(ResBlock(cin, hidden, d))
                cin = hidden
            self.head = nn.Conv1d(hidden, 1, 1)

        def forward(self, x, scale):
            for b in self.blocks:
                x = b(x)
            out = self.head(x[:, :, -FUT_TCN:]).squeeze(1)
            return F.softplus(out) * scale[:, None]

    return TCN


def test_tcn(
    model_path: str | Path,
    sales_eval_path: str | Path,
    start_day: int = 1914,
    end_day: int = 1941,
    device: str | None = None,
    batch_size: int = 4096,
    verbose: bool = True,
) -> dict:
    """评估 TCN（42 通道 × 393 步）的官方 WRMSSE。

    严格口径：输入窗口只到预测起点（默认 d_1913），答案只用于评分。
    TCN 直接输出 28 天，**不需要递归**。

    Parameters
    ----------
    model_path : str | Path
        ``torch.save(model.state_dict())`` 保存的权重。
    sales_eval_path : str | Path
        ``sales_train_evaluation.csv`` 路径；同目录需有 calendar.csv、sell_prices.csv。
    start_day, end_day : int
        评估窗口，默认 1914–1941；长度必须为 28（模型固定输出 28 天）。
    device : str | None
        "cuda" / "cpu"，默认自动选择。

    Returns
    -------
    dict
        ``{"wrmsse": ..., "per_level": {...}, "n_series": 30490}``
    """
    import torch

    model_path = Path(model_path)
    sales_eval_path = Path(sales_eval_path)
    data_dir = sales_eval_path.parent
    horizon = end_day - start_day + 1
    if horizon != FUT_TCN:
        raise ValueError(f"TCN 固定输出 {FUT_TCN} 天，当前窗口是 {horizon} 天")

    df = pd.read_csv(sales_eval_path)
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ids = df[id_cols].reset_index(drop=True)
    d_cols = [c for c in df.columns if c.startswith("d_")]
    sales = df[d_cols].to_numpy(dtype=np.int16)
    n_series = len(ids)

    calendar = pd.read_csv(data_dir / "calendar.csv")
    calendar = calendar.assign(day=calendar["d"].str.removeprefix("d_").astype(int))
    prices = pd.read_csv(data_dir / "sell_prices.csv")

    origin = start_day - 1
    if origin - HIST_TCN + 1 < 1:
        raise ValueError(f"起点 d_{origin} 之前没有完整的 {HIST_TCN} 天历史")

    tb = _build_tcn_tables(sales, ids, calendar)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    TCN = _make_tcn_class()
    model = TCN().to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device))
    model.eval()

    preds = np.empty((n_series, FUT_TCN), dtype=np.float32)
    with torch.no_grad():
        for k in range(0, n_series, batch_size):
            idx = np.arange(k, min(k + batch_size, n_series))
            x, _, scale = _tcn_batch(tb, origin, idx)
            mu = model(torch.from_numpy(x).to(device), torch.from_numpy(scale).to(device))
            preds[k:k + len(idx)] = mu.cpu().numpy()

    preds = np.clip(preds, 0, None)
    return _score(sales, ids, calendar, prices, preds.T, start_day, end_day, verbose=verbose)
