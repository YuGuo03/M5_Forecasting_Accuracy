"""训练和预测共享的 TCN 输入。"""

import numpy as np
import pandas as pd

HIST, FUT, N_CH = 365, 28, 42
SEQ = HIST + FUT


def build_tables(sales, ids, calendar):
    """预计算 TCN 需要的聚合矩阵、one-hot 与日历通道。"""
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


def make_batch(tables, pairs, *, mask_rate=0.0, rng=None, with_labels=True):
    """pairs: (B, 2) -> x (B,42,393), y (B,28), scale (B,)。

    训练时随机遮挡 mask_rate 比例的历史天（只作用于销量通道和 mask），
    让模型不只依赖"最近几天恰好卖了多少"这种对时间漂移敏感的信号。
    """
    i = pairs[:, 0]
    o = pairs[:, 1]
    B = len(i)

    x = np.zeros((B, N_CH, SEQ), dtype=np.float32)
    # 每一天的天序号（1-based）：历史 365 天 + 未来 28 天
    days = o[:, None] + np.arange(-HIST + 1, FUT + 1)[None, :]     # (B, 393)
    cols = days - 1                                                 # 0-based 列号
    hist_cols = cols[:, :HIST]                                      # (B, 365)

    # ---- 销量 + mask ----
    hist = tables["sales"][i[:, None], hist_cols]                             # (B, 365)
    scale = np.maximum(hist.mean(axis=1), 1.0)
    if mask_rate:
        drop = rng.random(hist.shape) < mask_rate          # True = 遮挡
        hist_in = hist * (~drop)
        x[:, 1, :HIST] = (~drop).astype(np.float32)
    else:
        hist_in = hist
        x[:, 1, :HIST] = 1.0
    x[:, 0, :HIST] = hist_in / scale[:, None]

    # ---- 日历（与州无关的部分一次性按天取）----
    ci = tables["cal_indep"][cols]                                            # (B, 393, 13)
    x[:, 2:9, :] = ci[..., 0:7].transpose(0, 2, 1)
    x[:, 10:14, :] = ci[..., 7:11].transpose(0, 2, 1)
    x[:, 14:16, :] = ci[..., 11:13].transpose(0, 2, 1)

    # ---- snap：按序列所在州 ----
    x[:, 9, :] = tables["snap"][tables["state_code"][i][:, None], cols]

    # ---- 静态身份：整段恒定 ----
    x[:, 16:26, :] = tables["store_oh"][i][:, :, None]
    x[:, 26:33, :] = tables["dept_oh"][i][:, :, None]
    x[:, 33:36, :] = tables["cat_oh"][i][:, :, None]

    # ---- 层级聚合：只填历史区，未来保持 0 ----
    s_agg = tables["store_daily"][tables["store_code"][i][:, None], hist_cols]
    d_agg = tables["dept_daily"][tables["ds_code"][i][:, None], hist_cols]
    c_agg = tables["cat_daily"][tables["cs_code"][i][:, None], hist_cols]
    x[:, 36, :HIST] = np.log1p(s_agg)
    x[:, 37, :HIST] = np.log1p(d_agg)
    x[:, 38, :HIST] = np.log1p(c_agg)
    x[:, 39, :HIST] = hist_in / (d_agg + 1.0)

    # ---- 季节编码 ----
    x[:, 40, :] = tables["sin_t"][cols]
    x[:, 41, :] = tables["cos_t"][cols]

    if not with_labels:
        return x, None, scale
    # ---- 标签 ----
    y = tables["sales"][i[:, None], o[:, None] + np.arange(0, FUT)[None, :]]   # 列 j 对应 d_{j+1}
    return x, y.astype(np.float32), scale
