"""共享的递归预测和日历、层级扩展特征。"""

import numpy as np
import pandas as pd

from ...pre_process import build_features

AGG_NAMES = ["store_28", "dept_store_28", "cat_store_28", "share_in_dept"]


def calendar_features(cal, days):
    """按目标天返回 (len(days), 3)：month / day_of_month / is_month_start_end。"""
    sub = cal.set_index("day").loc[list(days)]
    dates = pd.to_datetime(sub["date"])
    dom = dates.dt.day.to_numpy()                  # 当月第几天
    dim = dates.dt.days_in_month.to_numpy()        # 当月总天数
    month = dates.dt.month.to_numpy().astype(np.float32)
    is_edge = ((dom <= 3) | (dom >= dim - 2)).astype(np.float32)   # 月初3天 / 月末3天
    return np.column_stack([month, dom.astype(np.float32), is_edge])


def group_codes(ids):
    """按门店、门店部门、门店品类分组。每次训练或预测只编码一次。"""
    store = ids["store_id"].astype(str)
    keys = [store, store + "|" + ids["dept_id"].astype(str), store + "|" + ids["cat_id"].astype(str)]
    return tuple(pd.factorize(key, sort=True)[0] for key in keys)


def agg_block(hist, codes):
    """使用目标日之前最近 28 天计算 4 个层级特征。"""
    store_code, ds_code, cs_code = codes
    s28 = hist[:, -28:].sum(axis=1).astype(np.float64)
    store_sum = np.bincount(store_code, weights=s28, minlength=store_code.max() + 1)
    dept_sum = np.bincount(ds_code, weights=s28, minlength=ds_code.max() + 1)
    cat_sum = np.bincount(cs_code, weights=s28, minlength=cs_code.max() + 1)

    store_f = store_sum[store_code]
    dept_f = dept_sum[ds_code]
    cat_f = cat_sum[cs_code]
    share = s28 / np.maximum(dept_f, 1e-6)
    return np.column_stack([store_f, dept_f, cat_f, share]).astype(np.float32)


def rollout(model, history, ids, calendar, horizon=28):
    """已知历史宽度即起点。根据模型列数选择 11、14 或 15 特征，按天写回。"""
    n = len(ids)
    origin = history.shape[1]
    # 原销量宽表和逐日 column_stack 均按列连续，维持滚动均值的浮点累加顺序。
    known = np.empty((n, origin + horizon), dtype=np.float32, order="F")
    known[:, :origin] = history
    width = model.num_feature()
    if width not in (11, 14, 15):
        raise ValueError(f"递归模型不支持 {width} 个特征")
    codes = group_codes(ids) if width == 15 else None
    for j in range(origin, origin + horizon):
        hist = known[:, :j]
        x, _, _ = build_features(j + 1, hist, ids, calendar, with_label=False)
        if width == 14:
            x = np.hstack([x, np.repeat(calendar_features(calendar, [j+1]), n, axis=0)])
        elif width == 15:
            x = np.hstack([x, agg_block(hist, codes)])
        known[:, j] = np.clip(model.predict(x), 0, None)
    return known[:, origin:].T.copy()
