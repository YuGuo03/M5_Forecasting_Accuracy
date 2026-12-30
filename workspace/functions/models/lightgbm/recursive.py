"""共享的递归预测和日历、层级扩展特征。"""

import numpy as np
import pandas as pd

from ...pre_process import FEATURE_NAMES, MIN_HISTORY_DAYS, build_features

AGG_NAMES = ["store_28", "dept_store_28", "cat_store_28", "share_in_dept"]
CALENDAR_NAMES = ["month", "day_of_month", "is_month_start_end"]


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


def _add_features(x, history, extra_calendar, codes):
    if extra_calendar is not None:
        return np.hstack([x, np.broadcast_to(extra_calendar, (len(x), len(CALENDAR_NAMES)))])
    if codes is not None:
        return np.hstack([x, agg_block(history, codes)])
    return x


def daily_features(day, history, ids, calendar, *, extra_calendar=None, codes=None):
    """用目标日前的销量构造当天输入，销量可以是实际值或递归预测值。"""
    base, _, _ = build_features(day, history, ids, calendar, with_label=False)
    return _add_features(base, history, extra_calendar, codes)


def training_matrix(sales, ids, calendar, width, end, days):
    """按天构建训练表，最后一个标签日为 end。"""
    start = end - days + 1
    if width not in (11, 14, 15) or days < 1 or start <= MIN_HISTORY_DAYS or end > sales.shape[1]:
        raise ValueError("递归训练特征或销量窗口无效")
    names = list(FEATURE_NAMES)
    if width == 14:
        names += CALENDAR_NAMES
    elif width == 15:
        names += AGG_NAMES
    dates = calendar_features(calendar, range(start, end + 1)) if width == 14 else None
    codes = group_codes(ids) if width == 15 else None
    n = len(ids)
    features = np.empty((n * days, width), dtype=np.float32)
    for i, day in enumerate(range(start, end + 1)):
        features[i*n:(i+1)*n] = daily_features(day, sales[:, :day-1], ids, calendar,
                                                extra_calendar=None if dates is None else dates[i], codes=codes)
    labels = sales[:, start-1:end].T.reshape(-1)
    return features, labels, names


def rollout(model, history, ids, calendar, horizon=28, *, rounds=None, num_threads=None):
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
    dates = calendar_features(calendar, range(origin + 1, origin + horizon + 1)) if width == 14 else None
    options = {} if num_threads is None else {"num_threads": num_threads}
    if rounds is not None:
        options["num_iteration"] = rounds
    for j in range(origin, origin + horizon):
        hist = known[:, :j]
        x = daily_features(j + 1, hist, ids, calendar,
                           extra_calendar=None if dates is None else dates[j-origin], codes=codes)
        known[:, j] = np.clip(model.predict(x, **options), 0, None)
    return known[:, origin:].T.copy()
