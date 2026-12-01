"""特征构造：把宽表销量 + 日历，变成「序列 × 目标天」的样本表。

设计原则
--------
1. 预测第 t 天，只能使用 ``d_1 … d_{t-1}`` 的**销量**；
   日历信息（星期、SNAP、事件）属于"当天已知"，可以直接使用。
2. ``build_features`` 只负责一个目标天，批量由 ``build_dataset`` 负责，
   这样单天逻辑可以单独验证（拿一条序列和原始 CSV 手工对数）。
3. 特征列顺序只在 ``FEATURE_NAMES`` 定义一次，其余地方都引用它。
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

# 事件类型固定为 4 类（已在 calendar 数据体检中验证）
EVENT_TYPES: tuple[str, ...] = ("Sporting", "Cultural", "National", "Religious")

#: 特征列顺序；``build_features`` 返回的 X 与之一一对应
FEATURE_NAMES: tuple[str, ...] = (
    "lag_7", "lag_28", "roll_28",                                    # 销量类
    "wday", "snap",                                                   # 日历类
    "ev_sporting", "ev_cultural", "ev_national", "ev_religious",       # 当天事件类型
    "ev_prev_1d", "ev_next_1d",                                        # 相邻日是否有事件
)

#: 州 → SNAP 列名
SNAP_COLUMN: dict[str, str] = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}

#: 构造特征所需的最少历史天数（lag_28 / roll_28 决定的硬约束）
MIN_HISTORY_DAYS = 28


# --------------------------------------------------------------------------- #
# 前置：把原始宽表拆成三件东西
# --------------------------------------------------------------------------- #
def prepare_tables(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """把原始销量宽表和日历拆成 ``(ids, Y, cal)``。

    Parameters
    ----------
    sales_df : DataFrame
        ``sales_train_validation.csv`` 读入的宽表（含 id 列与 ``d_1…d_T`` 列）。
    calendar_df : DataFrame
        ``calendar.csv`` 读入的日历。

    Returns
    -------
    ids : DataFrame, shape (n_series, 6)
        序列身份表，顺序与 ``Y`` 的行一致。
    Y : ndarray, shape (n_series, n_days)
        销量矩阵；约定 ``Y[:, j]`` 对应 ``d_{j+1}``。
    cal : DataFrame
        日历，额外补充整数列 ``day``（由 ``d_1`` 解析而来），便于按天索引。
    """
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ids = sales_df[id_cols].reset_index(drop=True)

    d_cols = [c for c in sales_df.columns if c.startswith("d_")]
    Y = sales_df[d_cols].to_numpy(dtype=np.int16)

    cal = calendar_df.copy()
    if "day" not in cal.columns:
        cal = cal.assign(day=cal["d"].str.removeprefix("d_").astype(int))

    return ids, Y, cal


# --------------------------------------------------------------------------- #
# 日历类信息
# --------------------------------------------------------------------------- #
def event_types_on(cal: pd.DataFrame, day: int) -> set[str]:
    """取某一天的事件类型集合（一天最多两个事件，空值过滤）。

    超出日历范围（例如 ``target_d + 1 = 1970``）时返回空集合。
    """
    row = cal.loc[cal["day"] == day]
    if row.empty:
        return set()
    r = row.iloc[0]
    return {t for t in (r["event_type_1"], r["event_type_2"]) if pd.notna(t)}


# --------------------------------------------------------------------------- #
# 单天样本
# --------------------------------------------------------------------------- #
def build_features(
    target_d: int,
    Y: np.ndarray,
    ids: pd.DataFrame,
    cal: pd.DataFrame,
    with_label: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """构造 ``target_d`` 这一天的样本表（每条序列一行）。

    Parameters
    ----------
    target_d : int
        目标天序号（1-based）。``target_d=1886`` 表示要预测 ``d_1886``。
    Y : ndarray, shape (n_series, n_days)
        销量宽矩阵；约定 ``Y[:, j]`` 是 ``d_{j+1}``。
    ids : DataFrame
        序列身份表，至少需要 ``state_id`` 列（用于按州取 SNAP）。
    cal : DataFrame
        日历，需要 ``day`` / ``wday`` / ``snap_CA|TX|WI`` / ``event_type_1|2``。
    with_label : bool, default True
        是否返回标签 ``y``。训练 / 验证用 True，真正预测时用 False。

    Returns
    -------
    X : ndarray, shape (n_series, 11), float32
        特征矩阵，列顺序与 ``FEATURE_NAMES`` 一致。
    y : ndarray | None, shape (n_series,)
        ``target_d`` 当天的真实销量；``with_label=False`` 时为 None。
    feature_names : list[str]
        特征名列表。
    """
    col = target_d - 1  # 天序号 -> Y 的列号（差 1）
    if col < MIN_HISTORY_DAYS:
        raise ValueError(
            f"target_d={target_d} 太小：lag_28 / roll_28 至少需要 {MIN_HISTORY_DAYS} 天历史"
        )

    # ---- 1) 销量类特征：只取目标天之前的数据 ----
    lag_7 = Y[:, col - 7].astype(np.float32)                        # d_{t-7}
    lag_28 = Y[:, col - 28].astype(np.float32)                      # d_{t-28}
    roll_28 = Y[:, col - 28:col].mean(axis=1).astype(np.float32)    # d_{t-28} … d_{t-1}

    # ---- 2) 日历类特征：取 target_d 那一行，再广播到所有序列 ----
    row = cal.loc[cal["day"] == target_d].iloc[0]
    wday = np.full(len(ids), row["wday"], dtype=np.float32)

    snap_by_state = {state: row[c] for state, c in SNAP_COLUMN.items()}
    snap = ids["state_id"].map(snap_by_state).to_numpy(dtype=np.float32)

    # ---- 3) 事件类特征：4 个类型列已能表达"有没有事件"，不再单独放 has_event ----
    today = event_types_on(cal, target_d)
    day_values = [
        float("Sporting" in today),
        float("Cultural" in today),
        float("National" in today),
        float("Religious" in today),
        float(bool(event_types_on(cal, target_d - 1))),   # 昨天有事件（节后回落）
        float(bool(event_types_on(cal, target_d + 1))),   # 明天有事件（节前囤货）
    ]
    day_block = np.tile(np.array(day_values, dtype=np.float32), (len(ids), 1))

    # ---- 4) 按固定顺序拼成矩阵 ----
    X = np.column_stack([lag_7, lag_28, roll_28, wday, snap, day_block])

    # ---- 5) 标签：目标天当天的真实销量 ----
    y = Y[:, col].astype(np.int16) if with_label else None

    return X, y, list(FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# 多天批量
# --------------------------------------------------------------------------- #
def build_dataset(
    target_days: Iterable[int],
    Y: np.ndarray,
    ids: pd.DataFrame,
    cal: pd.DataFrame,
    with_label: bool = True,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """对多个目标天分别构造样本，并按天顺序竖向拼接。

    行顺序固定为：先 ``target_days`` 的第一个天（30,490 行），再第二个天……
    这样后续还原成 ``(天数, 序列数)`` 时不会错位。

    Returns
    -------
    X : ndarray, shape (n_days * n_series, 11), float32
    y : ndarray | None, shape (n_days * n_series,)
    feature_names : list[str]
    """
    days = list(target_days)
    if not days:
        raise ValueError("target_days 不能为空")

    n_series = len(ids)
    X = np.empty((len(days) * n_series, len(FEATURE_NAMES)), dtype=np.float32)
    y = np.empty(len(days) * n_series, dtype=np.int16) if with_label else None

    for k, t in enumerate(days):
        X_t, y_t, names = build_features(t, Y, ids, cal, with_label=with_label)
        sl = slice(k * n_series, (k + 1) * n_series)
        X[sl] = X_t
        if with_label:
            y[sl] = y_t
        if verbose and ((k + 1) % 20 == 0 or k == len(days) - 1):
            print(f"  {k + 1}/{len(days)} 天完成")

    return X, y, names
