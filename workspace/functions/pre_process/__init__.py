"""数据预处理与特征构造。

对外只暴露一组函数，调用方不需要知道内部实现细节：

- ``prepare_tables``：原始宽表 + 日历 → ``(ids, Y, cal)``
- ``build_features``：单个目标天 → 该天特征表
- ``build_dataset``：多个目标天 → 拼接后的训练/验证矩阵
- ``event_types_on``：某一天的事件类型集合
- ``FEATURE_NAMES``：特征列顺序（唯一来源）
"""

from .features import (
    EVENT_TYPES,
    FEATURE_NAMES,
    MIN_HISTORY_DAYS,
    SNAP_COLUMN,
    build_dataset,
    build_features,
    event_types_on,
    prepare_tables,
)

__all__ = [
    "EVENT_TYPES",
    "FEATURE_NAMES",
    "MIN_HISTORY_DAYS",
    "SNAP_COLUMN",
    "build_dataset",
    "build_features",
    "event_types_on",
    "prepare_tables",
]
