"""按项目的相对目录加载 M5 表格，保留商品门店的原始行序。"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import paths
from .features import prepare_tables


def load_calendar(data_dir=paths.DATA):
    # 直接读原始日历，不依赖另一台机器上的 pickle、Parquet 或 pandas 版本。
    cal = pd.read_csv(Path(data_dir) / "calendar.csv")
    return cal.assign(day=cal["d"].str[2:].astype(int))


def load_history():
    ids = pd.read_csv(paths.PROCESSED / "ids.csv")
    sales = np.load(paths.PROCESSED / "sales_wide.npy", mmap_mode="r")
    if len(ids) != len(sales):
        raise ValueError("ids.csv 与 sales_wide.npy 序列数不一致")
    return ids, sales, load_calendar()


def load_evaluation(sales_path):
    path = Path(sales_path)
    ids, sales, cal = prepare_tables(pd.read_csv(path), load_calendar(path.parent))
    return ids, sales, cal, pd.read_csv(path.parent / "sell_prices.csv")
