"""训练和评估共用的日志、指标及预测导出。"""

import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd


def write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_log(path, row):
    path = Path(path)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def lightgbm_logger(path, *, phase, origin, model):
    """每轮将 LightGBM 监控指标追加到 CSV，不依赖 notebook 的 stdout。"""
    started = monotonic()

    def callback(env):
        seconds = round(monotonic() - started, 4)
        for dataset, metric, value, *_ in env.evaluation_result_list or ():
            append_log(path, dict(phase=phase, origin=origin, model=model, iteration=env.iteration + 1,
                                  dataset=dataset, metric=metric, value=float(value), elapsed_seconds=seconds))

    callback.order = 25
    return callback


def save_forecast(output_dir, ids, predictions, start_day, result=None, *, label=None):
    """CSV 每行一个商品门店，保留原 ID 行序；每个 d_* 列对应一天的预测销量。"""
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or not predictions.shape[0] or predictions.shape[1] != len(ids):
        raise ValueError("预测必须是 (预测天数, 序列数) 的非空矩阵，与 ID 行数一致")
    if not np.isfinite(predictions).all():
        raise ValueError("预测包含非有限值")
    end_day = start_day + predictions.shape[0] - 1
    output_dir = Path(output_dir)
    suffix = f"{label + '_' if label else ''}{start_day}_{end_day}"
    frame = pd.DataFrame(predictions.T, columns=[f"d_{d}" for d in range(start_day, end_day + 1)])
    frame.insert(0, "id", ids["id"].to_numpy())
    path = output_dir / f"pred_{suffix}.csv"
    frame.to_csv(path, index=False)
    if result is not None:
        write_json(output_dir / f"scores_{suffix}.json", {**result, "start_day": start_day, "end_day": end_day})
    return path
