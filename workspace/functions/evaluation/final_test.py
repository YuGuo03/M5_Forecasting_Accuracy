"""从训练归档加载模型，预测 M5 最终排名窗口并将结果写回该归档。"""

from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..artifacts import save_forecast, write_json
from ..config import paths
from ..pre_process.loaders import load_calendar
from .wrmsse import M5_HORIZON, score

ORIGIN = 1941
FIRST = ORIGIN + 1
LAST = ORIGIN + M5_HORIZON
TRUTH_FILENAME = "sales_test_evaluation.csv"
ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
KEYS = ["store_id", "item_id"]
TARGETS = [f"d_{day}" for day in range(FIRST, LAST + 1)]
LEGACY_WEIGHTS = ("lgbm_direct_1913.txt", "lgbm_15feat.txt", "lgbm_14feat.txt",
                  "lgbm_11feat_365d.txt", "lgbm_v1.txt")


def resolve_model(source):
    """接受训练目录、其 config.json 或某个权重文件。"""
    source = Path(source).expanduser().absolute()
    if source.is_dir():
        run, selected = source, None
    elif source.is_file() and source.name == "config.json":
        run, selected = source.parent, None
    elif source.is_file() and source.suffix.lower() in (".txt", ".pt"):
        run, selected = source.parent, source
    else:
        raise FileNotFoundError(f"请输入训练目录、config.json 或模型权重：{source}")

    config_path = run / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if selected is None:
        for key in ("best_model", "model", "latest_model", "last_model"):
            if name := config.get(key):
                if not isinstance(name, str) or Path(name).name != name or "/" in name or "\\" in name:
                    raise ValueError(f"{key} 应是训练目录中的文件名")
                candidate = run / name
                if candidate.is_file():
                    selected = candidate
                    break
        if selected is None:
            names = ("best.pt", "latest.txt", "latest.pt", *LEGACY_WEIGHTS)
            selected = next((run / name for name in names if (run / name).is_file()), None)
        if selected is None:
            old_best = sorted(run.glob("tcn_*best*.pt"))
            if len(old_best) == 1:
                selected = old_best[0]
        if selected is None:
            raise FileNotFoundError(f"{run} 下没有可加载的模型权重")
    if selected.suffix.lower() not in (".txt", ".pt"):
        raise ValueError(f"不支持的模型格式：{selected.name}")
    return run, selected, config


def load_known_sales(path):
    """按列读取 d_1…d_1941；同一文件里的最终期标签也不进入模型输入。"""
    columns = [f"d_{d}" for d in range(1, ORIGIN + 1)]
    raw = pd.read_csv(path, usecols=ID_COLUMNS + columns, dtype=dict.fromkeys(columns, np.int16))
    ids = raw[ID_COLUMNS]
    if ids.duplicated(KEYS).any() or not ids["id"].is_unique:
        raise ValueError("销量表存在重复序列")
    return ids, raw[columns].to_numpy(copy=False)


def load_truth(path, ids):
    """按门店与商品对齐真值；也支持只带 id 和 d_* 的 CSV。"""
    columns = pd.read_csv(path, nrows=0).columns
    keys = KEYS if all(key in columns for key in KEYS) else ["id"]
    frame = pd.read_csv(path, usecols=keys + TARGETS, dtype={key: str for key in keys})

    def index(frame):
        values = frame[keys].astype(str)
        if keys == ["id"]:
            return pd.Index(values["id"].str.replace(r"_(evaluation|validation)$", "", regex=True))
        return pd.MultiIndex.from_frame(values)

    source, target = index(frame), index(ids)
    if not source.is_unique or not target.is_unique or len(source) != len(target):
        raise ValueError("最终期真实销量与历史销量的序列数量不一致或存在重复")
    frame.index = source
    actual = frame.reindex(target)[TARGETS].to_numpy(dtype=np.float64)
    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("最终期真实销量缺少序列、日期，或含无效值")
    return actual


def load_scoring_prices(data, calendar, origin):
    weeks = calendar.loc[calendar.day.between(origin - M5_HORIZON + 1, origin), "wm_yr_wk"].unique()
    return pd.concat([chunk.loc[chunk.wm_yr_wk.isin(weeks)]
                      for chunk in pd.read_csv(data / "sell_prices.csv", chunksize=500_000)], ignore_index=True)


def point_errors(pred, actual):
    """接收相同方向的预测和实际值，返回件数尺度的误差。"""
    error = pred.astype(np.float64) - actual
    return dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))))


def predict_saved(model_path, config, ids, history, cal, *, root, tcn_device, batch_size):
    if model_path.suffix.lower() == ".pt":
        from ..models.tcn.features import build_tables
        from .tcn import predict

        tables = build_tables(history, ids, cal)
        return predict(model_path, tables, ORIGIN, device=tcn_device, batch_size=batch_size)

    import lightgbm as lgb

    model = lgb.Booster(model_file=str(model_path))
    if config.get("features") is not None and config["features"] != model.feature_name():
        raise ValueError("模型特征列和同目录配置不一致")
    if model.num_feature() == 74:
        from ..models.lightgbm.direct import Panel, forecast

        if "config" not in config:
            raise ValueError("74 特征模型需要同目录的 config.json，以读取训练时的缩放设置")
        panel = Panel(root, ids=ids, sales=history)
        return forecast(model, panel.block(ORIGIN), config["config"])

    from ..models.lightgbm.recursive import rollout

    return rollout(model, history, ids, cal, horizon=M5_HORIZON,
                   num_threads=config.get("params", {}).get("num_threads"))


def _test_folder(run, model_path):
    slug = re.sub(r"[^\w.-]+", "_", model_path.stem)
    base = run / "final_test" / f"{slug}_{FIRST}_{LAST}"
    base.parent.mkdir(exist_ok=True)
    attempt = 1
    while True:
        out = base if attempt == 1 else base.with_name(f"{base.name}_{attempt}")
        try:
            out.mkdir()
            return out
        except FileExistsError:
            attempt += 1


def _training_end(config):
    if config.get("origin") is not None:
        return config["origin"]
    if config.get("train_origins"):
        return max(config["train_origins"]) + M5_HORIZON
    return None


def run_final_test(source, *, truth_path=None, root=paths.PROJECT_ROOT, tcn_device="cuda", batch_size=256):
    """用已保存权重预测 d_1942–d_1969；提供真实销量时附加离线评分。"""
    run, model_path, config = resolve_model(source)
    if batch_size < 1:
        raise ValueError("batch_size 应大于 0")
    training_end = _training_end(config)
    if training_end is not None and training_end > ORIGIN:
        raise ValueError("模型配置中的训练标签已进入最终测试窗口")
    if truth_path is not None and not Path(truth_path).is_file():
        raise FileNotFoundError(f"找不到最终期真实销量：{truth_path}")
    if model_path.suffix.lower() == ".pt" and tcn_device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("此 TCN 测试选择了 CUDA；请在 CUDA 环境运行，或显式选择 cpu 推理")

    root = Path(root).resolve()
    data = root / "data"
    history_path = data / paths.SALES_EVAL.name
    ids, history = load_known_sales(history_path)
    cal = load_calendar(data)
    pred = np.asarray(predict_saved(model_path, config, ids, history, cal, root=root,
                                    tcn_device=tcn_device, batch_size=batch_size))
    if pred.shape != (M5_HORIZON, len(ids)) or not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError("预测的形状或销量数值无效")

    result = None
    if truth_path is not None:
        actual = load_truth(truth_path, ids)
        sales = np.column_stack((history, actual))
        prices = load_scoring_prices(data, cal, ORIGIN)
        result = score(sales, ids, cal, prices, pred, FIRST, LAST, verbose=False)
        result.update(point_errors(pred, actual.T))

    out = _test_folder(run, model_path)
    pred_path = save_forecast(out, ids, pred, FIRST, result)
    meta = dict(model_file=model_path.name, config_file="config.json" if (run / "config.json").is_file() else None,
                training_run=str(run), known_sales=str(history_path), training_label_end=training_end,
                forecast_origin=ORIGIN, start_day=FIRST, end_day=LAST, series=len(ids),
                status="scored" if result is not None else "prediction_only", prediction_file=pred_path.name,
                truth_file=str(Path(truth_path).resolve()) if truth_path is not None else None,
                created_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    write_json(out / "test_run.json", meta)
    return out, result
