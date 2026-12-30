"""对齐已有预测，比较分层差距、销量偏差和不同预测周的表现。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..artifacts import write_json
from ..config import paths
from ..pre_process.loaders import load_calendar
from .final_test import ORIGIN, TRUTH_FILENAME, load_known_sales, load_scoring_prices, load_truth, point_errors
from .wrmsse import LEVELS, M5_HORIZON, _aggregate, _codes, prepare_score


def read_prediction(path, ids, origin):
    days = [f"d_{d}" for d in range(origin + 1, origin + M5_HORIZON + 1)]
    frame = pd.read_csv(path, dtype={"id": str})
    expected_ids = pd.Index(ids["id"].astype(str))
    if list(frame) != ["id", *days] or not frame["id"].is_unique:
        raise ValueError(f"预测表列名错误或商品门店重复：{path}")
    if not frame["id"].isin(expected_ids).all() or len(frame) != len(expected_ids):
        raise ValueError(f"预测表的商品门店与实际销量不一致：{path}")
    values = frame.set_index("id").loc[expected_ids, days].to_numpy(dtype=np.float64).T
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"预测表含无效销量：{path}")
    return values


def load_archived_prediction(run, ids, origin, *, final):
    run = Path(run)
    metadata = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    folder = run / metadata["final_test"] if final else run
    suffix = f"{origin + 1}_{origin + M5_HORIZON}"
    pred = read_prediction(folder / f"pred_{suffix}.csv", ids, origin)
    metrics = json.loads((folder / f"scores_{suffix}.json").read_text(encoding="utf-8"))
    if (metrics["start_day"], metrics["end_day"], metrics["n_series"]) != (
        origin + 1, origin + M5_HORIZON, len(ids),
    ):
        raise ValueError(f"评分归档的窗口或序列数与预测不一致：{folder}")
    return pred, metrics


def level_gap(first, second):
    rows = []
    for level, _ in LEVELS:
        a, b = first["per_level"][level], second["per_level"][level]
        rows.append(dict(level=level, recursive_15=a, direct_74=b, gap=(a-b)/len(LEVELS)))
    frame = pd.DataFrame(rows)
    np.testing.assert_allclose(frame.gap.sum(), first["wrmsse"] - second["wrmsse"], atol=1e-12, rtol=0)
    return frame


def weekly_errors(ids, actual, predictions):
    """聚合到指定层级后，比较每周的净偏差与逐日绝对误差。矩阵为 (天, 序列)。"""
    rows = []
    for level, keys in LEVELS:
        if level not in {"total", "total_store", "cat_store", "item_store"}:
            continue
        codes, n, _ = _codes(ids, keys)
        truth = _aggregate(actual.T, codes, n)
        for name, pred in predictions.items():
            errors = _aggregate((pred - actual).T, codes, n)
            for week in range(M5_HORIZON // 7):
                span = slice(7*week, 7*(week+1))
                volume = truth[:, span].sum()
                rows.append(dict(model=name, level=level, week=week+1, actual_units=volume,
                                 signed_error_units=errors[:, span].sum(),
                                 bias_pct=100*errors[:, span].sum()/volume if volume else np.nan,
                                 absolute_error_pct=100*np.abs(errors[:, span]).sum()/volume if volume else np.nan))
    return pd.DataFrame(rows)


def diagnose_archives(root, recursive_run, direct_run, out):
    """只解释已发布的两份预测。实际未来销量回填仅用于诊断。"""
    import lightgbm as lgb

    from ..models.lightgbm.recursive import daily_features, group_codes

    data = Path(root) / "data"
    out, recursive_run, direct_run = map(Path, (out, recursive_run, direct_run))
    ids, known = load_known_sales(data / paths.SALES_EVAL.name)
    cal = load_calendar(data)
    checks = []
    for final in (False, True):
        origin = ORIGIN if final else ORIGIN - M5_HORIZON
        if final:
            actual = load_truth(data / TRUTH_FILENAME, ids).T
            sales = np.column_stack((known, actual.T))
        else:
            actual, sales = known[:, origin:origin+M5_HORIZON].T, known
        first, score_first = load_archived_prediction(recursive_run, ids, origin, final=final)
        second, score_second = load_archived_prediction(direct_run, ids, origin, final=final)
        gap = level_gap(score_first, score_second)
        scope = "final" if final else "validation"
        gap.to_csv(out / f"{scope}_level_gap.csv", index=False)
        pred = {"recursive_15": first, "direct_74": second}
        if final:
            evaluate = prepare_score(sales, ids, cal, load_scoring_prices(data, cal, origin),
                                     origin+1, origin+M5_HORIZON)
            np.testing.assert_allclose(evaluate(first)["wrmsse"], score_first["wrmsse"], atol=1e-9, rtol=0)
            np.testing.assert_allclose(evaluate(second)["wrmsse"], score_second["wrmsse"], atol=1e-9, rtol=0)
            config = json.loads((recursive_run / "config.json").read_text(encoding="utf-8"))
            if config["origin"] != origin:
                raise ValueError("诊断需要截至 d_1941 重训的 15 特征版归档")
            model = lgb.Booster(model_file=str(recursive_run / config["model"]))
            if model.num_feature() != 15:
                raise ValueError("传入的递归模型不是 15 特征版")
            codes = group_codes(ids)
            teacher = np.empty_like(first)
            for i in range(M5_HORIZON):
                target = origin + i + 1
                x = daily_features(target, sales[:, :target-1], ids, cal, codes=codes)
                teacher[i] = np.clip(model.predict(x, num_threads=8), 0, None)
            np.testing.assert_allclose(teacher[0], first[0], atol=1e-5, rtol=0)
            pred["recursive_15_actual_history"] = teacher
            feedback = {**evaluate(teacher), **point_errors(teacher, actual)}
            write_json(out / "actual_history_diagnostic.json", feedback)
        weekly_errors(ids, actual, pred).to_csv(out / f"{scope}_weekly_errors.csv", index=False)
        breakdown = dict(window=scope, origin=origin, recursive_15=score_first["wrmsse"],
                         direct_74=score_second["wrmsse"], gap=float(gap.gap.sum()),
                         gap_upper_nine=float(gap.gap.iloc[:9].sum()))
        if final:
            breakdown["recursive_15_actual_history"] = feedback["wrmsse"]
        checks.append(breakdown)
        print(breakdown, flush=True)
    write_json(out / "diagnosis.json", dict(recursive_run=recursive_run.name, direct_run=direct_run.name, windows=checks))
    return checks
