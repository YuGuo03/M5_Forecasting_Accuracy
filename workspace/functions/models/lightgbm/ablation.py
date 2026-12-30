"""固定直接模型的训练设置，逐项检查特征和销量缩放的作用。"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ...artifacts import append_log, lightgbm_logger, write_json
from ...evaluation.final_test import load_known_sales
from ...evaluation.wrmsse import M5_HORIZON, prepare_score
from .direct import CATEGORIES, Panel, fit, forecast
from .experiment import VALID_ORIGIN

ORIGINS = (VALID_ORIGIN - M5_HORIZON, VALID_ORIGIN)
PRICE = ("price", "price_change", "price_rel_4", "price_rel_12", "price_available")
GROUP_TRENDS = tuple(f"{group}_{suffix}" for group in ("store_id", "cat_store", "dept_store", "item_id")
                     for suffix in ("trend", "week")) + ("annual_item_trend",)
VARIANTS = {
    "full": (), "no_prices": PRICE, "no_group_trends": GROUP_TRENDS,
    "no_horizon": ("horizon",), "no_scaling": (),
}
RECENT = (tuple(f"mean_{k}" for k in (7, 14, 28, 56, 84, 180))
          + tuple(f"std_{k}" for k in (7, 28, 84))
          + ("trend_7_28", "trend_28_84", "trend_28_180"))
SEASONAL = (tuple(f"lag_{k}" for k in (28, 35, 42, 56, 364))
            + ("weekday_4", "weekday_8", "weekday_12", "weekday_std"))
INTERMITTENT = ("zero_rate_28", "nonzero_mean_28", "zero_rate_84", "nonzero_mean_84", "days_since_sale", "max_28")
GROUP_TOTALS = ("store_id_28", "cat_store_28", "dept_store_28", "item_id_28", "share_in_dept")


@dataclass(frozen=True)
class Trial:
    dropped: tuple[str, ...] = ()
    normalize: bool | None = None
    blocks: int | None = None
    per_day: int | None = None


def key_trials(sample):
    short = 365 // M5_HORIZON  # 按完整的 28 天训练块，使用 364 天。
    return {
        "full": Trial(),
        "no_recent_stats": Trial(RECENT),
        "no_seasonal_history": Trial(SEASONAL),
        "no_intermittent": Trial(INTERMITTENT),
        "no_group_totals": Trial(GROUP_TOTALS),
        "short_same_daily": Trial(blocks=short),
        "short_same_rows": Trial(blocks=short, per_day=round(sample["blocks"] * sample["per_day"] / short)),
    }


def trial_sampling(sample, trial):
    return (sample["blocks"] if trial.blocks is None else trial.blocks,
            sample["per_day"] if trial.per_day is None else trial.per_day)


def keep_columns(data, removed):
    x, names, *rest = data
    missing = set(removed) - set(names)
    if missing:
        raise ValueError(f"找不到要移除的特征：{sorted(missing)}")
    if not removed:
        return data
    keep = [i for i, name in enumerate(names) if name not in removed]
    return x[:, keep], [names[i] for i in keep], *rest


def run_ablation(root, direct_run, out, *, threads=8, study="features"):
    root, direct_run, out = Path(root), Path(direct_run), Path(out)
    best = json.loads((direct_run / "best_config.json").read_text(encoding="utf-8"))
    config, rounds, sample = best["config"], best["num_boost_round"], best["sampling"]
    if best["feature_count"] != 74 or best["candidate_train_end"] != VALID_ORIGIN or not config["normalize"]:
        raise ValueError("请选择截至 d_1913 训练候选模型、启用销量缩放的 74 特征归档")
    if study == "features":
        trials = {name: Trial(removed, False if name == "no_scaling" else None)
                  for name, removed in VARIANTS.items()}
    elif study == "key_designs":
        trials = key_trials(sample)
    else:
        raise ValueError(f"未知的实验：{study}")
    config["params"]["num_threads"] = threads
    ids, sales = load_known_sales(root / "data" / "sales_train_evaluation.csv")
    panel = Panel(root, ids=ids, sales=sales)
    write_json(out / "design.json", dict(study=study, origins=ORIGINS,
               variants={name: vars(trial) for name, trial in trials.items()}, rounds=rounds, sampling=sample,
               baseline_config=config, baseline_run=direct_run.name, metric="wrmsse"))
    rows = []
    for origin in ORIGINS:
        weeks = panel.cal.wm_yr_wk.iloc[origin-M5_HORIZON:origin].unique()
        prices = panel.prices.loc[panel.prices.wm_yr_wk.isin(weeks)]
        evaluate = prepare_score(sales, ids, panel.cal, prices, origin+1, origin+M5_HORIZON)
        train = panel.training(origin, **sample)
        valid = panel.block(origin)
        base = None
        for variant, trial in trials.items():
            settings = dict(config, normalize=trial.normalize) if trial.normalize is not None else config
            blocks, per_day = trial_sampling(sample, trial)
            if per_day == sample["per_day"] and blocks <= sample["blocks"]:
                # 起点对齐，Panel 每天的随机抽样由该块的起点决定，尾部就是相同抽样的短历史。
                start = (sample["blocks"]-blocks) * M5_HORIZON * per_day
                x, names, y, scale = train
                matched = (x[start:], names, y[start:], scale[start:])
                del x, y, scale
            else:
                del train  # 高密度短窗放最后，释放完整训练表后再生成。
                matched = panel.training(origin, blocks, per_day, sample["seed"])
                train = None
            subset, validation = keep_columns(matched, trial.dropped), keep_columns(valid, trial.dropped)
            logger = lightgbm_logger(out / "training_log.csv", phase="ablation", origin=origin, model=variant)
            model = fit(subset, settings, rounds, logger, categories=CATEGORIES)
            if model.current_iteration() != rounds:
                raise RuntimeError(f"{variant} 未完成指定轮次：{model.current_iteration()}")
            result = evaluate(forecast(model, validation, settings))
            if variant == "full":
                base = result["wrmsse"]
                if origin == VALID_ORIGIN:
                    np.testing.assert_allclose(base, best["validation_wrmsse"], atol=1e-8, rtol=0)
            row = dict(origin=origin, variant=variant, features=len(subset[1]), train_days=blocks*M5_HORIZON,
                       rows=len(subset[2]), wrmsse=result["wrmsse"], delta_vs_full=result["wrmsse"]-base,
                       **result["per_level"])
            rows.append(row)
            append_log(out / "ablation_scores.csv", row)
            print(f"d_{origin} {variant:16} WRMSSE={row['wrmsse']:.5f} Δ={row['delta_vs_full']:+.5f}", flush=True)
            del subset, validation, model, matched
        del train, valid, evaluate
    return pd.DataFrame(rows)
