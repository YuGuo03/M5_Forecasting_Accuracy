"""在相同训练行上比较递归与直接预测，并比较两套直接预测输入。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...artifacts import append_log, lightgbm_logger, write_json
from ...evaluation.final_test import load_known_sales
from ...evaluation.wrmsse import M5_HORIZON as H, prepare_score
from ...pre_process import FEATURE_NAMES
from .ablation import INTERMITTENT, ORIGINS, PRICE, RECENT, SEASONAL
from .direct import CATEGORIES, Panel, fit, forecast
from .recursive import AGG_NAMES, agg_block, daily_features, group_codes, rollout

NAMES = [*FEATURE_NAMES, *AGG_NAMES]
ADD_ONS = {
    "small": (),
    "plus_recent": tuple(name for name in RECENT if name != "mean_28"),
    "plus_seasonal": tuple(name for name in SEASONAL if name != "lag_28"),
    "plus_intermittent": INTERMITTENT,
    "plus_prices": PRICE,
}
ADD_ONS["plus_all_four"] = tuple(name for group in ADD_ONS.values() for name in group)
ACTIVITY_ADD_ONS = {
    "small": (),
    "plus_frequency": ("zero_rate_28", "zero_rate_84"),
    "plus_size_when_sold": ("nonzero_mean_28", "nonzero_mean_84"),
    "plus_recency": ("days_since_sale",),
    "plus_peak": ("max_28",),
    "plus_intermittent": INTERMITTENT,
}


class MatchedPanel(Panel):
    """用直接版的抽样序列和日期，为三个方案构造对应的输入。"""

    def training_variants(self, end, *, blocks, per_day, seed, include_recursive=True):
        if blocks < 1 or per_day < 1 or end - blocks*H < 420 or end > self.end:
            raise ValueError("共同训练样本的日期范围无效")
        rows_per_block = H*per_day
        X_small = np.empty((blocks*rows_per_block, len(NAMES)), dtype=np.float32)
        X_rec = np.empty_like(X_small) if include_recursive else None
        X_full = None
        labels = np.empty(len(X_small), dtype=np.float32)
        codes = group_codes(self.ids)
        for i, origin in enumerate(range(end-blocks*H, end, H)):
            x, names, _, idx, day = self.block(origin, per_day, seed)
            if X_full is None:
                X_full = np.empty((len(X_small), len(names)), dtype=np.float32)
            block = slice(i*rows_per_block, (i+1)*rows_per_block)
            labels[block], X_full[block] = self.sales[idx, day], x
            X_small[block] = self.small_direct_features(x, names, idx, day, origin, codes)
            if X_rec is not None:
                for j in range(H):
                    part = slice(j*per_day, (j+1)*per_day)
                    col = day[part.start]
                    features = daily_features(col+1, self.sales[:, :col], self.ids, self.cal, codes=codes)
                    X_rec[i*rows_per_block + part.start:i*rows_per_block + part.stop] = features[idx[part]]
        matrices = {"direct_15": (X_small, NAMES), "direct_74": (X_full, names)}
        if X_rec is not None:
            matrices["recursive_15"] = (X_rec, NAMES)
        return labels, matrices

    def small_direct_features(self, x, names, idx, day, origin, codes):
        # 只把会越过起点的 lag_7、近 28 天均值和汇总量改成起点可用的值。
        # lag_7 改为同星期最近一次实际销量；日历、lag_28 保持按目标日取值。
        cols = {name: j for j, name in enumerate(names)}
        history = self.sales[:, :origin]
        result = np.empty((len(x), len(NAMES)), dtype=np.float32)
        result[:, 0] = history[idx, origin-7+(day-origin)%7]
        result[:, 1:5] = x[:, [cols[n] for n in ("lag_28", "mean_28", "wday", "snap")]]
        result[:, 5:11] = x[:, [cols[n] for n in ("Sporting", "Cultural", "National", "Religious", "after_event", "before_event")]]
        result[:, 11:15] = agg_block(history, codes)[idx]
        return result


def _matched_inputs(root, direct_run, threads):
    root = Path(root)
    best = json.loads((Path(direct_run) / "best_config.json").read_text(encoding="utf-8"))
    sample = dict(best["sampling"], blocks=365 // H)  # 364 天，同一份抽样行
    config = dict(normalize=False, params={**best["config"]["params"], "num_threads": threads})
    rounds = best["num_boost_round"]
    ids, sales = load_known_sales(root / "data" / "sales_train_evaluation.csv")
    # 装载完整日历和已知价格，构造各方案的特征。
    return MatchedPanel(root, ids=ids, sales=sales), sample, config, rounds


def run_matched(root, direct_run, out, *, threads=8):
    out = Path(out)
    panel, sample, config, rounds = _matched_inputs(root, direct_run, threads)
    ids, sales = panel.ids, panel.sales
    write_json(out / "design.json", dict(origins=ORIGINS, sampling=sample, rounds=rounds, config=config,
               baseline_run=Path(direct_run).name, variants=("recursive_15", "direct_15", "direct_74")))
    rows = []
    for origin in ORIGINS:
        weeks = panel.cal.wm_yr_wk.iloc[origin-H:origin].unique()
        prices = panel.prices.loc[panel.prices.wm_yr_wk.isin(weeks)]
        evaluate = prepare_score(sales, ids, panel.cal, prices, origin+1, origin+H)
        y, matrices = panel.training_variants(origin, **sample)
        full = panel.block(origin)
        small = panel.small_direct_features(full[0], full[1], full[3], full[4], origin, group_codes(ids))
        for name in ("recursive_15", "direct_15", "direct_74"):
            x, feature_names = matrices.pop(name)
            logger = lightgbm_logger(out / "training_log.csv", phase="matched", origin=origin, model=name)
            model = fit((x, feature_names, y, None), config, rounds, logger,
                        categories=CATEGORIES if name == "direct_74" else [])
            if model.current_iteration() != rounds:
                raise RuntimeError(f"{name} 未完成指定轮次")
            if name == "recursive_15":
                pred = rollout(model, sales[:, :origin], ids, panel.cal, num_threads=threads)
            elif name == "direct_15":
                pred = forecast(model, (small, NAMES, *full[2:]), config)
            else:
                pred = forecast(model, full, config)
            result = evaluate(pred)
            row = dict(origin=origin, variant=name, rows=len(y), wrmsse=result["wrmsse"], **result["per_level"])
            rows.append(row)
            append_log(out / "matched_scores.csv", row)
            print(f"d_{origin} {name} WRMSSE={row['wrmsse']:.5f}", flush=True)
            del model, x
        del matrices, full, small
    return pd.DataFrame(rows)


def add_inputs(small, full, names, added):
    if not added:
        return small, NAMES
    positions = {name: i for i, name in enumerate(names)}
    if len(added) != len(set(added)) or set(added) & set(NAMES):
        raise ValueError("新增特征与基础列或彼此重名")
    result = np.column_stack((small, full[:, [positions[name] for name in added]]))
    return result, [*NAMES, *added]


def run_additions(root, direct_run, out, *, threads=8, study="groups"):
    """给 15 特征直接版分别加一组已知信息，不改变样本、参数和预测方式。"""
    out = Path(out)
    additions = {"groups": ADD_ONS, "activity": ACTIVITY_ADD_ONS}[study]
    panel, sample, config, rounds = _matched_inputs(root, direct_run, threads)
    ids, sales = panel.ids, panel.sales
    write_json(out / "design.json", dict(study=study, origins=ORIGINS, sampling=sample, rounds=rounds, config=config,
               baseline_run=Path(direct_run).name, added=additions))
    rows = []
    for origin in ORIGINS:
        weeks = panel.cal.wm_yr_wk.iloc[origin-H:origin].unique()
        prices = panel.prices.loc[panel.prices.wm_yr_wk.isin(weeks)]
        evaluate = prepare_score(sales, ids, panel.cal, prices, origin+1, origin+H)
        y, matrices = panel.training_variants(origin, include_recursive=False, **sample)
        train_small = matrices["direct_15"][0]
        train_full, names = matrices["direct_74"]
        valid = panel.block(origin)
        valid_small = panel.small_direct_features(valid[0], valid[1], valid[3], valid[4], origin, group_codes(ids))
        for name, added in additions.items():
            train_x, cols = add_inputs(train_small, train_full, names, added)
            test_x, test_cols = add_inputs(valid_small, valid[0], valid[1], added)
            logger = lightgbm_logger(out / "training_log.csv", phase="additions", origin=origin, model=name)
            model = fit((train_x, cols, y, None), config, rounds, logger, categories=[])
            if model.current_iteration() != rounds:
                raise RuntimeError(f"{name} 未完成指定轮次")
            pred = forecast(model, (test_x, test_cols, *valid[2:]), config)
            result = evaluate(pred)
            row = dict(origin=origin, variant=name, features=len(cols), rows=len(y), wrmsse=result["wrmsse"],
                       **result["per_level"])
            append_log(out / "additions_scores.csv", row)
            rows.append(row)
            print(f"d_{origin} {name:18} WRMSSE={row['wrmsse']:.5f}", flush=True)
            del train_x, test_x, model
        del matrices, train_small, train_full, valid_small, valid
    return pd.DataFrame(rows)
