"""M5 直接多步 LightGBM。origin 是最后一个可见销量日，列下标从 0 开始。"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ...artifacts import lightgbm_logger
from ...evaluation.wrmsse import M5_HORIZON as H, prepare_score, score as score_wrmsse


CATEGORIES = ["state_id", "store_id", "cat_id", "dept_id"]


class Panel:
    def __init__(self, root, *, ids=None, sales=None):
        self.root = Path(root)
        if ids is None and sales is None:
            folder = self.root / "workspace" / "processed_data"
            ids = pd.read_csv(folder / "ids.csv")
            sales = np.load(folder / "sales_wide.npy", mmap_mode="r")
        elif ids is None or sales is None:
            raise ValueError("ids 和 sales 需要一起提供")
        self.ids, self.sales = ids, sales
        self.n, self.end = self.sales.shape
        self.cal = pd.read_csv(self.root / "data/calendar.csv")
        self.cal["day"] = self.cal.d.str[2:].astype(int)
        assert np.array_equal(self.cal.day, np.arange(1, len(self.cal) + 1))
        assert self.end in (1913, 1941) and self.n == len(self.ids) == 30490
        self.codes = {c: pd.factorize(self.ids[c], sort=True)[0]
                      for c in CATEGORIES + ["item_id"]}
        self.codes["dept_store"] = self.codes["store_id"] * 7 + self.codes["dept_id"]
        self.codes["cat_store"] = self.codes["store_id"] * 3 + self.codes["cat_id"]
        self.snap = self.cal[["snap_CA", "snap_TX", "snap_WI"]].to_numpy().T
        self.week = pd.factorize(self.cal.wm_yr_wk, sort=True)[0]
        self.prices = pd.read_csv(self.root / "data/sell_prices.csv",
                                  dtype={"store_id": "category", "item_id": "category"})
        price = self.prices.pivot(index=["store_id", "item_id"], columns="wm_yr_wk",
                                  values="sell_price")
        self.price = price.reindex(index=pd.MultiIndex.from_frame(self.ids[["store_id", "item_id"]]),
                                   columns=sorted(self.cal.wm_yr_wk.unique())).to_numpy(np.float32)
        dates = pd.to_datetime(self.cal.date)
        events = self.cal[["event_name_1", "event_name_2"]]
        types = self.cal[["event_type_1", "event_type_2"]]
        flag = events.notna().any(axis=1)
        self.calendar = dict(wday=self.cal.wday, month_day=dates.dt.day,
                             weekend=dates.dt.weekday >= 5,
                             month_end=dates.dt.days_in_month - dates.dt.day,
                             before_event=flag.shift(-1, fill_value=False),
                             after_event=flag.shift(1, fill_value=False))
        for name in ("National", "Cultural", "Religious", "Sporting"):
            self.calendar[name] = types.eq(name).any(axis=1)
        for name in ("Christmas", "Thanksgiving", "Easter", "SuperBowl", "Mother's day"):
            key = name.lower().replace("'", "").replace(" ", "_")
            day = events.eq(name).any(axis=1)
            self.calendar[key] = day
            self.calendar["before_" + key] = day.shift(-1, fill_value=False)

    def block(self, origin, per_day=None, seed=42):
        """每行对应一个 (商品门店, 预测距离)。所有销量统计严格截断在 origin。"""
        if not 420 <= origin <= self.end or origin + H > len(self.cal):
            raise ValueError(f"历史或日历覆盖不足，起点 {origin}")
        n = self.n
        if per_day is None:
            idx = np.tile(np.arange(n), H)
            per_day = n
        else:
            if not 1 <= per_day <= n:
                raise ValueError("每日抽样数超出序列数量")
            rng = np.random.default_rng(seed + origin)
            idx = np.concatenate([rng.choice(n, per_day, replace=False) for _ in range(H)])
        h = np.repeat(np.arange(H), per_day)
        day = origin + h
        hist = np.ascontiguousarray(self.sales[:, origin-420:origin], dtype=np.float32)
        means = {k: hist[:, -k:].mean(1) for k in (7, 14, 28, 56, 84, 180)}
        base = .5 * means[28] + .3 * means[56] + .2 * means[84] + .15
        f = {f"mean_{k}": v[idx] for k, v in means.items()}
        for k in (7, 28, 84):
            f[f"std_{k}"] = hist[:, -k:].std(1)[idx]
        for a, b in [(7, 28), (28, 84), (28, 180)]:
            f[f"trend_{a}_{b}"] = ((means[a] + .1) / (means[b] + .1))[idx]
        for name in CATEGORIES:
            f[name] = self.codes[name][idx]
        f["horizon"] = h + 1
        for name, values in self.calendar.items():
            f[name] = values.to_numpy()[day]
        state = self.codes["state_id"][idx]
        f["snap"] = self.snap[state, day]
        f["snap_prev"] = self.snap[state, day-1]
        # 日历最后一天没有下一日 SNAP；按缺失值处理，而不是越界。
        has_next = day + 1 < self.snap.shape[1]
        snap_next = np.full(len(day), np.nan, dtype=np.float32)
        snap_next[has_next] = self.snap[state[has_next], day[has_next] + 1]
        f["snap_next"] = snap_next

        # 同星期统计按起点对齐。t-28 到 t-56 全部可观测。
        for k in (28, 35, 42, 56, 364):
            f[f"lag_{k}"] = hist[idx, h-k]
        for k in (4, 8, 12):
            w = hist[:, -7*k:].reshape(n, k, 7)
            f[f"weekday_{k}"] = w.mean(1)[idx, h % 7]
            if k == 8:
                f["weekday_std"] = w.std(1)[idx, h % 7]
        for k in (28, 84):
            count = (hist[:, -k:] > 0).sum(1)
            f[f"zero_rate_{k}"] = (1 - count/k)[idx]
            f[f"nonzero_mean_{k}"] = (means[k]*k / np.maximum(count, 1))[idx]
        f["days_since_sale"] = np.where(hist.max(1) > 0,
                                        (hist[:, ::-1] > 0).argmax(1), 420)[idx]
        f["max_28"] = hist[:, -28:].max(1)[idx]

        # 组别的周内规律、近期趋势，以及同一商品跨店的去年同期销量。
        for group in ("store_id", "cat_store", "dept_store", "item_id"):
            code = self.codes[group]
            g = code[idx]
            order = np.argsort(code, kind="stable")
            starts = np.searchsorted(code[order], np.arange(code.max()+1))
            daily = np.add.reduceat(hist[order, -84:], starts, axis=0)
            avg = daily[:, -28:].mean(1)
            f[group + "_28"] = avg[g] * 28
            f[group + "_trend"] = ((avg + .1) / (daily.mean(1) + .1))[g]
            f[group + "_week"] = (daily.reshape(len(avg), 12, 7).mean(1)
                                  / (daily.mean(1)[:, None] + .01))[g, h % 7]
            if group == "dept_store":
                f["share_in_dept"] = means[28][idx] / np.maximum(avg[g], 1e-6)
            if group == "item_id":
                year = np.add.reduceat(hist[order, -392:-336], starts, axis=0)
                f["annual_item_trend"] = ((year[:, 28:].mean(1) + 1)
                                          / (year[:, :28].mean(1) + 1))[g]
        # 周价是已知协变量，基准价格只用历史周。未上市商品保留 NaN。
        week = self.week[day]
        price = self.price[idx, week]
        f["price"] = price
        f["price_change"] = price / self.price[idx, week-1]
        last = self.week[origin-1]
        for k in (4, 12):
            ref = self.price[:, last-k+1:last+1]
            count = np.isfinite(ref).sum(1)
            avg = np.nansum(ref, axis=1) / np.maximum(count, 1)
            f[f"price_rel_{k}"] = price / np.where(count > 0, avg, np.nan)[idx]
        f["price_available"] = np.isfinite(price)
        x = np.empty((len(idx), len(f)), dtype=np.float32)
        for j, v in enumerate(f.values()):
            x[:, j] = v
        return x, list(f), base[idx], idx, day

    def training(self, end, blocks, per_day, seed):
        """按 28 天分块抽样，最晚训练标签为 end。"""
        if blocks < 1 or end > self.end or end - blocks * H < 420:
            raise ValueError("直接模型训练窗口超出可用销量历史")
        step = H * per_day
        y = np.empty(blocks * step, dtype=np.float32)
        scales = np.empty_like(y)
        for i, origin in enumerate(range(end - blocks * H, end, H)):
            data, cols, scale, idx, day = self.block(origin, per_day, seed)
            if i == 0:
                x = np.empty((len(y), len(cols)), dtype=np.float32)
            sl = slice(i*step, (i+1)*step)
            x[sl], scales[sl] = data, scale
            y[sl] = self.sales[idx, day]
        return x, cols, y, scales

    def score(self, origin, pred, verbose=False):
        if origin + H <= self.end:
            sales = self.sales
        elif origin == self.end == 1913:
            # 只有最终模型与预测固定后才读取这 28 天的真实值。
            days = [f"d_{d}" for d in range(origin+1, origin+H+1)]
            keys = ["store_id", "item_id"]
            raw = pd.read_csv(self.root / "data/sales_train_evaluation.csv", usecols=keys+days)
            if not raw[keys].equals(self.ids[keys]):
                raise ValueError("evaluation 序列顺序与训练表不符")
            sales = np.column_stack((self.sales, raw[days].to_numpy(np.int16)))
        else:
            raise ValueError("评分窗口未覆盖")
        weeks = self.cal.wm_yr_wk.iloc[origin-H:origin]
        prices = self.prices.loc[self.prices.wm_yr_wk.isin(weeks)]
        return score_wrmsse(sales, self.ids, self.cal, prices, pred, origin+1, origin+H, verbose)


def fit(train, config, rounds, logger=None, *, categories=CATEGORIES):
    x, names, y, scale = train
    params = config["params"]
    # 对 y / scale 建模时，用 scale^(2-p) 维持原销量尺度的 Tweedie 损失。
    normalized = config["normalize"]
    weight = scale ** (2 - params["tweedie_variance_power"]) if normalized else None
    data = lgb.Dataset(x, label=y / scale if normalized else y, weight=weight,
                       feature_name=names, categorical_feature=categories)
    if logger is not None:
        return lgb.train({**params, "metric": "tweedie"}, data, num_boost_round=rounds,
                         valid_sets=[data], valid_names=["train"], callbacks=[logger])
    return lgb.train(params, data, num_boost_round=rounds)


def forecast(model, block, config, rounds=None):
    x, names, scale, _, _ = block
    if names != model.feature_name():
        raise ValueError("预测列与训练列不一致")
    pred = model.predict(x, num_iteration=rounds, num_threads=config["params"]["num_threads"])
    if config["normalize"]:
        pred *= scale
    return pred.reshape(H, -1)


def validation_metric(panel, origin):
    """同一折复用官方评分器；留出集不能参与选参。"""
    if origin + H > panel.end:
        raise ValueError("测试集不能参与选参")
    weeks = panel.cal.wm_yr_wk.iloc[origin-H:origin]
    prices = panel.prices.loc[panel.prices.wm_yr_wk.isin(weeks)]
    evaluate = prepare_score(panel.sales, panel.ids, panel.cal, prices, origin + 1, origin + H)
    return lambda pred: evaluate(pred)["wrmsse"]


def cross_validate(panel, origins, configs, rounds, sample, out, filename="cv_scores.csv", last_fold=None):
    """每折仅用标签日 <= origin 的行；可缓存最后一折预测，供选定配置导出。"""
    import time

    out = Path(out)
    origins = sorted(origins)
    if np.any(np.diff(origins) != H) or origins[-1] + H > panel.end:
        raise ValueError("需要连续的 28 天历史验证窗")
    blocks = sample["blocks"] + len(origins) - 1
    train = panel.training(origins[-1], blocks, sample["per_day"], sample["seed"])
    records = []
    for j, origin in reversed(list(enumerate(origins))):
        tic = time.monotonic()
        stop = (sample["blocks"] + j) * H * sample["per_day"]
        fold = (train[0][:stop], train[1], train[2][:stop], train[3][:stop])
        score = validation_metric(panel, origin)
        valid = panel.block(origin)
        print(f"d_{origin} 训练 {stop:,} 行，验证 {len(valid[0]):,} 行", flush=True)
        for name, config in configs.items():
            started = time.monotonic()
            logger = lightgbm_logger(out / "training_log.csv", phase=Path(filename).stem,
                                     origin=origin, model=name)
            model = fit(fold, config, max(rounds), logger=logger)
            fit_seconds = round(time.monotonic() - started, 3)
            for r in rounds:
                pred = forecast(model, valid, config, r)
                value = score(pred)
                if not np.isfinite(value):
                    raise ValueError("验证分数无效")
                if last_fold is not None and origin == origins[-1]:
                    last_fold[(name, r)] = pred
                records.append(dict(origin=origin, model=name, rounds=r, wrmsse=value, fit_seconds=fit_seconds))
                print(f"  {name:12} {r:3}  WRMSSE {value:.6f}  {time.monotonic()-tic:.0f}s",
                      flush=True)
                pd.DataFrame(records).to_csv(out / filename, index=False)
            del model
        del valid
    return pd.DataFrame(records)
