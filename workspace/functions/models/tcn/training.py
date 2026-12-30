"""TCN 的时间留出验证、重训和最终测试。"""

from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from ...artifacts import append_log, save_forecast, write_json
from ...config import paths
from ...evaluation.final_test import (
    ORIGIN as TEST_ORIGIN, TRUTH_FILENAME, load_known_sales, load_scoring_prices,
    point_errors, run_final_test,
)
from ...evaluation.wrmsse import prepare_score
from ...pre_process.loaders import load_calendar
from .features import HIST, FUT, N_CH, build_tables, make_batch

VALID_ORIGIN = TEST_ORIGIN - FUT


@dataclass(frozen=True)
class TrainConfig:
    origin_step: int = 28
    epochs: int = 10
    batch: int = 256
    eval_batch: int = 4096
    lr: float = 1e-3
    dropout: float = 0.3
    weight_decay: float = 1e-3
    mask_rate: float = 0.03
    half_life: int = 180
    seed: int = 0
    tweedie_power: float = 1.1
    hidden: int = 64
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)


def training_origins(train_end, step):
    """从训练末日倒推完整标签窗口，最后一个窗口恰好结束于 train_end。"""
    if step < 1 or train_end < HIST + FUT:
        raise ValueError("训练起点间隔无效或没有完整的 TCN 训练窗口")
    return list(range(train_end - FUT, HIST - 1, -step))[::-1]


def _network_config(config):
    return dict(n_ch=N_CH, hidden=config.hidden, dropout=config.dropout, dilations=config.dilations)


def _fit(tables, origins, config, epochs, out, device, *, phase, on_epoch=None):
    import torch

    from .network import TCN, tweedie_loss

    n_series = len(tables["sales"])
    n = len(origins) * n_series
    if n < 2:
        raise ValueError("TCN 至少需要两条训练样本")
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(device)
    use_amp = device.type == "cuda"
    model = TCN(**_network_config(config)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    # 重训只截短轮数，前若干轮的学习率和候选训练保持一致。
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    origins = np.asarray(origins)
    train_end = int(origins[-1]) + FUT
    print(f"{phase} · 截至 d_{train_end} · {len(origins)} 个起点，{n:,} 条样本", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        total, seen = 0.0, 0
        started = monotonic()
        lr = opt.param_groups[0]["lr"]
        for k in range(0, n, config.batch):
            indices = perm[k:k + config.batch]
            if len(indices) < 2:
                continue
            batch = np.column_stack((indices % n_series, origins[indices // n_series]))
            xb, yb, sb = make_batch(tables, batch, mask_rate=config.mask_rate, rng=rng)
            xb, yb, sb = (torch.from_numpy(a).to(device, non_blocking=True) for a in (xb, yb, sb))
            rec = 0.5 ** ((origins[-1] - batch[:, 1]) / config.half_life)
            w = torch.from_numpy(rec.astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                mu = model(xb, sb)
                per_sample = tweedie_loss(yb, mu, p=config.tweedie_power, reduction="none")
                loss = (per_sample * w).sum() / w.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(batch)
            seen += len(batch)
        sched.step()
        append_log(out / "training_log.csv", dict(phase=phase, train_end=train_end, epoch=epoch,
                   train_tweedie=total / seen, learning_rate=lr, samples=seen,
                   elapsed_seconds=round(monotonic() - started, 3)))
        if on_epoch is not None:
            on_epoch(model, epoch)
        else:
            print(f"重训第 {epoch}/{epochs} 轮 · 训练 Tweedie {total / seen:.5f}", flush=True)
    return model


def _save_model(model, path):
    import torch

    temporary = path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def select_and_refit(config, ids, sales, cal, prices, out, device, *, valid_origin=VALID_ORIGIN):
    """只用验证分数选轮数，再重新初始化网络，在扩大后的训练集上重训。"""
    from ...evaluation.tcn import predict_model

    out = Path(out)
    refit_end = valid_origin + FUT
    if sales.shape[1] < refit_end:
        raise ValueError("销量表需要覆盖完整的 28 天验证时段")
    if min(config.epochs, config.eval_batch, config.half_life) < 1 or config.batch < 2:
        raise ValueError("epochs、batch、eval_batch 或 half_life 无效")
    candidate_origins = training_origins(valid_origin, config.origin_step)
    refit_origins = training_origins(refit_end, config.origin_step)
    start_day = valid_origin + 1
    evaluate = prepare_score(sales[:, :refit_end], ids, cal, prices, start_day, refit_end)
    actual = sales[:, valid_origin:refit_end].T
    write_json(out / "search_config.json", dict(config=asdict(config), train_origins=candidate_origins,
               train_end=valid_origin, validation_start=start_day, validation_end=refit_end, metric="wrmsse"))
    known = build_tables(sales[:, :valid_origin], ids, cal)
    best = None

    def validate(model, epoch):
        nonlocal best
        pred = predict_model(model, known, valid_origin, device, config.eval_batch)
        metrics = {**evaluate(pred), **point_errors(pred, actual)}
        value = metrics["wrmsse"]
        if not np.isfinite(value):
            raise ValueError("验证 WRMSSE 无效")
        is_best = best is None or value < best[1]["wrmsse"]
        if is_best:
            best = epoch, metrics, pred
        append_log(out / "validation_log.csv", dict(origin=valid_origin, epoch=epoch, wrmsse=value,
                   rmse=metrics["rmse"], mae=metrics["mae"], is_best=int(is_best), **metrics["per_level"]))
        print(f"验证第 {epoch}/{config.epochs} 轮 · WRMSSE {value:.6f}", flush=True)

    _fit(known, candidate_origins, config, config.epochs, out, device, phase="validation_fit", on_epoch=validate)
    del known, evaluate, actual
    epochs, validation, pred = best
    save_forecast(out, ids, pred, start_day, {**validation, "epoch": epochs})
    write_json(out / "best_config.json", dict(config=asdict(config), selected_epochs=epochs,
               validation_wrmsse=validation["wrmsse"], candidate_train_end=valid_origin,
               validation_start=start_day, validation_end=refit_end, refit_end=refit_end))

    tables = build_tables(sales[:, :refit_end], ids, cal)
    final_model = _fit(tables, refit_origins, config, epochs, out, device, phase="refit")
    write_json(out / "config.json", dict(model="latest.pt", latest_model="latest.pt", network=_network_config(config),
               config=asdict(config), origin=refit_end, train_origins=refit_origins, selected_epochs=epochs,
               train_samples=len(ids) * len(refit_origins), history_days=HIST, horizon=FUT, loss="tweedie",
               validation=dict(metric="wrmsse", origin=valid_origin, start_day=start_day, end_day=refit_end,
                               wrmsse=validation["wrmsse"], selection="lowest_epoch_wrmsse")))
    _save_model(final_model, out / "latest.pt")
    return validation


def run_tcn_experiment(config=None, *, run_date=None, run_number=None, root=paths.PROJECT_ROOT,
                       device=None, truth_path=None):
    """训练、验证、重训并测试，沿用 LightGBM 的评分和归档格式。"""
    config = config or TrainConfig()
    root = Path(root).resolve()
    data = root / "data"
    truth_path = data / TRUTH_FILENAME if truth_path is None else Path(truth_path)
    if not truth_path.is_file():
        raise FileNotFoundError(f"最终测试需要真实销量：{truth_path}")
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = str(device)
    ids, sales = load_known_sales(data / paths.SALES_EVAL.name)
    cal = load_calendar(data)
    prices = load_scoring_prices(data, cal, VALID_ORIGIN)
    out = paths.create_run(paths.TCN_DEFAULT, run_date=run_date, run_number=run_number,
                           outputs=root / "workspace" / "outputs")
    print(f"训练结果目录 {out}", flush=True)
    started = monotonic()
    validation = select_and_refit(config, ids, sales, cal, prices, out, device)
    del ids, sales, cal, prices
    test_dir, final = run_final_test(out, truth_path=truth_path, root=root, tcn_device=device,
                                    batch_size=config.eval_batch)
    write_json(out / "run_summary.json", dict(experiment=paths.TCN_DEFAULT, validation_wrmsse=validation["wrmsse"],
               final_wrmsse=final["wrmsse"], elapsed_seconds=round(monotonic() - started, 3),
               final_test=test_dir.relative_to(out).as_posix()))
    print(f"最终测试 WRMSSE {final['wrmsse']:.6f}", flush=True)
    return out, pd.DataFrame([validation, final], index=["验证", "最终测试"])[["wrmsse", "rmse", "mae"]]
