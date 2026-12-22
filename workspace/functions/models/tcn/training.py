"""训练入口。正式实验与小样本检查共享网络与数据处理。"""

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch

from .features import HIST, FUT, make_batch
from .network import TCN, tweedie_loss


@dataclass(frozen=True)
class TrainConfig:
    origin_step: int = 28
    val_origin: int = 1885
    epochs: int = 10
    batch: int = 256
    eval_batch: int = 4096
    lr: float = 1e-3
    dropout: float = 0.3
    weight_decay: float = 1e-3
    mask_rate: float = 0.03
    half_life: int = 180
    smoke: bool = False


def train(tables, config, output_dir, device):
    """保留原训练起点、近期加权、历史遮挡和最优权重选择逻辑。"""
    n_series = len(tables["sales"])
    train_origins = list(range(HIST + 1, config.val_origin - FUT + 1, config.origin_step))
    if config.smoke:
        train_origins = train_origins[:2]
    train_samples = np.vstack([
        np.column_stack([np.arange(n_series), np.full(n_series, o)]) for o in train_origins
    ])
    n = len(train_samples)
    print(f"训练起点 {len(train_origins)} 个，样本 {n:,}")
    rng = np.random.default_rng(0)
    model = TCN(dropout=config.dropout).to(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if config.smoke else ""
    best_path = output_dir / f"tcn_42ch{tag}_best.pt"
    last_path = output_dir / f"tcn_42ch{tag}_last.pt"

    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    # 验证起点（d_1885）：只用来选最优权重，不参与训练
    val_pairs = np.column_stack([np.arange(n_series), np.full(n_series, config.val_origin)])

    def eval_val_loss():
        """在 d_1885 起点的 28 天目标上算 Tweedie loss（WRMSSE 的廉价代理）。"""
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for k in range(0, n_series, config.eval_batch):
                batch = val_pairs[k:k + config.eval_batch]
                xb, yb, sb = make_batch(tables, batch, mask_rate=config.mask_rate, rng=rng)
                mu = model(torch.from_numpy(xb).to(device), torch.from_numpy(sb).to(device))
                yb_t = torch.from_numpy(yb).to(device)
                tot += float(tweedie_loss(yb_t, mu)) * len(batch)
                cnt += len(batch)
        model.train()
        return tot / cnt

    best_val = float("inf")
    for epoch in range(1, config.epochs + 1):
        model.train()
        perm = rng.permutation(n)
        total, seen = 0.0, 0
        t0 = time.time()

        for step, k in enumerate(range(0, n, config.batch)):
            batch = train_samples[perm[k:k + config.batch]]
            if len(batch) < 2:
                continue
            xb, yb, sb = make_batch(tables, batch, mask_rate=config.mask_rate, rng=rng)
            xb = torch.from_numpy(xb).to(device, non_blocking=True)
            yb = torch.from_numpy(yb).to(device, non_blocking=True)
            sb = torch.from_numpy(sb).to(device, non_blocking=True)

            # 近期样本权重：0.5 ** (距今/半衰期)
            rec = 0.5 ** ((max(train_origins) - batch[:, 1]) / config.half_life)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                mu = model(xb, sb)
                per_sample = tweedie_loss(yb, mu, reduction="none")
                w = torch.from_numpy(rec.astype(np.float32)).to(device)
                loss = (per_sample * w).sum() / w.sum()

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            total += loss.item() * len(batch)
            seen += len(batch)
            if config.smoke and step >= 20:
                break

        sched.step()
        val_loss = eval_val_loss()
        flag = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)
            flag = "  ← 保存最优"

        print(f"epoch {epoch:2d}/{config.epochs}  train={total/max(seen,1):.4f}  "
              f"val={val_loss:.4f}  {time.time()-t0:.0f}s{flag}")

    torch.save(model.state_dict(), last_path)
    print(f"\n最优模型：{best_path}")
    print(f"最后一轮：{last_path}")
    return best_path, last_path
