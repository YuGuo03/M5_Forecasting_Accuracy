"""统一加载 TCN 检查点，对任意 28 天窗口评估。"""

from pathlib import Path

import numpy as np

from ..models.tcn.features import HIST, FUT, make_batch, build_tables
from ..pre_process.loaders import load_evaluation
from .wrmsse import _check_window, score


def predict(model_path, tables, origin, device=None, batch_size=4096):
    import torch
    from ..models.tcn.network import TCN

    if origin < HIST or origin > tables["sales"].shape[1]:
        raise ValueError(f"d_{origin} 缺少所需的 {HIST} 天历史")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = TCN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    pred = np.empty((FUT, len(tables["sales"])), dtype=np.float32)
    with torch.no_grad():
        for k in range(0, pred.shape[1], batch_size):
            idx = np.arange(k, min(k + batch_size, pred.shape[1]))
            pairs = np.column_stack([idx, np.full(len(idx), origin)])
            x, _, scale = make_batch(tables, pairs, with_labels=False)
            mu = model(torch.from_numpy(x).to(device), torch.from_numpy(scale).to(device))
            pred[:, idx] = mu.cpu().numpy().T
    return np.clip(pred, 0, None)


def test_tcn(model_path: str | Path, sales_eval_path: str | Path, start_day=1914,
             end_day=1941, device=None, batch_size=4096, verbose=True):
    ids, sales, cal, prices = load_evaluation(sales_eval_path)
    _check_window(start_day, end_day, sales.shape[1])
    origin = start_day - 1
    tables = build_tables(sales[:, :origin], ids, cal)
    pred = predict(model_path, tables, origin, device, batch_size)
    return score(sales, ids, cal, prices, pred, start_day, end_day, verbose)
