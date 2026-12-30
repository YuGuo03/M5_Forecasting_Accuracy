"""训练验证和最终测试共用的 TCN 推理。"""

import json
from pathlib import Path

import numpy as np

from ..models.tcn.features import HIST, FUT, make_batch


def predict(model_path, tables, origin, device=None, batch_size=4096):
    import torch
    from ..models.tcn.network import TCN

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config_path = Path(model_path).parent / "config.json"
    network = json.loads(config_path.read_text(encoding="utf-8")).get("network", {}) if config_path.is_file() else {}
    model = TCN(**network).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return predict_model(model, tables, origin, device, batch_size)


def predict_model(model, tables, origin, device, batch_size):
    import torch

    if origin < HIST or origin > tables["sales"].shape[1]:
        raise ValueError(f"d_{origin} 缺少所需的 {HIST} 天历史")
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
