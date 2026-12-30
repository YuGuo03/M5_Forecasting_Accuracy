"""训练和评测共享的路径；每次训练分配独立的结果目录。"""

from datetime import date
from pathlib import Path
import re


WORKSPACE = Path(__file__).resolve().parents[2]
PROJECT_ROOT = WORKSPACE.parent
DATA = PROJECT_ROOT / "data"
PROCESSED = WORKSPACE / "processed_data"
OUTPUTS = WORKSPACE / "outputs"
SALES_EVAL = DATA / "sales_train_evaluation.csv"

LGBM_BASELINE = "lightgbm_11feat"
LGBM_365D = "lightgbm_11feat_365d"
LGBM_CALENDAR = "lightgbm_14feat"
LGBM_HIERARCHICAL = "lightgbm_15feat"
LGBM_DIRECT = "lightgbm_74feat"
TCN_DEFAULT = "tcn_42ch"
TCN_SMOKE = "tcn_42ch_smoke"

# 旧目录只用于读取已有权重，不参与分配新目录。
_LEGACY = {
    LGBM_BASELINE: "2026_11_30_lightgbm_11feat_baseline_validation",
    LGBM_HIERARCHICAL: "2026_11_30_lightgbm_15feat_hierarchical_recursive",
    LGBM_DIRECT: "2026_12_15_lightgbm_74feat_direct_28d_cv_and_test",
    TCN_DEFAULT: "2026_12_08_tcn_42ch_default_checkpoints",
    TCN_SMOKE: "2026_12_08_tcn_42ch_smoke_test",
}
_LEGACY_WEIGHTS = {
    LGBM_BASELINE: {"latest": "lgbm_v1.txt"},
    LGBM_365D: {"latest": "lgbm_11feat_365d.txt"},
    LGBM_CALENDAR: {"latest": "lgbm_14feat.txt"},
    LGBM_HIERARCHICAL: {"latest": "lgbm_15feat.txt"},
    LGBM_DIRECT: {"latest": "lgbm_direct_1913.txt"},
    TCN_DEFAULT: {"best": "tcn_42ch_best.pt", "latest": "tcn_42ch_last.pt"},
    TCN_SMOKE: {"best": "tcn_42ch_smoke_best.pt", "latest": "tcn_42ch_smoke_last.pt"},
}
TCN_V2 = OUTPUTS / "2026_12_08_tcn_42ch_v2_anchor365_checkpoints"
TCN_V3 = OUTPUTS / "2026_12_08_tcn_42ch_v3_anchor28_checkpoints"


def _run_pattern(model):
    if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", model):
        raise ValueError(f"不合法的模型目录名：{model}")
    return re.compile(rf"(\d{{4}}_\d{{2}}_\d{{2}})_{model}_res_([1-9]\d*)")


def _runs(root, pattern):
    for folder in root.iterdir() if root.is_dir() else ():
        match = pattern.fullmatch(folder.name)
        if match and folder.is_dir():
            day, number = match.groups()
            yield day, int(number), folder


def create_run(model, *, run_date: date | None = None, run_number: int | None = None, outputs=None):
    """日期默认本机当天，同模型同天从 1 起递增。显式指定的编号也不覆盖已有目录。"""
    pattern = _run_pattern(model)
    if run_date is None:
        run_date = date.today()
    if not isinstance(run_date, date):
        raise TypeError("run_date 必须是 datetime.date")
    day = f"{run_date.year:04d}_{run_date.month:02d}_{run_date.day:02d}"
    if run_number is not None and (type(run_number) is not int or run_number < 1):
        raise ValueError("run_number 必须是正整数")
    root = OUTPUTS if outputs is None else Path(outputs)
    root.mkdir(parents=True, exist_ok=True)
    number = run_number
    if number is None:
        number = 1 + max((n for d, n, _ in _runs(root, pattern) if d == day), default=0)
    while True:
        folder = root / f"{day}_{model}_res_{number}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            if run_number is not None:
                raise
            number += 1


def _run_dirs(model, root):
    for _, _, folder in sorted(_runs(root, _run_pattern(model)), reverse=True):
        yield folder
    if model in _LEGACY:
        yield root / _LEGACY[model]


def find_run(model, *required, outputs=None):
    """查找包含指定产物的最近一次运行；没有新版产物时尝试旧归档。"""
    root = OUTPUTS if outputs is None else Path(outputs)
    return next((p for p in _run_dirs(model, root) if p.is_dir()
                 and all((p / name).is_file() for name in required)), None)


def require_run(model, *required):
    run = find_run(model, *required)
    if run is None:
        raise FileNotFoundError(f"{OUTPUTS} 下没有 {model} 的 {', '.join(required)}；请先训练或复制实验产物。")
    return run


def find_checkpoint(model, kind="latest", *, run_dir=None, required=(), outputs=None):
    """优先读取统一命名，兼容每个实验的旧文件名。显式目录不会向其他运行回退。"""
    legacy = _LEGACY_WEIGHTS.get(model, {}).get(kind)
    if legacy is None:
        raise ValueError(f"{model} 不提供 {kind} 模型")
    name = f"{kind}{Path(legacy).suffix}"
    root = OUTPUTS if outputs is None else Path(outputs)
    folders = (Path(run_dir),) if run_dir is not None else _run_dirs(model, root)
    for folder in folders:
        if all((folder / filename).is_file() for filename in required):
            for filename in (name, legacy):
                path = folder / filename
                if path.is_file():
                    return path
    return None


def require_checkpoint(model, kind="latest", **kwargs):
    path = find_checkpoint(model, kind, **kwargs)
    if path is None:
        location = kwargs.get("run_dir") or kwargs.get("outputs") or OUTPUTS
        raise FileNotFoundError(f"{location} 下没有可用的 {model} {kind} 模型；请先训练或复制实验产物。")
    return path
