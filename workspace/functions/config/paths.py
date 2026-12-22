"""训练和评测共享的实验目录。日期固定为产物归档日，跨天读取仍指向同一次实验。"""

from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
PROJECT_ROOT = WORKSPACE.parent
DATA = PROJECT_ROOT / "data"
PROCESSED = WORKSPACE / "processed_data"
OUTPUTS = WORKSPACE / "outputs"
SALES_EVAL = DATA / "sales_train_evaluation.csv"

LGBM_BASELINE = OUTPUTS / "2026_11_30_lightgbm_11feat_baseline_validation"
LGBM_HIERARCHICAL = OUTPUTS / "2026_11_30_lightgbm_15feat_hierarchical_recursive"
LGBM_DIRECT = OUTPUTS / "2026_12_15_lightgbm_74feat_direct_28d_cv_and_test"

# 默认训练和冒烟测试各用独立目录，保留初版及 V2、V3 权重归档。
TCN_DEFAULT = OUTPUTS / "2026_12_08_tcn_42ch_default_checkpoints"
TCN_SMOKE = OUTPUTS / "2026_12_08_tcn_42ch_smoke_test"
TCN_INITIAL = OUTPUTS / "2026_12_07_tcn_42ch_initial_checkpoint"
TCN_V2 = OUTPUTS / "2026_12_08_tcn_42ch_v2_anchor365_checkpoints"
TCN_V3 = OUTPUTS / "2026_12_08_tcn_42ch_v3_anchor28_checkpoints"
