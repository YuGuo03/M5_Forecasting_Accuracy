# M5 实验入口

从仓库根目录、`workspace/` 或 `workspace/scripts/` 启动 Jupyter。每个 notebook 从自己的导入单元开始运行，可以使用全新内核。

## 换机器时

1. 保持仓库根目录下的 `data/` 与 `workspace/` 同级。将 Kaggle 的两个销量 CSV、日历、价格和提交样例放入 `data/`。
2. 安装 Jupyter、NumPy、pandas、Matplotlib 和 LightGBM。TCN 还需要支持 `torch.amp` 的 PyTorch。
3. 若没有 `workspace/processed_data/`，先运行 [preprocess.ipynb](scripts/preprocess.ipynb)。若要复用已训练的模型，另行复制 `workspace/outputs/` 并保留日期目录名。原始数据、派生数据和模型都被 Git 忽略。

所有实验目录在 [config/paths.py](functions/config/paths.py) 维护。重新训练会更新对应目录中的同名文件。测试已保存的权重可直接使用 [test_all_models.ipynb](scripts/test_all_models.ipynb)，按需运行对应模型的单元格。

## LightGBM

| 入口 | 用途 |
|---|---|
| [try_lightgbm_11feat](scripts/try_lightgbm_11feat.ipynb) | 180 天基线，保存模型、验证预测和特征重要性 |
| [try_lightgbm_11feat_365d](scripts/try_lightgbm_11feat_365d.ipynb) | 365 天窗口对照实验 |
| [try_lightgbm_14feat](scripts/try_lightgbm_14feat.ipynb) | 增加 3 个日历特征 |
| [try_lightgbm_15feat](scripts/try_lightgbm_15feat.ipynb) | 层级聚合与递归预测 |
| [try_lightgbm_74feat](scripts/try_lightgbm_74feat.ipynb) | 直接预测 28 天，四折验证、重训和模型复用 |

递归实验在 11 特征基线文件存在时自动加入对照。14 特征和 365 天对照实验沿用原设置，只做验证。

## TCN

| 入口 | 用途 |
|---|---|
| [try_TCN_42ch](scripts/try_TCN_42ch.ipynb) | 正式训练，写入默认检查点目录 |
| [try_TCN_smoke](scripts/try_TCN_smoke.ipynb) | 两个训练起点、默认 1 轮，单独保存 |
| [try_TCN_v2_anchor365](scripts/try_TCN_v2_anchor365.ipynb) | 只读验证 V2 的 best 和 last 权重 |
| [try_TCN_v3_anchor28](scripts/try_TCN_v3_anchor28.ipynb) | 只读验证 V3 的 best 和 last 权重 |

## 公共代码

`functions/pre_process/` 负责读表和基础特征，`functions/models/` 按模型拆分，`functions/evaluation/` 负责离线评估和 WRMSSE。历史输出可能使用旧版权重窗口，重新评分以当前代码为准。

从仓库根目录运行单元测试。

```shell
python -m unittest discover -s workspace/functions/tests -v
```
