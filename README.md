# M5 Forecasting Accuracy · 未来 28 天的商品销量预测

一家店的某款牛奶，下周一能卖多少盒？四周后的周一呢？这个项目用 [Kaggle M5 Accuracy 竞赛](https://www.kaggle.com/competitions/m5-forecasting-accuracy)的沃尔玛数据，为 **30,490 个商品与门店组合**分别预测未来 **28 天**的每日销量，一共给出 **853,720 个预测值**。

**目前成绩最好的是直接预测未来 28 天的 LightGBM，最终测试 WRMSSE 为 0.58736。** 它的分数比表现最好的递归模型（0.74324）低 **21.0%**。两种方法的区别在于：递归预测会把前几天的预测值用于后续计算，直接预测则不需要。

## 怎么读模型名称和分数？

**LightGBM** 是一种用决策树做预测的模型。它读取一张表，每一行对应某家店、某件商品和一个要预测的日期。表中用来预测销量的每个输入变量叫作一个**特征**。例如，「7 天前卖了多少件」和「目标日是星期几」各算一个特征。

**15 列输入**就是 15 个特征：11 列基础销量与日历信息，加 4 列门店、部门和品类的销量统计。**74 列输入**还包括商品多久卖一次、卖出时通常卖多少、价格如何变化等。**TCN（时间卷积网络）**则按时间顺序读取数据，42 个通道表示每天有 42 列输入。

WRMSSE 是比赛的评分指标，**越低越好**。它既考察每家店每件商品的销量，也考察整家店、整个品类等汇总销量。下表的训练天数是用作训练目标的销量覆盖了多少天；所有模型都预测未来 28 天。

| 模型与主要输入 | 训练天数 | 预测方式 | 验证 WRMSSE | 最终测试 WRMSSE |
|---|---:|---|---:|---:|
| [LightGBM：基础销量与日历（11 列）](workspace/scripts/lightgbm/try_lightgbm_11feat.ipynb) | 180 | 递归 | 0.71500 | 0.74345 |
| [LightGBM：基础销量与日历（11 列）](workspace/scripts/lightgbm/try_lightgbm_11feat_365d.ipynb) | 365 | 递归 | 0.68376 | 0.78567 |
| [LightGBM：增加月历信息（14 列）](workspace/scripts/lightgbm/try_lightgbm_14feat.ipynb) | 180 | 递归 | 0.70788 | 0.77218 |
| [LightGBM：增加汇总销量（15 列）](workspace/scripts/lightgbm/try_lightgbm_15feat.ipynb) | 365 | 递归 | 0.60284 | 0.74324 |
| [**LightGBM：历史销量、日历与价格等（74 列）**](workspace/scripts/lightgbm/try_lightgbm_74feat.ipynb) | 1,120 | 直接 | **0.59715** | **0.58736** |
| [TCN：每日销量与日历等（42 通道）](workspace/scripts/tcn/try_TCN_42ch.ipynb) | 1,540 | 直接 | | |

> **TCN 备注：** 分数暂留空，待完整训练和最终测试运行结束后补填。当前排名只比较已有成绩的模型。

作为参照，最好的简单方法是把最近一周的销量重复四遍，验证得分 **0.86970**，最终测试得分 **0.84702**。[模型与实验报告](models_reports.md)列出了四种简单方法、全部模型和各组对照实验的成绩。

## 表现最好的模型做对了什么？

**它不用前几天的预测值来推算后几天，同时保留了商品销售规律的信息。** 以预测第 8 天为例：

| 预测方式 | 第 8 天的输入从哪里来？ |
|---|---|
| 递归预测 | 先预测第 1 天，再把这个预测值当作第 8 天的「7 天前销量」。如果前面估高了，后面也可能跟着偏高。 |
| 直接预测 | 只使用预测开始时已知的真实销量，如最近 28 天均值，再结合第 8 天的星期、价格等信息。第 1 天的预测不会进入第 8 天的输入。 |

**只换预测方式并没有让分数变好。** 用同一批训练记录和相同的树参数做对照，正式验证中，使用 15 列输入的递归模型得 **0.63144**；改成直接预测并保留同类输入，分数升到 **0.67040**；同样直接预测，换成完整的 74 列输入，才降到 **0.61892**。这组实验固定了训练条件，所以分数与上面的正式模型不同。

其中，证据最一致的一组输入是**商品有多常卖出去、卖出时通常卖多少**。例如，两件商品过去 28 天都卖了 28 件，一个每天卖 1 件，另一个只卖过两次、每次 14 件。只看日均销量，两者完全一样。

![在同一个直接预测模型上，加入有销量日的平均销量后，两个验证期的 WRMSSE 分别降低 0.02249 和 0.02216；四项一起加入的降幅更大。](workspace/outputs/figures/sales-features.png)

反过来，从完整模型中去掉这组信息，两个验证期的分数都变差。详见[对照实验与逐日销量图](models_reports.md#为什么直接预测模型得分更低)。

## 训练、验证和最终测试

`d_1913` 表示数据中的第 1,913 天。LightGBM 和 TCN 使用相同的日期划分。

| 阶段 | 销量日期 | 用途 |
|---|---|---|
| 训练 | 截至 `d_1913` | 用历史销量训练模型。 |
| 验证 | `d_1914–d_1941` | 预测这 28 天，按 WRMSSE 选择 LightGBM 的训练设置或 TCN 的训练轮数。 |
| 重训 | 截至 `d_1941` | 纳入验证期销量，按选定设置从头训练。 |
| 最终测试 | `d_1942–d_1969` | 用重训后的模型预测，真实销量只用于评分。 |

## 快速开始

### 1. 准备数据

把下列四份文件放入仓库根目录的 `data/`。前三份来自 [Kaggle 数据页](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)，最后一份来自[主办方公布的赛后数据](https://drive.google.com/file/d/1Bj7Xj15yn4j6-BM_mpSmOVTV0c2ihEdo/view)。

| 文件 | 用途 |
|---|---|
| `calendar.csv` | 日期、星期、节日和食品补助发放信息 |
| `sell_prices.csv` | 直接预测的 LightGBM 使用周售价；所有模型评分时都用它计算销售额权重 |
| `sales_train_evaluation.csv` | 截至 `d_1941` 的销量，用于训练、验证和重训 |
| `sales_test_evaluation.csv` | `d_1942–d_1969` 的真实销量，仅用于最终评分 |

### 2. 启动 JupyterLab

在仓库根目录运行：

```bash
python -m pip install jupyter numpy pandas matplotlib lightgbm
python -m jupyter lab
```

### 3. 运行一个模型

打开笔记本，从上到下运行所有单元。正式训练直接读取原始数据，不需要先运行预处理笔记本。

| 目的 | 笔记本 | 环境 |
|---|---|---|
| 熟悉流程 | [使用 180 天记录的基础 LightGBM](workspace/scripts/lightgbm/try_lightgbm_11feat.ipynb) | CPU 即可 |
| 复现当前最佳成绩 | [直接预测的 LightGBM](workspace/scripts/lightgbm/try_lightgbm_74feat.ipynb) | CPU 即可 |
| 训练时间卷积网络 | [TCN](workspace/scripts/tcn/try_TCN_42ch.ipynb) | 建议使用 NVIDIA GPU 和支持 CUDA 的 [PyTorch](https://pytorch.org/get-started/locally/) |

## 复现对照实验

先运行[使用汇总销量的递归模型](workspace/scripts/lightgbm/try_lightgbm_15feat.ipynb)和[直接预测模型](workspace/scripts/lightgbm/try_lightgbm_74feat.ipynb)。下列笔记本默认读取最近完成的训练结果；也可设置 `DIRECT_RUN` 指定直接预测模型的训练目录，分层诊断还可设置 `RECURSIVE_RUN`。

| 想回答的问题 | 笔记本 |
|---|---|
| 总分差在哪些层级？前几天的预测误差会传到后面吗？ | [分层与回填诊断](workspace/scripts/find_advantages/diagnose_gap.ipynb) |
| 训练样本和参数相同时，换预测方式、加销售频率等信息各有什么影响？ | [同样本对照与增加特征](workspace/scripts/find_advantages/compare_matched.ipynb) |
| 去掉价格、预测距离或分组趋势后，分数如何变化？ | [逐项对照](workspace/scripts/find_advantages/ablate_direct.ipynb) |
| 历史销量特征、训练天数和样本数分别有多大影响？ | [历史销量与训练范围](workspace/scripts/find_advantages/key_designs.ipynb) |

### 重新生成报告图片

打开[绘图笔记本](workspace/scripts/common/visualize_results.ipynb)，运行初始化单元，再按需运行下面两部分。绘图只读取已有结果，不会重新训练模型。生成的 PNG 会覆盖 `workspace/outputs/figures/` 中的同名图片。

| 图片 | 需要的数据 |
|---|---|
| [最终测试逐日销量](workspace/outputs/figures/daily-sales.png) | 两个 LightGBM 模型（15 列、74 列）的最终测试预测、商品与门店标识及最终期真实销量 |
| [销售规律对预测的影响](workspace/outputs/figures/sales-features.png) | [同样本对照](workspace/scripts/find_advantages/compare_matched.ipynb)中销售活跃度细分实验的分数 |

## 查看运行结果

每次训练在 `workspace/outputs/` 下新建一个目录。同一天重复运行会自动编号；也可在笔记本中指定 `RUN_DATE` 和 `RUN_NUMBER`。

| 想看什么 | 文件 |
|---|---|
| 验证和最终测试总分 | `run_summary.json` |
| 候选设置和选出的设置 | `search_config.json`、`best_config.json` |
| 训练过程与各次验证分数 | `training_log.csv`、`validation_log.csv` |
| 逐日预测和分层分数 | `pred_<首日>_<末日>.csv`、`scores_<首日>_<末日>.json`；最终测试结果在 `final_test/` 下 |
| 重训后的模型和配置 | `latest.txt`（LightGBM）、`latest.pt`（TCN）、`config.json` |

已有模型时，可打开[最终测试笔记本](workspace/scripts/common/final_test.ipynb)，把 `SOURCE` 设为训练目录、配置或模型文件。默认只导出预测；如需评分，将 `TRUTH_CSV` 指向 `data/sales_test_evaluation.csv`。自备真实销量表时，请提供这 28 天的销量，以及商品和门店标识或唯一的 `id`。

[训练与实验笔记本](workspace/scripts/)按用途分组，[公共代码](workspace/functions/)包含数据处理、模型、评分器和测试。在仓库根目录运行单元测试：

```bash
python -m unittest discover -s workspace/functions/tests -v
```
