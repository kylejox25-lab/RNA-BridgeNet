# OpenVaccine 双预训练特征与模型集成

项目训练指定的模型预测头与 stacking 集成分支：RibonanzaNet 与 ERNIE-RNA 特征拼接后不对称微调，使用 Linear、CNN、GNN 等模型头做五折 OOF，再按目标拟合集成模型并输出预测。模型头和集成头均可通过脚本路径选择。

在包含 `project/` 的根目录运行。所有路径相对于当前命令目录。每个阶段成功后会在 `--output-dir` 下写 `run.json`，后续阶段传同一个实验目录即可复用模型目录、特征选择和超参数。

```bash
python -m pip install -r requirements.txt
python project/run.py --help
```

如果本机把 XGBoost 放在 `.deps` 中，在 PowerShell 中先执行：

```powershell
$env:PYTHONPATH="$PWD\.deps"
```

## 快速开始

默认教师为 `model.linear`、`model.cnn`、`model.gnn`，使用 `concat` 输入，由 RibonanzaNet 微调和冻结的 ERNIE-RNA 缓存拼接。

```bash
# 训练三个模型头（五折）
python project/run.py --stage train --output-dir runs/ensemble

# 拟合集成模型；默认使用全部基教师
python project/run.py --stage fit --output-dir runs/ensemble \
  --ensemble model.ensemble.kmeans_ridge

# 生成提交
python project/run.py --stage predict --output-dir runs/ensemble
```

也可以一步运行：

```bash
python project/run.py --stage all --output-dir runs/ensemble \
  --ensemble model.ensemble.kmeans_ridge
```

## 阶段

| 阶段 | 工作 |
|---|---|
| `train` | 训练 `--heads` 中指定的所有模型；已完整训练的目录直接复用 |
| `fit` | 从已有 OOF 拟合集成模型，生成诊断表和 `analysis.png` |
| `predict` | 用集成模型预测测试集，写 `submission.csv` |
| `all` | 依次执行以上三个阶段 |

`fit` 只使用 `SN_filter=1` 的 OOF 样本；验证指标同时报告 clean、all、snr1 和 noisy 子集，模型选择主要看 `val_clean`。数据默认使用 Q1 误差加权训练。

## 模型接口

预测头通过 **Python 模块或 `.py` 文件**指定，不再使用内部代号：

```bash
python project/run.py --stage train --output-dir runs/ensemble \
  --heads model.linear model.cnn model.gnn model.mlp
```

`--heads` 支持两类写法：

- 模块路径：`model.linear`、`model.mlp`；
- 文件路径：`project/model/mlp.py`（相对当前命令目录，配置中会保存为绝对路径）。

每个头文件需要提供 `Model` 类，构造接口接受 `in_dim`：

```python
class Model(nn.Module):
    def __init__(self, in_dim=256, **options):
        ...

    def forward(self, x):
        # x: [B, L, in_dim], output: [B, L, 5]
        ...
```

如果 `Model` 暴露 `relations` 属性，`Regressor` 会调用 `head(x, batch)` 并传入 pairing/BPP；否则调用 `head(x)`。GNN 头就是这种接口。

当前仓库中的可选头文件：

- `model/linear.py`
- `model/cnn.py`
- `model/gnn.py`
- `model/mlp.py`
- `model/lstm.py`
- `model/transformer.py`
- `model/gnn_lstm.py`

`model.mlp` 等文件本身可直接通过 `--heads` 加载。每个头文件使用模块路径或文件路径均可，但同一次运行中头名不能重复。

旧版以 `linear`、`cnn`、`gnn` 这类纯名称保存的 `run.json`、checkpoint 和 `stack/config.json` 不兼容新的 head 路径字段；旧权重需要迁移或重新训练。

### 头超参数

用 `--head-options` 传入 JSON，键与 `--heads` 中的路径一致：

```bash
python project/run.py --stage train --output-dir runs/ensemble \
  --heads model.linear model.cnn model.gnn model.mlp \
  --head-options '{"model.cnn":{"hidden":64},"model.gnn":{"hidden":128,"depth":2},"model.mlp":{"hidden":64,"depth":2}}'
```

未指定时使用各头文件的模型默认值。

### 特征选择

`--features` 保留三个接口，默认使用双预训练特征拼接和不对称微调：

| 值 | 含义 |
|---|---|
| `concat`（默认） | RibonanzaNet 256 维与冻结的 ERNIE-RNA 768 维拼接为 1024 维 |
| `ribo` | 只使用 RibonanzaNet |
| `ernie` | 只使用 ERNIE-RNA 缓存，经过可训练的 768→256 投影 |

## 集成头

`--ensemble` 选择最终集成头脚本。内置脚本位于 `model/ensemble/`：

| 方法 | 含义 |
|---|---|
| `model.ensemble.mean` | 模型预测等权平均 |
| `model.ensemble.ridge` | 每个目标拟合全局 Ridge |
| `model.ensemble.ridge_xgb` | 在 Ridge 上拟合 XGBoost 残差 |
| `model.ensemble.kmeans_ridge` | 按模型预测模式聚类后，每簇拟合 Ridge（默认） |
| `model.ensemble.kmeans_ridge_xgb` | 分簇 Ridge 后拟合交叉拟合残差 XGBoost |

每个集成头脚本暴露 `METHOD`，由 stacking 引擎调用对应算法。`fit` 会输出当前可计算的融合方法到 `scores.csv`。

`--ensemble-models` 指定参与集成的基模型，无需重新训练：

```bash
python project/run.py --stage fit --output-dir runs/ensemble \
  --ensemble-models model.linear model.cnn --ensemble model.ensemble.ridge
```

省略时使用 `--heads` 中的全部模型。`predict` 会按 `stack/config.json` 中保存的模型集合进行推理；如果权重目录迁移，可以用 `--head-dirs` 按集成模型顺序覆盖路径：

```bash
python project/run.py --stage predict --output-dir runs/ensemble \
  --head-dirs new/linear new/cnn
```

## 目录和文件

默认目录位于 `--output-dir` 下：

| 路径 | 内容 |
|---|---|
| `<head-name>/` | 该模型头的五折权重、OOF、配置；默认名称为模块名最后一段 |
| `stack/` | 集成模型、OOF、诊断表、`config.json` |
| `submission.csv` | 最终预测 |
| `holdout/` | 设置 `--holdout` 时的独立验证结果 |
| `run.json` | 实验配置，供后续阶段复用 |

`<head-name>/fold_f/` 中保存每折的 `best.pt`、`history.csv`、`metrics.json` 和 `oof.csv`。每折模型按 `val_clean` 保存最优 checkpoint。

关键诊断输出：

- `stack/scores.csv`：各模型和融合方法的 clean OOF MCRMSE；
- `stack/ranked_scores.csv`：按 MCRMSE 排序的结果；
- `stack/analysis_summary.json`：最佳方法、样本数量和评分目标摘要；
- `stack/fold_scores.csv`、`stack/position_scores.csv`；
- `stack/clusters.csv`、`stack/ridge_weights.csv`、`stack/xgb_importance.csv`；
- `stack/error_correlations.csv`：教师残差相关性；
- `stack/analysis.png`：指标柱状图与误差相关性热图。

## 消融实验接口

- 换模型：`--heads` 或 `--ensemble-models`；
- 换特征：`--features concat/ribo/ernie`；
- 换结构：通过 `--heads model.mlp`、`model.lstm` 等；
- 改结构超参数：`--head-options`；
- 换集成方法：`--ensemble`；
- 换训练预算：`--epochs`、`--freeze-epochs`、学习率、batch/accum；
- 独立验证：`--holdout 0..4`；
- 复用/替换模型目录：`--head-dirs`。

修改 `--features`、head 选项、`--seed` 或 `--holdout` 后，不要复用旧基模型目录；程序会检查配置文件并提示不一致。使用新的实验目录更稳妥。

## 测试

在项目目录下运行：

```bash
python test_pipeline.py
```

测试使用合成数据和轻量编码器，覆盖模型训练、指定模型集成、预测复现、头文件加载和独立验证路径。
