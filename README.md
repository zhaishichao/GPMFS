# GPMFS

Pei et al. (2022) 提出的 **GPMFS**（Genetic Programming with Multi-criterion Fitness
Evaluation and Selection）的 Python 实现，用于高维不平衡二分类。

> 论文：*High-Dimensional Unbalanced Binary Classification by Genetic Programming
> with Multi-Criterion Fitness Evaluation and Selection*, Evolutionary Computation 30(1): 99–129.

## 环境

- Python 3.9+（开发环境为 conda 环境 `zsc`，Python 3.14，含 deap 1.4.4）
- 依赖：`deap`、`numpy`、`scipy`、`pandas`、`scikit-learn`

## 项目结构

```
gpmfs/                 # GPMFS 实现包
├── gpmfs.py           # GPMFS 分类器（fit/predict/predict_proba）   [论文 §3.1]
├── fitness.py         # 两准则适应度 (C1, C2)                        [论文 §3.2]
├── selection.py       # 三准则锦标赛选择 + quasi-dominance          [论文 §3.3]
├── initialization.py  # 原语集 + ramped half-and-half + toolbox      [论文 §4.3]
└── operators.py       # + - × ÷(保护除法) If 原语（向量化）          [论文 §4.3]
config/                # 参数与实验配置（25 数据集、指标、路径）
data_preprocess/       # 数据加载与划分（复制自 FCDE）
metric/                # 评价指标 F-measure / G-mean / AUC（复制自 FCDE）
datasets/dat/          # 25 个 KEEL 数据集
test/
├── experiment_runner.py
└── test_gpmfs/test_gpmfs.py
```

## 运行

```bash
python -m test.test_gpmfs.test_gpmfs
```

或在 PyCharm 中将项目根目录设为 sources root 后，直接运行
`test/test_gpmfs/test_gpmfs.py`。

结果保存到 `results/gpmfs/`：每个数据集一份 `*.csv`（各次运行的 F-measure / G-mean / AUC），
以及汇总表 `mean_gpmfs.csv`。

## 参数

GPMFS 全部超参数默认值取自论文 §4.3：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `pop_size` | 1024 | 种群大小 |
| `n_gen` | 50 | 进化代数 |
| `cx_prob` | 0.8 | 交叉概率 |
| `mut_prob` | 0.2 | 变异概率 |
| `max_depth` | 10 | 最大树深 |
| `init_max_depth` | 6 | ramped half-and-half 初始化的最大树深 |
| `tournament_size` | 6 | 锦标赛规模 |
| `dominant_threshold` | 0.1 | quasi-dominance 的 dominant threshold d |
| `size_preference_prob` | 0.9 | 偏好小规模程序的概率（C3 规模准则） |
| `const_range` | (-1.0, 1.0) | 随机常量取值范围 |
| `elitism` | True | 精英保留 |

参数可在 `test/test_gpmfs/test_gpmfs.py` 中作为变量修改，或在
`config/parameter_config.py` 中修改默认值。

## 说明

- **GPMFS 本身即分类器**：GP 程序输出 `ProgOut(x)` 与阈值 0 比较（`>= 0` 判为少数类），
  因此测试流程为 `加载 → 划分 → GPMFS.fit → predict → 指标`，无需下游 KNN/DT/SVM。
- **两准则适应度** `(C1, C2)` 不加权求和，而是作为元组交给三准则锦标赛选择：
  C1（AUC 近似）→ C2（分类清晰度，带 quasi-dominance 容差）→ C3（程序规模）。
- 论文原文中第三步关于程序规模的文字（"…and Rad < 1…"）在 PDF 中模糊，
  这里按论文所述意图实现为「偏好小规模程序，但给大规模程序一个较小概率
  （`size_preference_prob=0.9`）」。
- 数据划分沿用 FCDE 框架约定（每轮 `random_state=42+i`），与论文「固定训练/测试划分」
  略有差异，便于与 FCDE 中其它方法的结果对比。
