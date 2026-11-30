"""GPMFS 的两准则适应度函数（论文 §3.2）。

程序由两个准则评估，并把两个准则的取值组合成一个“适应度元组” (C1, C2)，
而不是加权求和（论文 §3.2 的 (3)）。

- C1（AUC 近似，公式 6）：衡量分类能力。
      C1 = (1/|Min|) * Σ_{i∈Min} I(ProgOut_i, t)
      其中 t = max{ ProgOut_j : j∈Maj }，且
      I(ProgOut_i, t) = 1 当 ProgOut_i > t 且 ProgOut_i >= 0，否则 0。
- C2（分类清晰度，相关比，公式 7）：衡量程序区分两类的程度。
      C2 = sqrt( Σ_c N_c (μ_c - μ)^2 / Σ_c Σ_i (ProgOut_{ci} - μ)^2 )
"""

import numpy as np


def program_outputs(func, X):
    """向量化计算程序在所有样本上的输出，返回长度为 n_samples 的一维数组。

    当程序是一个常量（无特征依赖）时，编译后的函数会返回标量，这里将其
    广播到全部样本。
    """
    raw = np.asarray(func(*X.T), dtype=float)
    if raw.ndim == 0:
        raw = np.full(X.shape[0], float(raw))
    raw = np.broadcast_to(raw, (X.shape[0],))
    return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)


def _correlation_ratio(min_out, maj_out):
    """计算 C2：分类清晰度（相关比），取值范围 [0, 1]。"""
    n_min = min_out.size
    n_maj = maj_out.size
    total = np.concatenate([min_out, maj_out]) if n_min and n_maj else (
        min_out if n_min else maj_out)

    mu_min = float(np.mean(min_out)) if n_min else 0.0
    mu_maj = float(np.mean(maj_out)) if n_maj else 0.0
    mu = float(np.mean(total))

    # 组间平方和（公式 7 的分子）
    between_ss = n_min * (mu_min - mu) ** 2 + n_maj * (mu_maj - mu) ** 2
    # 总平方和（公式 7 的分母）
    total_ss = float(np.sum((total - mu) ** 2))

    if total_ss <= 1e-12:
        return 0.0
    return float(np.sqrt(between_ss / total_ss))


def evaluate_program(func, X, y, minority_label, majority_label):
    """对单个程序求值，返回 (C1, C2)。

    Parameters
    ----------
    func : callable
        由 deap gp.compile 编译得到的程序函数，可向量化求值。
    X : ndarray, shape (n_samples, n_features)
        训练特征。
    y : ndarray, shape (n_samples,)
        训练标签。
    minority_label, majority_label : int/float
        少数类与多数类的标签值。
    """
    # 向量化计算所有训练实例的输出
    outputs = program_outputs(func, X)

    min_mask = (y == minority_label)
    maj_mask = (y == majority_label)
    min_out = outputs[min_mask]
    maj_out = outputs[maj_mask]

    # C1：AUC 近似（公式 6）
    t = float(np.max(maj_out)) if maj_out.size else 0.0
    if min_out.size:
        c1 = float(np.mean((min_out > t) & (min_out >= 0.0)))
    else:
        c1 = 0.0

    # C2：分类清晰度（公式 7）
    c2 = _correlation_ratio(min_out, maj_out)

    return c1, c2
