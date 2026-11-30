"""GPMFS 的 GP 原语（论文 §4.3）。

函数集包含 4 个算术运算符（+、-、×、保护除法 ÷）与条件函数 If。
所有原语均按 numpy 数组逐元素实现，从而可以对整批训练/测试实例
一次性向量化求值。

- 保护除法：除数为 0 时返回 0（论文 §4.3）。
- If 函数：第一个参数为负时返回第二个参数，否则返回第三个参数（论文 §4.3）。
"""

import operator

import numpy as np


def protected_div(left, right):
    """保护除法：除数为 0（或结果非有限）时返回 0。"""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        x = np.divide(left, right)
        if isinstance(x, np.ndarray):
            x = np.where(np.isfinite(x), x, 0.0)
        elif not np.isfinite(x):
            x = 0.0
    return x


def if_func(condition, then_branch, else_branch):
    """条件函数 If：第一个参数为负时返回第二个参数，否则返回第三个参数。"""
    return np.where(condition < 0, then_branch, else_branch)


# 函数集（与论文 §4.3 一致）：+、-、×、÷、If
FUNCTIONS = {
    operator.add: 2,   # +
    operator.sub: 2,   # -
    operator.mul: 2,   # ×
    protected_div: 2,  # 保护除法 ÷
    if_func: 3,        # If
}
