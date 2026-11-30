"""GPMFS 的种群初始化与 toolbox 构建（论文 §4.3）。

- 终点集：数据集的全部特征（x0, x1, ...）与一个随机常量（ephemeral constant）。
- 函数集：+、-、×、保护除法、If（见 operators.py）。
- 初始化方式：ramped half-and-half。
- 进化算子：单点交叉（cxOnePoint）与子树变异（mutUniform），
  并用 staticLimit 限制树高不超过 max_depth。
"""

import operator
from functools import partial

import numpy as np
from deap import base, creator, gp, tools

from .operators import FUNCTIONS


def _ramped_half_and_half(pset, min_depth, max_depth):
    """返回一个每次调用生成一棵树的工厂函数，实现 Koza 的 ramped half-and-half。

    深度从 min_depth 递增到 max_depth，每个深度交替使用 full 与 grow 方法
    （deap 1.4 已移除内置的 genRampedHalfAndHalf，这里自行实现）。
    """
    state = {'method': gp.genFull, 'depth': min_depth}

    def generate():
        tree = state['method'](pset, state['depth'], state['depth'])
        if state['method'] is gp.genFull:
            state['method'] = gp.genGrow
        else:
            state['method'] = gp.genFull
            state['depth'] += 1
            if state['depth'] > max_depth:
                state['depth'] = min_depth
        return tree

    return generate


def init_pset(arity, const_range=(-1.0, 1.0)):
    """构建原语集合 pset。

    Parameters
    ----------
    arity : int
        特征数量，决定终点集中的特征个数 x0 ~ x_{arity-1}。
    const_range : tuple of float
        随机常量的取值范围。
    """
    pset = gp.PrimitiveSet("MAIN", arity, prefix="x")
    for func, n_args in FUNCTIONS.items():
        pset.addPrimitive(func, n_args)
    pset.addEphemeralConstant(
        "rand", partial(np.random.uniform, const_range[0], const_range[1]))
    return pset


def init_toolbox(arity, init_max_depth=6, max_depth=10, const_range=(-1.0, 1.0)):
    """构建 toolbox（包含个体、种群、交叉、变异等算子）。

    Parameters
    ----------
    arity : int
        特征数量。
    init_max_depth : int
        ramped half-and-half 初始化时的最大树深。
    max_depth : int
        进化过程中允许的最大树深（论文 §4.3 设为 10）。
    const_range : tuple of float
        随机常量的取值范围。
    """
    pset = init_pset(arity, const_range)

    # 适应度与个体（只创建一次，避免重复创建告警）
    # 二元适应度 (C1, C2)，二者均最大化。
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0, 1.0))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    # ramped half-and-half 初始化
    toolbox.register("expr", _ramped_half_and_half(pset, 1, init_max_depth))
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    # 遗传算子：单点交叉 + 子树变异，树高限制 max_depth
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    toolbox.decorate("mate", gp.staticLimit(
        key=operator.attrgetter("height"), max_value=max_depth))
    toolbox.decorate("mutate", gp.staticLimit(
        key=operator.attrgetter("height"), max_value=max_depth))

    return pset, toolbox
