"""GPMFS：多准则适应度评估与选择的遗传规划分类器（论文整体）。

实现 Pei 等 (2022) 提出的 Genetic Programming with Multi-criterion Fitness
Evaluation and Selection（GPMFS），用于高维不平衡二分类。

- 两准则适应度 (C1, C2)：见 fitness.py（论文 §3.2）。
- 三准则锦标赛选择：见 selection.py（论文 §3.3）。
- 参数设置：见论文 §4.3（pop=1024, gen=50, cx=0.8, mut=0.2, depth=10, ...）。

对外接口与 sklearn 分类器兼容：fit / predict / predict_proba。
"""

import random

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .fitness import evaluate_program, program_outputs
from .initialization import init_toolbox
from .selection import best_individual, three_criterion_tournament


class GPMFS(BaseEstimator, ClassifierMixin):
    """GPMFS 遗传规划分类器。

    Parameters
    ----------
    random_state : int or None, default=None
        随机种子，None 表示不设置（沿用全局随机）。
    pop_size : int, default=1024
        种群大小（论文 §4.3）。
    n_gen : int, default=50
        进化代数（论文 §4.3）。
    cx_prob : float, default=0.8
        交叉概率（论文 §4.3）。
    mut_prob : float, default=0.2
        变异概率（论文 §4.3）。
    max_depth : int, default=10
        进化过程中的最大树深（论文 §4.3）。
    init_max_depth : int, default=6
        ramped half-and-half 初始化时的最大树深。
    tournament_size : int, default=6
        锦标赛规模（论文 §4.3）。
    dominant_threshold : float, default=0.1
        quasi-dominance 的 dominant threshold d（论文 §4.3）。
    size_preference_prob : float, default=0.9
        第三步（C3 规模）中偏好小规模程序的概率；
        大规模程序以 1 - size_preference_prob 的概率被选中。
    const_range : tuple of float, default=(-1.0, 1.0)
        随机常量的取值范围。
    elitism : bool, default=True
        是否使用精英保留（论文 §4.3：复制最优程序到下一代）。
    verbose : bool, default=False
        是否打印进化日志。
    """

    def __init__(self, random_state=None,
                 pop_size=1024, n_gen=50, cx_prob=0.8, mut_prob=0.2,
                 max_depth=10, init_max_depth=6, tournament_size=6,
                 dominant_threshold=0.1, size_preference_prob=0.9,
                 const_range=(-1.0, 1.0), elitism=True, verbose=False):
        self.random_state = random_state
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.max_depth = max_depth
        self.init_max_depth = init_max_depth
        self.tournament_size = tournament_size
        self.dominant_threshold = dominant_threshold
        self.size_preference_prob = size_preference_prob
        self.const_range = tuple(const_range)
        self.elitism = elitism
        self.verbose = verbose

    # ====================== 进化 ======================

    def _evaluate(self, individuals):
        """对一组个体计算 (C1, C2) 二元适应度。"""
        for ind in individuals:
            func = self.toolbox.compile(expr=ind)
            ind.fitness.values = evaluate_program(
                func, self.X_train_, self.y_train_,
                self.minority_label_, self.majority_label_)

    def _generate_offspring(self, population):
        """生成下一代：三准则锦标赛选择 + 交叉/变异/复制 + 精英保留。"""
        offspring = []
        if self.elitism:
            offspring.append(self.toolbox.clone(best_individual(population)))

        while len(offspring) < self.pop_size:
            r = random.random()
            if r < self.cx_prob:
                # 交叉：两个父本 -> 两个子代
                p1 = three_criterion_tournament(
                    population, self.tournament_size,
                    self.dominant_threshold, self.size_preference_prob)
                p2 = three_criterion_tournament(
                    population, self.tournament_size,
                    self.dominant_threshold, self.size_preference_prob)
                c1, c2 = self.toolbox.mate(self.toolbox.clone(p1),
                                           self.toolbox.clone(p2))
                del c1.fitness.values, c2.fitness.values
                offspring.extend([c1, c2])
            elif r < self.cx_prob + self.mut_prob:
                # 变异：一个父本 -> 一个子代
                p = three_criterion_tournament(
                    population, self.tournament_size,
                    self.dominant_threshold, self.size_preference_prob)
                c, = self.toolbox.mutate(self.toolbox.clone(p))
                del c.fitness.values
                offspring.append(c)
            else:
                # 复制：直接保留一个父本
                p = three_criterion_tournament(
                    population, self.tournament_size,
                    self.dominant_threshold, self.size_preference_prob)
                offspring.append(self.toolbox.clone(p))

        return offspring[:self.pop_size]

    # ====================== 公共接口 ======================

    def fit(self, X, y):
        """在训练集上进化出一个 GP 分类器。

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if self.random_state is not None:
            random.seed(self.random_state)
            np.random.seed(self.random_state)

        unique, counts = np.unique(y, return_counts=True)
        if len(unique) != 2:
            raise ValueError("GPMFS 仅支持二分类数据集")
        self.majority_label_ = unique[int(np.argmax(counts))]
        self.minority_label_ = unique[int(np.argmin(counts))]
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        self.X_train_ = X
        self.y_train_ = y

        self.pset, self.toolbox = init_toolbox(
            self.n_features_in_, self.init_max_depth,
            self.max_depth, self.const_range)

        population = self.toolbox.population(n=self.pop_size)
        self._evaluate(population)

        for gen in range(self.n_gen):
            offspring = self._generate_offspring(population)
            self._evaluate(offspring)
            population = offspring
            if self.verbose and gen % 10 == 0:
                best = best_individual(population)
                print(f"gen {gen}: C1={best.fitness.values[0]:.4f} "
                      f"C2={best.fitness.values[1]:.4f} size={len(best)}")

        # 最终代的最优程序作为分类器（论文 §3.1）
        self.best_ = best_individual(population)
        self._compiled = self.toolbox.compile(expr=self.best_)
        return self

    def predict_score(self, X):
        """返回程序输出值 ProgOut（未经阈值截断）。"""
        X = np.asarray(X, dtype=float)
        return program_outputs(self._compiled, X)

    def predict(self, X):
        """按阈值 0 分类：ProgOut >= 0 -> 少数类，否则 -> 多数类。"""
        scores = self.predict_score(X)
        labels = np.where(scores >= 0.0,
                          self.minority_label_, self.majority_label_)
        return labels.astype(int)

    def predict_proba(self, X):
        """返回 (n_samples, 2) 的类别概率，列 0 对应标签 0、列 1 对应标签 1。

        程序输出 ProgOut 经 sigmoid 单调映射为少数类概率，
        从而保持 AUC 所需的排序不变。
        """
        scores = np.clip(self.predict_score(X), -30.0, 30.0)
        p_minority = 1.0 / (1.0 + np.exp(-scores))
        proba = np.empty((scores.shape[0], 2), dtype=float)
        if int(self.minority_label_) == 1:
            proba[:, 1] = p_minority
            proba[:, 0] = 1.0 - p_minority
        else:
            proba[:, 0] = p_minority
            proba[:, 1] = 1.0 - p_minority
        return proba
