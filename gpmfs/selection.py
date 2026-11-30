"""GPMFS 的三准则锦标赛选择（论文 §3.3）。

依次考虑三个准则：C1（首要）→ C2（带 quasi-dominance 容差）→ C3（程序规模）。
在锦标赛中按如下步骤选出胜者：

  Step 1：选出 C1 值最高的程序（Prog_c1）；
  Step 2：在 Prog_c1 中找出 C2 值最高的程序 p_d，计算其 quasi-dominating 集
          Prog_c2 = { p | C2(p) >= (1-d) * C2(p_d) }；
  Step 3：
      - |Prog_c2| == 1 -> 该程序为胜者；
      - |Prog_c2| == 2 -> 比较两程序规模（C3），偏好小规模程序，
                          但给予大规模程序一个小概率；
      - |Prog_c2| > 2  -> 随机取两个，再退化为第二种情况。

quasi-dominance（论文 §3.3(2)）：d 为 dominant threshold，论文 §4.3 设 d=0.1。
"""

import random


def individual_key(ind):
    """排序用 key：C1 降序、C2 降序、规模升序（即最大化 C1/C2，最小化规模）。"""
    return (-ind.fitness.values[0], -ind.fitness.values[1], len(ind))


def best_individual(population):
    """返回种群中“最优”个体（C1 首要、C2 其次、规模最小）。"""
    return min(population, key=individual_key)


def _select_by_size(p1, p2, size_preference_prob):
    """第三步：按程序规模（C3）在两个程序中选一个。

    论文原文中该步的文字描述（"Rad < 1"）在 PDF 中模糊，此处按论文所述意图
    "偏好小规模程序，但给大规模程序一个小概率"实现：
    - 规模相同 -> 等概率随机；
    - 规模不同 -> 以 size_preference_prob 的概率选择小规模程序，
                  以 1 - size_preference_prob 的概率选择大规模程序。
    """
    size1, size2 = len(p1), len(p2)
    if size1 == size2:
        return p1 if random.random() < 0.5 else p2
    smaller, larger = (p1, p2) if size1 < size2 else (p2, p1)
    if random.random() < size_preference_prob:
        return smaller
    return larger


def three_criterion_tournament(population, tournament_size=6,
                               dominant_threshold=0.1, size_preference_prob=0.9):
    """三准则锦标赛选择，返回一个胜者（论文 §3.3 / Algorithm 2）。"""
    tour = random.sample(population, min(tournament_size, len(population)))

    # Step 1：C1 最高
    c1_best = max(ind.fitness.values[0] for ind in tour)
    prog_c1 = [ind for ind in tour if ind.fitness.values[0] == c1_best]
    if len(prog_c1) == 1:
        return prog_c1[0]

    # Step 2：C2 最高 -> quasi-dominating 集
    p_d = max(prog_c1, key=lambda ind: ind.fitness.values[1])
    c2_d = p_d.fitness.values[1]
    threshold = (1.0 - dominant_threshold) * c2_d
    prog_c2 = [ind for ind in prog_c1 if ind.fitness.values[1] >= threshold]

    # Step 3：按规模（C3）决策
    if len(prog_c2) == 1:
        return prog_c2[0]
    if len(prog_c2) == 2:
        p1, p2 = prog_c2[0], prog_c2[1]
    else:
        p1, p2 = random.sample(prog_c2, 2)
    return _select_by_size(p1, p2, size_preference_prob)
