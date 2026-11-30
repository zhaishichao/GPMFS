from config import datasetnames
from test.experiment_runner import run_experiment

if __name__ == '__main__':
    # GPMFS 超参数（论文 §4.3 默认值，可在此修改）
    gpmfs_params = dict(
        pop_size=1024,          # 种群大小
        n_gen=50,               # 进化代数
        cx_prob=0.8,            # 交叉概率
        mut_prob=0.2,           # 变异概率
        max_depth=10,           # 最大树深
        init_max_depth=6,       # ramped half-and-half 初始化的最大树深
        tournament_size=6,      # 锦标赛规模
        dominant_threshold=0.1,  # quasi-dominance 的 dominant threshold d
        size_preference_prob=0.9,  # 偏好小规模程序的概率
        const_range=(-1.0, 1.0),   # 随机常量取值范围
        elitism=True,           # 精英保留
        verbose=False,          # 是否打印进化日志
    )

    run_experiment(datasetnames, n_runs=2, gpmfs_params=gpmfs_params)
