"""GPMFS 超参数默认值（论文 §4.3），以变量/属性形式给出，便于修改。"""


class GPMFSParameterConfig:
    """GPMFS 超参数配置，默认值取自论文 §4.3。"""

    def __init__(self,
                 pop_size=1024,          # 种群大小
                 n_gen=50,               # 进化代数
                 cx_prob=0.8,            # 交叉概率
                 mut_prob=0.2,           # 变异概率
                 max_depth=10,           # 最大树深
                 init_max_depth=6,       # ramped half-and-half 初始化的最大树深
                 tournament_size=6,      # 锦标赛规模
                 dominant_threshold=0.1,  # quasi-dominance 的 dominant threshold d
                 size_preference_prob=0.9,  # 偏好小规模程序的概率（C3 规模准则）
                 const_range=(-1.0, 1.0),  # 随机常量取值范围
                 elitism=True,           # 是否使用精英保留
                 verbose=False):         # 是否打印进化日志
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

    def as_dict(self):
        """返回不含 random_state 的参数字典，便于构建 GPMFS 分类器。"""
        return {
            'pop_size': self.pop_size,
            'n_gen': self.n_gen,
            'cx_prob': self.cx_prob,
            'mut_prob': self.mut_prob,
            'max_depth': self.max_depth,
            'init_max_depth': self.init_max_depth,
            'tournament_size': self.tournament_size,
            'dominant_threshold': self.dominant_threshold,
            'size_preference_prob': self.size_preference_prob,
            'const_range': self.const_range,
            'elitism': self.elitism,
            'verbose': self.verbose,
        }
