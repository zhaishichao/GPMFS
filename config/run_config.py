"""实验运行参数（数据集、重复次数、路径、表头、评价指标）。"""

import os

from config import GPMFSParameterConfig

# 25 个数据集（与 FCDE 一致）
datasetnames = ['australian', 'heart', 'spambase', 'wdbc', 'wisconsin',
                'pima', 'iris0', 'glass0', 'german', 'phoneme', 'yeast1', 'vehicle2',
                'ecoli1', 'appendicitis', 'new-thyroid1', 'ecoli2', 'segment0',
                'yeast-0-2-5-6-vs-3-7-8-9', 'led7digit-0-2-4-5-6-7-8-9-vs-1',
                'cleveland-0-vs-4', 'yeast-1-vs-7', 'shuttle-6-vs-2-3', 'yeast-2-vs-8',
                'winequality-red-8-vs-6-7', 'shuttle-2-vs-5']

# 每个数据集的重复运行次数（论文 §4.2 为 30）
num_run = 30

# 数据集目录（基于本文件位置推导，保证与运行目录无关）
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(_BASE_DIR, 'datasets', 'dat') + os.sep

# 表头
columns_dataset = ['F-measure', 'G-mean', 'AUC']
columns_datasets = ['数据集', '实例数量', '特征数量', 'F-measure', 'G-mean', 'AUC']

# 评价指标
scoring = {
    'f1_macro': 'f1_macro',
    'g_mean': 'g_mean',
    'roc_auc_ovr': 'roc_auc_ovr'
}

# GPMFS 超参数（论文 §4.3 默认值，可在测试文件中覆盖）
gpmfs_parameter = GPMFSParameterConfig()
