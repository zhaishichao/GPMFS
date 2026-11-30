"""GPMFS 实验运行器：遍历数据集，训练 GPMFS 分类器并评估分类性能。

与 FCDE 的 experiment_runner 保持一致的框架，但 GPMFS 本身即分类器，
因此无需再训练 KNN/DT/SVM 等下游分类器：加载数据 -> 划分 -> GPMFS.fit ->
predict/predict_proba -> 计算 F-measure / G-mean / AUC。
"""

import os
import warnings

import numpy as np
import pandas as pd

from config import (file_path, columns_dataset, columns_datasets, scoring,
                    gpmfs_parameter)
from data_preprocess import data_loader, data_preprocess
from gpmfs import GPMFS
from metric import metric

warnings.filterwarnings("ignore")

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create_gpmfs(i, gpmfs_params=None):
    """根据序号 i 与可选参数覆盖构建 GPMFS 分类器。

    Parameters
    ----------
    i : int
        迭代序号，random_state 使用 42 + i（与数据划分保持一致）。
    gpmfs_params : dict or None
        GPMFS 超参数覆盖（键为 GPMFS.__init__ 的参数名）。
        未提供的键使用 config 中的论文默认值。
    """
    params = gpmfs_parameter.as_dict()
    if gpmfs_params:
        params.update(gpmfs_params)
    params['random_state'] = 42 + i
    return GPMFS(**params)


def run_experiment(dataset_names, n_runs, gpmfs_params=None, save_path=None):
    """遍历数据集，训练 GPMFS 分类器并评估分类性能。

    Parameters
    ----------
    dataset_names : list
        数据集名称列表。
    n_runs : int
        每个数据集的重复运行次数。
    gpmfs_params : dict or None
        GPMFS 超参数覆盖（见 create_gpmfs）。
    save_path : str or None
        结果保存目录，默认 <project_root>/results/gpmfs/。
    """
    if save_path is None:
        save_path = os.path.join(_ROOT_DIR, 'results', 'gpmfs') + os.sep
    os.makedirs(save_path, exist_ok=True)

    df_mean = pd.DataFrame(columns=columns_datasets)

    print('########\t 开始执行！\t########')

    for index, datasetname in enumerate(dataset_names):
        df_run = pd.DataFrame(columns=columns_dataset)

        print('##########\t', '正在处理：', datasetname, '\t##########')
        X, y = data_loader(file_path + datasetname + '.dat')
        num_instances, num_features = X.shape

        for i in range(n_runs):
            X_train, X_test, y_train, y_test = data_preprocess(
                X, y, standard=True, random_state=42 + i)

            clf = create_gpmfs(i, gpmfs_params)
            clf.fit(X_train, y_train)

            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)
            result = metric(y_test.astype('int'), y_pred, y_prob, scoring)

            df_run.loc[i] = [result['f1_macro'], result['g_mean'],
                             result['roc_auc_ovr']]

        df_mean.loc[index] = [
            datasetname, num_instances, num_features,
            df_run['F-measure'].mean(),
            df_run['G-mean'].mean(),
            df_run['AUC'].mean()
        ]

        df_run.to_csv(os.path.join(save_path, datasetname + '.csv'),
                      encoding='utf_8_sig', index=False)
        df_mean.to_csv(os.path.join(save_path, 'mean_gpmfs.csv'),
                       encoding='utf_8_sig', index=False)

    print('########\t 结束执行！\t########')
