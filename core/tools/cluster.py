"""聚类与聚类评估工具：K 均值、密度聚类、层次聚类与轮廓系数。"""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import silhouette_score

from ..tool_registry import Param, ToolSpec, result, tool
from .common import feature_columns


def _cluster_frame(ctx: dict, labels, label_col: str = 'cluster') -> pd.DataFrame:
    """把簇标签追加为新列，返回带标签的数据副本。"""
    df = ctx['data'].copy()
    df[label_col] = labels
    return df


def _matrix(ctx: dict):
    """取出参与聚类的数值特征矩阵，排除目标列与旧簇标签列。"""
    df = ctx['data']
    target = ctx.get('target')
    label = ctx.get('label_col')
    cols = [c for c in feature_columns(df, target) if c != label]
    return df[cols].to_numpy(), cols


@tool(ToolSpec('T15', 'K 均值', 'cluster', '按距离把样本划分为 K 个簇，需指定簇数',
               params=[Param('n_clusters', 'int', 3, '簇数', min=2, max=30),
                       Param('init', 'choice', 'k-means++', '初始化方式', ['k-means++', 'random']),
                       Param('random_state', 'int', 42, '随机种子')],
               outputs=['labels'], task_types=['clustering'], priority='P0'))
def kmeans(ctx: dict, n_clusters: int = 3, init: str = 'k-means++', random_state: int = 42) -> dict:
    """T15 K 均值：反复把样本分到最近的簇中心；n_init=10 取多次初始化中最紧凑的一次。"""
    matrix, cols = _matrix(ctx)
    model = KMeans(n_clusters=n_clusters, init=init, random_state=random_state, n_init=10)
    labels = model.fit_predict(matrix)
    df = _cluster_frame(ctx, labels)
    counts = pd.Series(labels).value_counts().sort_index()
    return result(
        data=df.head(20),
        metrics={'n_clusters': int(n_clusters), 'inertia': round(float(model.inertia_), 3),
                 'sizes': {int(k): int(v) for k, v in counts.items()}, 'random_state': random_state},
        state={'labels': pd.Series(labels, index=df.index), 'label_col': 'cluster', 'data': df},
        message=f'K 均值把 {len(df)} 条样本分为 {n_clusters} 簇')


@tool(ToolSpec('T16', '密度聚类', 'cluster', '按邻域密度聚类，可识别噪声点，无需指定簇数',
               params=[Param('eps', 'float', 0.5, '邻域半径', min=0.01, max=10.0),
                       Param('min_samples', 'int', 5, '核心点最小样本数', min=2, max=100)],
               outputs=['labels'], task_types=['clustering'], priority='P1'))
def dbscan(ctx: dict, eps: float = 0.5, min_samples: int = 5) -> dict:
    """T16 密度聚类：按 eps 邻域内的样本数判断核心点，标签 -1 表示噪声点。"""
    matrix, _ = _matrix(ctx)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(matrix)
    df = _cluster_frame(ctx, labels)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise = int((labels == -1).sum())
    level = 'warning' if n_clusters <= 1 else 'success'
    return result(
        status=level,
        data=df.head(20),
        metrics={'n_clusters': int(n_clusters), 'noise': noise, 'eps': eps, 'min_samples': min_samples},
        state={'labels': pd.Series(labels, index=df.index), 'label_col': 'cluster', 'data': df},
        message=(f'密度聚类得到 {n_clusters} 簇、噪声 {noise} 点' if n_clusters > 1
                 else '密度聚类未能形成有效簇，建议调整邻域半径或改用 K 均值'))


@tool(ToolSpec('T17', '层次聚类', 'cluster', '自底向上合并样本，可输出树状结构',
               params=[Param('n_clusters', 'int', 3, '簇数', min=2, max=30),
                       Param('linkage', 'choice', 'ward', '链接方式', ['ward', 'complete', 'average'])],
               outputs=['labels'], task_types=['clustering'], priority='P1'))
def agglomerative(ctx: dict, n_clusters: int = 3, linkage: str = 'ward') -> dict:
    """T17 层次聚类：自底向上合并最相似的簇，直到剩下 n_clusters 个簇。"""
    matrix, _ = _matrix(ctx)
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(matrix)
    df = _cluster_frame(ctx, labels)
    counts = pd.Series(labels).value_counts().sort_index()
    return result(data=df.head(20),
                  metrics={'n_clusters': int(n_clusters),
                           'sizes': {int(k): int(v) for k, v in counts.items()}},
                  state={'labels': pd.Series(labels, index=df.index), 'label_col': 'cluster', 'data': df},
                  message=f'层次聚类把 {len(df)} 条样本分为 {n_clusters} 簇')


@tool(ToolSpec('T18', '轮廓系数', 'evaluate', '衡量簇内紧密度与簇间分离度，取值越高越好',
               params=[Param('metric', 'choice', 'euclidean', '距离度量', ['euclidean', 'manhattan'])],
               outputs=['metrics'], task_types=['clustering'], priority='P0'))
def silhouette(ctx: dict, metric: str = 'euclidean') -> dict:
    """T18 轮廓系数：衡量簇内紧密度与簇间分离度，取值 -1~1，越接近 1 越好。"""
    labels = ctx.get('labels')
    if labels is None:
        raise KeyError('labels')
    df = ctx.get('data', ctx['data'])
    target = ctx.get('target')
    label = ctx.get('label_col')
    cols = [c for c in feature_columns(df, target) if c != label]
    noise_mask = labels == -1
    valid = ~noise_mask
    valid_labels = labels[valid]
    valid_unique = pd.unique(valid_labels)
    if len(valid_unique) < 2:
        noise_n = int(noise_mask.sum())
        raise ValueError(
            '有效簇不足两个，无法计算轮廓系数'
            + (f'（另有 {noise_n} 个噪声点不计入簇）' if noise_n else '')
            + '；请调整邻域半径/最小样本数，或改用 K 均值/层次聚类')
    matrix = df.loc[valid, cols].to_numpy()
    score = float(silhouette_score(matrix, valid_labels, metric=metric))
    # 轮廓系数只在真实簇之间计算：密度聚类的噪声点 -1 不是簇，不能混进来当第三个簇
    per_cluster = {}
    for value in valid_unique:
        mask = labels == value
        per_cluster[int(value)] = int(mask.sum())
    noise_n = int(noise_mask.sum())
    if score >= 0.5:
        judge = '高于 0.5，簇结构清晰'
    elif score >= 0.35:
        judge = '处于 0.35~0.5 之间，簇结构中等，可换簇数或先标准化再试'
    else:
        judge = '低于 0.35，簇间重叠较多，建议调整簇数或换算法'
    noise_note = f'（已排除 {noise_n} 个噪声点，不参与计算）' if noise_n else ''
    metrics = {'silhouette': round(score, 4), 'metric': metric}
    if noise_n:
        metrics['noise'] = noise_n
    return result(data=pd.DataFrame({'簇': list(per_cluster.keys()), '样本数': list(per_cluster.values())}),
                  metrics=metrics,
                  message=f'轮廓系数为 {score:.3f}{noise_note}，{judge}')
