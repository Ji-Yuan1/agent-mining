"""分类与评估工具：六类分类器、分类指标与混淆矩阵。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..tool_registry import Param, ToolSpec, result, tool
from .common import ensure_discrete_target, feature_columns, figure_axes, save_figure


def _fit_predict(ctx: dict, model, name: str) -> dict:
    """在训练集拟合、在测试集预测，返回统一结果与后续步骤所需状态。"""
    train = ctx.get('train')
    test = ctx.get('test')
    target = ctx.get('target')
    if train is None or test is None:
        raise KeyError('train/test')
    if not target or target not in train.columns:
        raise ValueError('数据未指定目标列，无法训练分类器')
    ensure_discrete_target(train[target], str(target), '分类模型')
    features = feature_columns(train, target)
    model.fit(train[features], train[target])
    pred = model.predict(test[features])
    pred_series = pd.Series(pred, index=test.index, name='prediction')
    # 预测列放最前，且返回完整测试集：界面前 10 行预览，下载拿到全部预测结果
    shown = test.copy()
    shown.insert(0, 'prediction', pred_series.values)
    extra = {}
    if hasattr(model, 'feature_importances_'):
        importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
        extra = {'top_features': [f'{k}:{v:.3f}' for k, v in importance.head(5).items()]}
    return result(
        data=shown,
        metrics={'n_train': len(train), 'n_test': len(test), 'algorithm': name, **extra},
        state={'model': model, 'pred': pred_series, 'y_true': test[target], 'features': features},
        message=f'{name}已完成训练，测试集 {len(test)} 条样本')


@tool(ToolSpec('T07', 'K 近邻', 'classify', '按最近邻投票分类，对特征尺度敏感',
               params=[Param('n_neighbors', 'int', 5, '邻居数量', min=1, max=50),
                       Param('metric', 'choice', 'minkowski', '距离度量', ['minkowski', 'euclidean', 'manhattan'])],
               outputs=['prediction'], task_types=['classification'], priority='P0'))
def knn(ctx: dict, n_neighbors: int = 5, metric: str = 'minkowski') -> dict:
    """T07 K 近邻：取最近的 n_neighbors 个训练样本投票决定类别。

    小样本时邻居数自动压到训练集条数，避免 sklearn 抛底层英文异常。
    """
    requested = int(n_neighbors)
    train = ctx.get('train')
    if train is not None and len(train) > 0 and requested > len(train):
        actual = len(train)
        out = _fit_predict(ctx, KNeighborsClassifier(n_neighbors=actual, metric=metric), 'K 近邻')
        out.setdefault('metrics', {})['n_neighbors'] = actual
        out['message'] = out['message'] + (
            f'（训练集只有 {len(train)} 条，邻居数已从 {requested} 自动调为 {actual}）')
        return out
    out = _fit_predict(ctx, KNeighborsClassifier(n_neighbors=requested, metric=metric), 'K 近邻')
    out.setdefault('metrics', {})['n_neighbors'] = requested
    return out


@tool(ToolSpec('T08', '朴素贝叶斯', 'classify', '基于高斯假设的贝叶斯分类，适合中小规模特征',
               params=[Param('var_smoothing', 'float', 1e-9, '方差平滑系数', min=0.0, max=1.0)],
               outputs=['prediction'], task_types=['classification'], priority='P0'))
def naive_bayes(ctx: dict, var_smoothing: float = 1e-9) -> dict:
    """T08 朴素贝叶斯：假设各特征服从高斯分布，按后验概率分类。"""
    return _fit_predict(ctx, GaussianNB(var_smoothing=var_smoothing), '朴素贝叶斯')


@tool(ToolSpec('T09', '决策树', 'classify', '按信息增益划分特征，可输出树深度与特征重要性',
               params=[Param('max_depth', 'int', 5, '最大深度', min=1, max=30),
                       Param('criterion', 'choice', 'gini', '划分准则', ['gini', 'entropy'])],
               outputs=['prediction'], task_types=['classification'], priority='P0'))
def decision_tree(ctx: dict, max_depth: int = 5, criterion: str = 'gini') -> dict:
    """T09 决策树：按基尼系数或信息熵选择划分特征，并记录实际树深。"""
    model = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=42)
    out = _fit_predict(ctx, model, '决策树')
    out['metrics']['tree_depth'] = int(model.get_depth())
    return out


@tool(ToolSpec('T10', '随机森林', 'classify', '多棵决策树投票分类，稳定性较好',
               params=[Param('n_estimators', 'int', 100, '树数量', min=10, max=500),
                       Param('max_depth', 'int', 8, '单树最大深度', min=2, max=30)],
               outputs=['prediction'], task_types=['classification'], priority='P1'))
def random_forest(ctx: dict, n_estimators: int = 100, max_depth: int = 8) -> dict:
    """T10 随机森林：多棵决策树投票，比单棵树更稳定。"""
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    return _fit_predict(ctx, model, '随机森林')


@tool(ToolSpec('T11', '支持向量机', 'classify', '寻找最大间隔分类面，适合中小样本高维数据',
               params=[Param('C', 'float', 1.0, '惩罚系数', min=0.01, max=100.0),
                       Param('kernel', 'choice', 'rbf', '核函数', ['rbf', 'linear', 'poly'])],
               outputs=['prediction'], task_types=['classification'], priority='P1'))
def svm(ctx: dict, C: float = 1.0, kernel: str = 'rbf') -> dict:
    """T11 支持向量机：寻找最大间隔分类面，rbf 核可拟合非线性边界。"""
    return _fit_predict(ctx, SVC(C=C, kernel=kernel, random_state=42), '支持向量机')


@tool(ToolSpec('T12', '逻辑回归', 'classify', '线性分类模型，系数可解释',
               params=[Param('C', 'float', 1.0, '正则强度倒数', min=0.01, max=100.0),
                       Param('max_iter', 'int', 300, '最大迭代次数', min=50, max=2000)],
               outputs=['prediction'], task_types=['classification'], priority='P1'))
def logistic(ctx: dict, C: float = 1.0, max_iter: int = 300) -> dict:
    """T12 逻辑回归：线性加权后经 S 形函数输出类别概率。"""
    model = LogisticRegression(C=C, max_iter=max_iter)
    return _fit_predict(ctx, model, '逻辑回归')


@tool(ToolSpec('T13', '分类指标', 'evaluate', '计算准确率、精确率、召回率与 F1',
               params=[Param('average', 'choice', 'macro', '多分类平均方式', ['macro', 'weighted', 'micro'])],
               outputs=['metrics'], task_types=['classification'], priority='P0'))
def classification_metrics(ctx: dict, average: str = 'macro') -> dict:
    """T13 分类指标：计算准确率、精确率、召回率、F1 与多数类基线。"""
    pred = ctx.get('pred')
    y_true = ctx.get('y_true')
    target = ctx.get('target')
    if pred is None or y_true is None:
        raise KeyError('pred/y_true')
    ensure_discrete_target(pd.Series(y_true), str(ctx.get('target') or '目标列'), '分类指标')
    avg = average
    # 多数类基线：全判最常见的类别能拿到的准确率。不平衡数据上，模型准确率若
    # 贴着这个数，说明它其实只学会了"猜多数类"，必须让用户看见这个参照值。
    dist = pd.Series(y_true).value_counts(normalize=True)
    baseline = float(dist.iloc[0]) if len(dist) else 0.0
    metrics = {
        'accuracy': round(float(accuracy_score(y_true, pred)), 4),
        'precision': round(float(precision_score(y_true, pred, average=avg, zero_division=0)), 4),
        'recall': round(float(recall_score(y_true, pred, average=avg, zero_division=0)), 4),
        'f1': round(float(f1_score(y_true, pred, average=avg, zero_division=0)), 4),
        'baseline_accuracy': round(baseline, 4),
        'average': avg,
        'n_samples': int(len(y_true)),
        'classes': [str(c) for c in pd.unique(y_true)],
    }
    # 训练集准确率：和测试集一比就能看出有没有过拟合（训练 100%、测试 75% 是典型的背答案）
    model = ctx.get('model')
    train = ctx.get('train')
    features = ctx.get('features')
    if model is not None and train is not None and features and target in train.columns:
        try:
            metrics['train_accuracy'] = round(float(model.score(train[features], train[target])), 4)
        except Exception:  # noqa: BLE001 - 取不到就不给，不影响主指标
            pass
    return result(data=pd.DataFrame([metrics]).T.reset_index().rename(columns={'index': '指标', 0: '数值'}),
                  metrics=metrics, message=f'已在 {len(y_true)} 条测试样本上计算分类指标')


@tool(ToolSpec('T14', '混淆矩阵', 'evaluate', '统计各类别的预测分布，可归一化显示',
               params=[Param('normalize', 'bool', False, '是否按真实类别归一化')],
               outputs=['matrix', 'figure'], task_types=['classification'], priority='P0'))
def confusion(ctx: dict, normalize: bool = False) -> dict:
    """T14 混淆矩阵：统计真实类别与预测类别的对应次数并画成热力图。"""
    pred = ctx.get('pred')
    y_true = ctx.get('y_true')
    if pred is None or y_true is None:
        raise KeyError('pred/y_true')
    ensure_discrete_target(pd.Series(y_true), str(ctx.get('target') or '目标列'), '混淆矩阵')
    labels = sorted(pd.unique(y_true).tolist())
    cm = confusion_matrix(y_true, pred, labels=labels, normalize='true' if normalize else None)
    fig, ax = figure_axes((5.6, 4.6))
    image = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(np.arange(len(labels)), labels=[str(v) for v in labels])
    ax.set_yticks(np.arange(len(labels)), labels=[str(v) for v in labels])
    ax.set_xlabel('预测类别')
    ax.set_ylabel('真实类别')
    ax.set_title('混淆矩阵')
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f'{cm[i, j]:.2f}' if normalize else f'{int(cm[i, j])}',
                    ha='center', va='center', color='black', fontsize=9)
    fig.colorbar(image, ax=ax, shrink=0.8)
    path = save_figure(fig, 'T14_confusion')
    return result(data=pd.DataFrame(cm, index=labels, columns=labels).reset_index().rename(columns={'index': '真实\\预测'}),
                  figure=path,
                  metrics={'classes': [str(v) for v in labels], 'normalized': normalize,
                           # 计数写进指标：运行记录 JSON 里也要能复现矩阵，不能只留一张图
                           'confusion_matrix': cm.tolist()},
                  state={'cm': cm, 'labels': labels},
                  message=f'已生成 {len(labels)} 类混淆矩阵')
