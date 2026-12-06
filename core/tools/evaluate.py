"""评估工具：K 折交叉验证。

单次训练测试划分的指标受"哪几条样本恰好落进测试集"影响，样本少时波动很大。
交叉验证把数据轮换切成 K 份、每份轮流当一次测试集，给出 K 组指标与均值±标准差，
用来判断"这个准确率是稳定水平还是运气好"。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..tool_registry import Param, ToolSpec, result, tool
from .common import ensure_discrete_target, feature_columns, figure_axes, save_figure

# 参与交叉验证的分类器：只开放默认超参，保证同一份数据重复执行结果一致
MODEL_FACTORY = {
    'T07': ('K 近邻', lambda: KNeighborsClassifier(n_neighbors=5)),
    'T08': ('朴素贝叶斯', lambda: GaussianNB()),
    'T09': ('决策树', lambda: DecisionTreeClassifier(max_depth=5, random_state=42)),
    'T10': ('随机森林', lambda: RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)),
    'T11': ('支持向量机', lambda: SVC(C=1.0, kernel='rbf', random_state=42)),
    'T12': ('逻辑回归', lambda: LogisticRegression(C=1.0, max_iter=300)),
}


def _scorers() -> dict:
    """四项指标都用宏平均，保证多分类与二分类口径一致。"""
    return {
        'accuracy': 'accuracy',
        'precision': make_scorer(precision_score, average='macro', zero_division=0),
        'recall': make_scorer(recall_score, average='macro', zero_division=0),
        'f1': make_scorer(f1_score, average='macro', zero_division=0),
    }


def _plot_folds(frame: pd.DataFrame, mean: float, std: float, algorithm: str) -> str:
    """画出每一折的准确率与均值参考线，直观看出指标稳不稳。"""
    fig, ax = figure_axes((6.6, 3.8))
    folds = [f'第 {n} 折' for n in frame['fold']]
    ax.bar(folds, frame['accuracy'], color='#5B8FF9', width=0.55, label='每折准确率')
    ax.axhline(mean, color='#F4664A', linestyle='--', linewidth=1.4, label=f'均值 {mean:.4f}')
    ax.fill_between([-0.6, len(folds) - 0.4], mean - std, mean + std,
                    color='#F4664A', alpha=0.12, label=f'±1 标准差（{std:.4f}）')
    ax.set_xlim(-0.6, len(folds) - 0.4)
    ax.set_ylim(max(0.0, min(frame['accuracy']) - 0.15), 1.0)
    ax.set_xlabel('折次（每折轮流当一次测试集）')
    ax.set_ylabel('准确率')
    ax.set_title(f'{len(folds)} 折交叉验证：{algorithm}')
    ax.legend(fontsize=9, loc='lower right')
    fig.tight_layout()
    return save_figure(fig, 'T25_cv')


@tool(ToolSpec('T25', '交叉验证', 'evaluate',
               '把数据轮换切成 K 折，每折轮流当测试集，给出 K 组指标与均值±标准差',
               params=[Param('algo', 'choice', 'T10', '用哪个分类器', list(MODEL_FACTORY)),
                       Param('folds', 'int', 5, '折数', min=2, max=10),
                       Param('stratify', 'bool', True, '是否分层（保持各折类别比例）'),
                       Param('random_state', 'int', 42, '随机种子', min=0, max=9999)],
               outputs=['metrics', 'figure'], task_types=['classification'], priority='P1'))
def cross_validation(ctx: dict, algo: str = 'T10', folds: int = 5,
                     stratify: bool = True, random_state: int = 42) -> dict:
    data = ctx.get('data')
    target = ctx.get('target')
    if data is None:
        raise KeyError('data')
    if not target or target not in data.columns:
        raise ValueError('数据未指定目标列，无法做交叉验证')
    if algo not in MODEL_FACTORY:
        raise ValueError(f'未知分类器 {algo}')

    features = feature_columns(data, target)
    ensure_discrete_target(data[target], str(target), '交叉验证')
    frame = data[features + [target]].dropna()
    if len(frame) < folds * 2:
        raise ValueError(f'样本只有 {len(frame)} 条，不够分 {folds} 折，请减少折数')

    name, factory = MODEL_FACTORY[algo]
    if stratify:
        # 每类样本数少于折数时无法分层，自动退回普通分折并说明
        counts = frame[target].value_counts()
        if int(counts.min()) < folds:
            stratify = False
            cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
        else:
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    else:
        cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)

    scores = cross_validate(factory(), frame[features], frame[target], cv=cv,
                            scoring=_scorers(), error_score='raise')

    table = pd.DataFrame({
        'fold': list(range(1, folds + 1)),
        'accuracy': np.round(scores['test_accuracy'], 4),
        'precision': np.round(scores['test_precision'], 4),
        'recall': np.round(scores['test_recall'], 4),
        'f1': np.round(scores['test_f1'], 4),
    })
    acc_mean = float(np.mean(scores['test_accuracy']))
    acc_std = float(np.std(scores['test_accuracy'], ddof=1)) if folds > 1 else 0.0
    f1_mean = float(np.mean(scores['test_f1']))
    f1_std = float(np.std(scores['test_f1'], ddof=1)) if folds > 1 else 0.0

    figure = _plot_folds(table, acc_mean, acc_std, name)
    note = '' if stratify else '（各类样本数少于折数，已自动改为普通分折）'
    return result(
        data=table.rename(columns={'fold': '折次', 'accuracy': '准确率',
                                   'precision': '精确率', 'recall': '召回率', 'f1': 'F1'}),
        figure=figure,
        metrics={
            'cv_folds': folds,
            'cv_algorithm': name,
            'cv_samples': int(len(frame)),
            'cv_accuracy_mean': round(acc_mean, 4),
            'cv_accuracy_std': round(acc_std, 4),
            'cv_f1_mean': round(f1_mean, 4),
            'cv_f1_std': round(f1_std, 4),
        },
        message=(f'{folds} 折交叉验证完成{note}：准确率 {acc_mean:.4f} ± {acc_std:.4f}，'
                 f'F1 {f1_mean:.4f} ± {f1_std:.4f}；共 {len(frame)} 条样本，每折轮流当一次测试集'),
    )
