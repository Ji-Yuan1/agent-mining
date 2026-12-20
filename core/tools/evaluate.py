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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
                       Param('scale', 'bool', False, '是否在每一折内部先标准化（避免数据泄漏）'),
                       Param('random_state', 'int', 42, '随机种子', min=0, max=9999)],
               outputs=['metrics', 'figure'], task_types=['classification'], priority='P1'))
def cross_validation(ctx: dict, algo: str = 'T10', folds: int = 5,
                     stratify: bool = True, scale: bool = False,
                     random_state: int = 42) -> dict:
    """T25 交叉验证：轮换切 K 折，每折轮流当测试集，输出各折指标与均值±标准差。"""
    data = ctx.get('data')
    target = ctx.get('target')
    if data is None:
        raise KeyError('data')
    if not target:
        raise ValueError('数据未指定目标列，无法做交叉验证')
    if target not in data.columns:
        # 目标列原来在、执行到这里却没了：几乎都是前面的编码/降维把目标列吃掉或改名了
        raise ValueError(f'目标列「{target}」已不在数据里（当前 {data.shape[1]} 列），'
                         '很可能是前面的编码/降维步骤把它一起处理掉了，请检查预处理参数')
    if algo not in MODEL_FACTORY:
        raise ValueError(f'未知分类器 {algo}')

    features = feature_columns(data, target)
    ensure_discrete_target(data[target], str(target), '交叉验证')
    # dropna 会静默丢行：缺失样本被丢掉后样本量变小，指标反而可能变好看，
    # 而用户看到"共 N 条样本"时并不知道原本不是这么多条。这里显式记账。
    rows_input = int(len(data))
    frame = data[features + [target]].dropna()
    rows_dropped = rows_input - len(frame)
    if len(frame) < folds * 2:
        raise ValueError(f'样本只有 {len(frame)} 条，不够分 {folds} 折，请减少折数')

    # 多数类基线：把所有样本都判成最常见的类别能拿到的准确率。
    # 类别不平衡时，模型准确率常常只等于这个基线，必须让用户看见这个对照值。
    share = frame[target].value_counts(normalize=True)
    baseline = float(share.iloc[0]) if len(share) else 0.0

    name, factory = MODEL_FACTORY[algo]
    estimator = factory()
    if scale:
        # 每一折内部先用训练部分拟合标准化、再转换，折外数据不参与参数计算，
        # 这是"先标准化再交叉验证"的正确写法
        estimator = make_pipeline(StandardScaler(), estimator)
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

    scores = cross_validate(estimator, frame[features], frame[target], cv=cv,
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
    if scale:
        note += '（每一折内部先标准化，标准化参数只用该折的训练部分）'
    drop_note = ''
    if rows_dropped:
        drop_note = (f'；原始 {rows_input} 行，其中 {rows_dropped} 行含缺失值已被丢弃'
                     f'（占 {rows_dropped / rows_input:.1%}），建议先做「缺失值填充 T01」')
    return result(
        data=table.rename(columns={'fold': '折次', 'accuracy': '准确率',
                                   'precision': '精确率', 'recall': '召回率', 'f1': 'F1'}),
        figure=figure,
        metrics={
            'cv_folds': folds,
            'cv_algorithm': name,
            'cv_samples': int(len(frame)),
            'cv_rows_input': rows_input,
            'cv_rows_dropped': rows_dropped,
            'cv_baseline_accuracy': round(baseline, 4),
            'cv_accuracy_mean': round(acc_mean, 4),
            'cv_accuracy_std': round(acc_std, 4),
            'cv_f1_mean': round(f1_mean, 4),
            'cv_f1_std': round(f1_std, 4),
        },
        message=(f'{folds} 折交叉验证完成{note}：准确率 {acc_mean:.4f} ± {acc_std:.4f}，'
                 f'F1 {f1_mean:.4f} ± {f1_std:.4f}；共 {len(frame)} 条样本，每折轮流当一次测试集'
                 f'（多数类基线 {baseline:.2%}）{drop_note}'),
    )
