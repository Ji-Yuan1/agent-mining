"""可视化工具：直方图、箱线图、散点图、相关性热力图、聚类结果图与混淆矩阵图。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..tool_registry import Param, ToolSpec, result, tool
from .common import figure_axes, numeric_columns, save_figure


def _column(df: pd.DataFrame, name: str, numeric_only: bool = True) -> str:
    """列名合法就用它，否则退回第一个可用的数值列（或任意列）。"""
    if name and name in df.columns:
        return name
    cols = numeric_columns(df) if numeric_only else list(df.columns)
    if not cols:
        raise ValueError('没有可绘制的数值列')
    return cols[0]


@tool(ToolSpec('T19', '直方图', 'visualize', '查看单个数值列的分布形态',
               params=[Param('column', 'str', '', '绘制列，留空取第一个数值列'),
                       Param('bins', 'int', 20, '分箱数', min=5, max=100)],
               outputs=['figure'], task_types=['classification', 'clustering', 'regression'], priority='P0'))
def histogram(ctx: dict, column: str = '', bins: int = 20) -> dict:
    """T19 直方图：按 bins 分箱统计单个数值列的出现频数。"""
    df = ctx['data']
    col = _column(df, column)
    fig, ax = figure_axes((6.2, 3.8))
    ax.hist(df[col].dropna(), bins=bins, color='#4C72B0', edgecolor='white')
    ax.set_xlabel(col)
    ax.set_ylabel('频数')
    ax.set_title(f'{col} 的分布')
    path = save_figure(fig, 'T19_hist')
    return result(figure=path, metrics={'column': col, 'bins': bins},
                  message=f'已生成 {col} 的直方图')


@tool(ToolSpec('T20', '箱线图', 'visualize', '查看数值列的离散程度与异常值',
               params=[Param('column', 'str', '', '绘制列，留空取第一个数值列'),
                       Param('group_by', 'str', '', '分组列，留空表示不分组')],
               outputs=['figure'], task_types=['classification', 'clustering', 'regression'], priority='P0'))
def boxplot(ctx: dict, column: str = '', group_by: str = '') -> dict:
    """T20 箱线图：展示数值列的中位数、四分位与异常值，可按类别分组。"""
    df = ctx['data']
    col = _column(df, column)
    fig, ax = figure_axes((6.2, 3.8))
    if group_by and group_by in df.columns:
        groups = [group[col].dropna().values for _, group in df.groupby(group_by)]
        labels = [str(name) for name, _ in df.groupby(group_by)]
        ax.boxplot(groups, tick_labels=labels)
        ax.set_xlabel(group_by)
    else:
        ax.boxplot([df[col].dropna().values])
        ax.set_xticks([1], ['全体样本'])
    ax.set_ylabel(col)
    ax.set_title(f'{col} 的箱线图')
    path = save_figure(fig, 'T20_box')
    return result(figure=path, metrics={'column': col, 'group_by': group_by or '无'},
                  message=f'已生成 {col} 的箱线图')


@tool(ToolSpec('T21', '散点图', 'visualize', '观察两个数值列的关系，可按类别着色',
               params=[Param('x', 'str', '', '横轴列，留空取第一个数值列'),
                       Param('y', 'str', '', '纵轴列，留空取第二个数值列'),
                       Param('hue', 'str', '', '着色列，留空不着色')],
               outputs=['figure'], task_types=['classification', 'clustering', 'regression'], priority='P0'))
def scatter(ctx: dict, x: str = '', y: str = '', hue: str = '') -> dict:
    """T21 散点图：观察两个数值列的关系，可按类别着色。"""
    df = ctx['data']
    cols = numeric_columns(df)
    # 列名写错时给出可用列，而不是抛 KeyError 让用户猜
    wrong = [name for name in (x, y) if name and name not in df.columns]
    if wrong:
        raise ValueError(f'数据里没有列「{"、".join(wrong)}」；可用列：'
                         f'{"、".join(map(str, df.columns))}')
    x_col = x or (cols[0] if cols else '')
    y_col = y or (cols[1] if len(cols) > 1 else cols[0])
    if x_col == y_col:
        raise ValueError('散点图需要两个不同的数值列')
    fig, ax = figure_axes((6.2, 4.2))
    if hue and hue in df.columns:
        for name, group in df.groupby(hue):
            ax.scatter(group[x_col], group[y_col], s=18, alpha=0.75, label=str(name))
        ax.legend(title=hue, fontsize=8)
    else:
        ax.scatter(df[x_col], df[y_col], s=18, alpha=0.75, color='#4C72B0')
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f'{x_col} 与 {y_col} 的散点图')
    path = save_figure(fig, 'T21_scatter')
    return result(figure=path, metrics={'x': x_col, 'y': y_col, 'hue': hue or '无'},
                  message=f'已生成 {x_col} 与 {y_col} 的散点图')


@tool(ToolSpec('T22', '相关性热力图', 'visualize', '查看数值特征之间的相关系数',
               params=[Param('method', 'choice', 'pearson', '相关系数方法', ['pearson', 'spearman'])],
               outputs=['figure'], task_types=['classification', 'clustering', 'regression'], priority='P1'))
def heatmap(ctx: dict, method: str = 'pearson') -> dict:
    """T22 相关性热力图：计算数值特征两两之间的相关系数并画成矩阵图。"""
    df = ctx['data']
    cols = numeric_columns(df)
    if len(cols) < 2:
        raise ValueError('至少需要两个数值列才能计算相关性')
    corr = df[cols].corr(method=method)
    fig, ax = figure_axes((6.6, 5.4))
    image = ax.imshow(corr.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), labels=cols, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(cols)), labels=cols, fontsize=8)
    ax.set_title(f'特征相关性（{method}）')
    fig.colorbar(image, ax=ax, shrink=0.8)
    path = save_figure(fig, 'T22_heatmap')
    return result(figure=path, metrics={'features': len(cols), 'method': method},
                  message=f'已生成 {len(cols)} 个特征的相关系数热力图')


@tool(ToolSpec('T23', '聚类结果图', 'visualize', '把聚类标签画在二维平面上',
               params=[Param('x', 'str', '', '横轴列，留空时自动取第一主成分'),
                       Param('y', 'str', '', '纵轴列，留空时自动取第二主成分'),
                       Param('label_col', 'str', 'cluster', '分组标签列名')],
               outputs=['figure'], task_types=['clustering'], priority='P1'))
def cluster_plot(ctx: dict, x: str = '', y: str = '', label_col: str = 'cluster') -> dict:
    """T23 聚类结果图：按簇标签给样本着色，画出二维分布。"""
    df = ctx.get('data', ctx['data'])
    label_col = label_col or ctx.get('label_col', 'cluster')
    if label_col not in df.columns:
        raise ValueError(f'数据中没有簇标签列 {label_col}')
    cols = numeric_columns(df, [label_col, ctx.get('target')])
    if x and y:
        x_col, y_col = x, y
    elif 'PC1' in cols and 'PC2' in cols:
        x_col, y_col = 'PC1', 'PC2'
    else:
        if x:
            x_col = x
            rest = [c for c in cols if c != x_col]
            if not rest:
                raise ValueError('聚类结果图至少需要两个数值特征；当前只有一个数值列，'
                                 '请改用直方图/箱线图查看分布，或补充特征后再聚类')
            y_col = rest[0]
        elif y:
            y_col = y
            rest = [c for c in cols if c != y_col]
            if not rest:
                raise ValueError('聚类结果图至少需要两个数值特征；当前只有一个数值列，'
                                 '请改用直方图/箱线图查看分布，或补充特征后再聚类')
            x_col = rest[0]
        else:
            if len(cols) < 2:
                raise ValueError('聚类结果图至少需要两个数值特征；当前只有一个数值列，'
                                 '请改用直方图/箱线图查看分布，或补充特征后再聚类')
            x_col, y_col = cols[0], cols[1]
    fig, ax = figure_axes((6.2, 4.4))
    for name, group in df.groupby(label_col):
        shown_name = '噪声' if name == -1 else f'簇 {name}'
        ax.scatter(group[x_col], group[y_col], s=18, alpha=0.75, label=shown_name)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title('聚类结果分布')
    ax.legend(fontsize=8)
    path = save_figure(fig, 'T23_cluster')
    unique_labels = pd.unique(df[label_col])
    n_valid = int(sum(1 for value in unique_labels if value != -1))
    n_noise = int((df[label_col] == -1).sum())
    metrics = {'clusters': n_valid, 'x': x_col, 'y': y_col}
    if n_noise:
        metrics['noise'] = n_noise
    msg = f'已把 {n_valid} 个簇画在 {x_col} 与 {y_col} 平面上'
    if n_noise:
        msg += f'（另有 {n_noise} 个噪声点单独标为「噪声」）'
    return result(figure=path, metrics=metrics, message=msg)


@tool(ToolSpec('T24', '混淆矩阵图', 'visualize', '把分类结果的混淆矩阵画成图',
               params=[Param('normalize', 'bool', False, '是否按真实类别归一化')],
               outputs=['figure'], task_types=['classification'], priority='P1'))
def confusion_plot(ctx: dict, normalize: bool = False) -> dict:
    """T24 混淆矩阵图：把分类预测的混淆矩阵画成带数字标注的热力图。"""
    from sklearn.metrics import confusion_matrix
    pred = ctx.get('pred')
    y_true = ctx.get('y_true')
    if pred is None or y_true is None:
        raise KeyError('pred/y_true')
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
                    ha='center', va='center', fontsize=9)
    fig.colorbar(image, ax=ax, shrink=0.8)
    path = save_figure(fig, 'T24_confusion')
    return result(figure=path, metrics={'classes': [str(v) for v in labels]},
                  message='已生成混淆矩阵图')
