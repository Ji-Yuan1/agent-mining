"""回归工具：线性回归、随机森林回归、回归指标与预测-真实对比图。

分类器预测离散类别，用准确率、精确率衡量；回归预测连续数值，
只能用平均绝对误差（MAE）、均方根误差（RMSE）与决定系数（R²）评估。
两类模型的输入输出契约不同，因此单独成模块。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..tool_registry import Param, ToolSpec, result, tool
from .common import ensure_numeric_target, feature_columns, figure_axes, save_figure


def _fit_predict(ctx: dict, model, name: str) -> dict:
    """在训练集拟合、在测试集预测，返回统一结果与后续评估所需状态。"""
    train = ctx.get('train')
    test = ctx.get('test')
    target = ctx.get('target')
    if train is None or test is None:
        raise KeyError('train/test')
    if not target or target not in train.columns:
        raise ValueError('数据未指定目标列，无法训练回归模型')
    ensure_numeric_target(train[target], str(target), '回归模型', task_type=ctx.get('task_type'))
    features = feature_columns(train, target)
    model.fit(train[features], train[target])
    pred = model.predict(test[features])
    pred_series = pd.Series(pred, index=test.index, name='prediction')
    # 预测列放最前，方便一眼看到模型算出来的值；返回完整测试集，界面只预览前 10 行
    shown = test.copy()
    shown.insert(0, 'prediction', pred_series.values)
    extra = {}
    # 树模型看特征重要性，线性模型看系数绝对值，都取前 5 供解释使用
    if hasattr(model, 'feature_importances_'):
        importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
        extra = {'top_features': [f'{k}:{v:.3f}' for k, v in importance.head(5).items()]}
    elif hasattr(model, 'coef_'):
        coef = pd.Series(np.ravel(model.coef_), index=features)
        coef = coef.reindex(coef.abs().sort_values(ascending=False).index)
        extra = {'top_features': [f'{k}:{v:.4f}' for k, v in coef.head(5).items()]}
    return result(
        data=shown,
        metrics={'n_train': len(train), 'n_test': len(test), 'algorithm': name, **extra},
        state={'model': model, 'pred': pred_series, 'y_true': test[target], 'features': features},
        message=f'{name}已完成训练，测试集 {len(test)} 条样本')


@tool(ToolSpec('T26', '线性回归', 'regression', '用最小二乘拟合线性关系，系数可直接解释',
               params=[Param('fit_intercept', 'bool', True, '是否拟合截距')],
               outputs=['prediction'], task_types=['regression'], priority='P0'))
def linear_regression(ctx: dict, fit_intercept: bool = True) -> dict:
    """T26 线性回归：用最小二乘法拟合特征与连续目标的线性关系。"""
    return _fit_predict(ctx, LinearRegression(fit_intercept=fit_intercept), '线性回归')


@tool(ToolSpec('T27', '随机森林回归', 'regression', '多棵决策树取平均输出，能拟合非线性关系',
               params=[Param('n_estimators', 'int', 100, '树数量', min=10, max=500),
                       Param('max_depth', 'int', 10, '单树最大深度', min=2, max=30)],
               outputs=['prediction'], task_types=['regression'], priority='P1'))
def random_forest_regressor(ctx: dict, n_estimators: int = 100, max_depth: int = 10) -> dict:
    """T27 随机森林回归：多棵回归树的预测取平均，可拟合非线性关系。"""
    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                  random_state=42, n_jobs=-1)
    return _fit_predict(ctx, model, '随机森林回归')


@tool(ToolSpec('T28', '回归指标', 'evaluate', '计算 MAE、RMSE 与决定系数 R²',
               outputs=['metrics'], task_types=['regression'], priority='P0'))
def regression_metrics(ctx: dict) -> dict:
    """T28 回归指标：计算 MAE、MSE、RMSE 与决定系数 R²。"""
    pred = ctx.get('pred')
    y_true = ctx.get('y_true')
    if pred is None or y_true is None:
        raise KeyError('pred/y_true')
    ensure_numeric_target(pd.Series(y_true), str(ctx.get('target') or '目标列'), '回归指标',
                          task_type=ctx.get('task_type'))
    mae = float(mean_absolute_error(y_true, pred))
    mse = float(mean_squared_error(y_true, pred))
    metrics = {
        'mae': round(mae, 4),
        'mse': round(mse, 4),
        'rmse': round(float(np.sqrt(mse)), 4),
        'r2': round(float(r2_score(y_true, pred)), 4),
        'n_samples': int(len(y_true)),
    }
    table = pd.DataFrame([metrics]).T.reset_index().rename(columns={'index': '指标', 0: '数值'})
    return result(data=table, metrics=metrics,
                  message=f'已在 {len(y_true)} 条测试样本上计算回归指标')


@tool(ToolSpec('T29', '预测真实对比图', 'visualize', '画出预测值与真实值散点，越贴近对角线预测越准',
               outputs=['figure'], task_types=['regression'], priority='P1'))
def prediction_scatter(ctx: dict) -> dict:
    """T29 预测真实对比图：散点越贴近对角虚线，说明预测越准。"""
    pred = ctx.get('pred')
    y_true = ctx.get('y_true')
    if pred is None or y_true is None:
        raise KeyError('pred/y_true')
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(pred, dtype=float)
    fig, ax = figure_axes((5.6, 5.0))
    ax.scatter(actual, predicted, s=14, alpha=0.5, color='#5B8FF9', label='测试样本')
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    ax.plot([low, high], [low, high], linestyle='--', linewidth=1.2,
            color='#F4664A', label='完美预测线')
    ax.set_xlabel('真实值')
    ax.set_ylabel('预测值')
    ax.set_title('预测值 vs 真实值')
    ax.legend(fontsize=9)
    path = save_figure(fig, 'T29_pred_vs_true')
    return result(figure=path, metrics={'n_samples': int(len(actual))},
                  message=f'已绘制 {len(actual)} 条测试样本的预测与真实值对比散点图')
