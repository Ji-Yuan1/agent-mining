"""工具层测试：注册表完整性、单工具调用、链路正确性与异常处理。"""
from __future__ import annotations

import pandas as pd

from core import dataset_manager
from core.tool_registry import invoke, list_tools


def iris_ctx() -> dict:
    """取鸢尾花数据与目标列名，构造工具调用上下文。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('iris')
    return {'data': df, 'target': meta['target_col']}


def test_profile_tool_reports_columns():
    """T30 概览：每列一行，包含列名/类型/缺失/唯一值并标出目标列。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('iris')
    out = invoke('T30', {'data': df, 'target': meta['target_col']}, {})
    assert out['status'] == 'success'
    table = out['data']
    assert len(table) == df.shape[1], '每列一行'
    assert {'列名', '类型', '缺失', '唯一值'} <= set(table.columns)
    assert out['metrics']['n_cols'] == 5 and out['metrics']['n_missing'] == 0
    assert '目标列' in table['列名'].iloc[-1]


def test_registry_size_and_required_tools():
    """注册表至少包含 15 个工具，核心工具编号齐全。"""
    ids = {spec.tool_id for spec in list_tools()}
    assert len(ids) >= 15
    assert {'T01', 'T02', 'T05', 'T08', 'T13', 'T14', 'T15', 'T18', 'T23'} <= ids


def test_fill_missing_counts():
    """均值填充：计数正确且空值被填完。"""
    df = pd.DataFrame({'a': [1.0, None, 3.0], 'b': [4.0, 5.0, 6.0], 'target': [0, 1, 0]})
    out = invoke('T01', {'data': df, 'target': 'target'}, {'method': 'mean'})
    assert out['status'] == 'success'
    assert out['metrics']['filled'] == 1
    assert out['data']['a'].isna().sum() == 0


def test_standardize_zero_mean():
    """标准化后指定列均值应接近 0。"""
    ctx = iris_ctx()
    out = invoke('T02', ctx, {'columns': ['sepal_length_cm']})
    assert out['status'] == 'success'
    assert abs(float(out['data']['sepal_length_cm'].mean())) < 1e-9


def test_classification_chain_metrics():
    """标准化→划分→贝叶斯→分类指标 的指标应在合法范围。"""
    ctx = iris_ctx()
    ctx['data'] = invoke('T02', ctx, {})['data']
    split = invoke('T05', ctx, {'test_size': 0.3, 'random_state': 42})
    assert split['status'] == 'success'
    ctx.update(split['state'])
    model = invoke('T08', ctx, {})
    assert model['status'] == 'success'
    ctx.update(model['state'])
    metrics = invoke('T13', ctx, {'average': 'macro'})
    assert metrics['status'] == 'success'
    assert 0.0 <= metrics['metrics']['accuracy'] <= 1.0
    assert 'precision' in metrics['metrics'] and 'recall' in metrics['metrics']


def test_classifier_returns_prediction_column_first():
    """分类结果第一列是 prediction，且返回完整测试集。"""
    ctx = iris_ctx()
    ctx.update(invoke('T05', ctx, {'random_state': 42})['state'])
    out = invoke('T08', ctx, {})
    assert list(out['data'].columns)[0] == 'prediction'
    assert len(out['data']) == out['metrics']['n_test']


def test_invalid_param_rejected():
    """参数越界应在校验阶段报错。"""
    ctx = iris_ctx()
    out = invoke('T05', ctx, {'test_size': 1.5})
    assert out['status'] == 'error'
    assert '参数' in out['message']


def test_unknown_tool_and_missing_input():
    """未知工具与缺少 train/test 都应返回可读错误。"""
    assert invoke('T99', {}, {})['status'] == 'error'
    out = invoke('T08', {'data': iris_ctx()['data']}, {})
    assert out['status'] == 'error'
    assert 'train' in out['message']


def test_cluster_and_silhouette():
    """K 均值聚类后能计算轮廓系数，取值在 -1~1。"""
    ctx = iris_ctx()
    ctx['data'] = invoke('T02', ctx, {})['data']
    clustered = invoke('T15', ctx, {'n_clusters': 3, 'random_state': 42})
    assert clustered['status'] == 'success'
    ctx['data'] = clustered['state']['data']
    ctx.update(clustered['state'])
    silhouette = invoke('T18', ctx, {})
    assert silhouette['status'] == 'success'
    assert -1.0 <= silhouette['metrics']['silhouette'] <= 1.0


def test_visualization_returns_figure(tmp_path):
    """直方图工具应生成 PNG 文件。"""
    ctx = iris_ctx()
    out = invoke('T19', ctx, {'column': 'sepal_length_cm', 'bins': 15})
    assert out['status'] == 'success'
    assert out['figure'] and out['figure'].endswith('.png')


def test_classifier_rejects_continuous_target_before_fitting():
    """糖尿病这类连续目标上直接点分类模型，要在训练前拦下并提示改用回归。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('diabetes')
    ctx = {'data': df, 'target': meta['target_col']}
    ctx.update(invoke('T05', ctx, {'stratify': False})['state'])
    out = invoke('T12', ctx, {})
    assert out['status'] == 'error'
    assert '连续数值' in out['message']
    assert 'T28' in out['message']


def test_regression_rejects_text_target_with_correct_advice():
    """文字类别目标跑回归时，提示应指向分类模型，而不是让人去做特征编码。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('wine')
    ctx = {'data': df, 'target': meta['target_col']}
    ctx.update(invoke('T05', ctx, {'stratify': False})['state'])
    out = invoke('T27', ctx, {})
    assert out['status'] == 'error'
    assert '文字类别' in out['message']
    assert 'T07' in out['message']


def test_too_many_clusters_gives_chinese_error():
    """要求的簇数超过样本数时应返回中文错误，而不是 sklearn 的英文异常。"""
    df = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [1.0, 2.0, 3.0]})
    out = invoke('T17', {'data': df, 'target': None}, {'n_clusters': 5})
    assert out['status'] == 'error'
    assert '簇数不能超过样本数' in out['message']


def test_continuous_target_gives_readable_error():
    """连续目标直接训练分类器时，应给出「连续数值」中文提示，而不是 sklearn 英文报错。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('california_housing')
    ctx = {'data': df, 'target': meta['target_col']}
    split = invoke('T05', ctx, {'test_size': 0.3, 'random_state': 42})
    assert split['status'] == 'success'
    ctx.update(split['state'])
    out = invoke('T08', ctx, {})
    assert out['status'] == 'error'
    assert '连续数值' in out['message']
    assert 'Unknown label type' not in out['message']


def test_bool_param_parses_strings_strictly():
    """布尔参数不能靠 bool() 转：字符串 "否"/"false" 必须变 False，否则流程图上传会静默翻错。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('iris')
    ctx = {'data': df, 'target': meta['target_col']}
    for text, expect in [('否', False), ('false', False), ('0', False),
                         ('是', True), ('true', True), ('1', True)]:
        out = invoke('T05', ctx, {'stratify': text})
        assert out['status'] == 'success', out['message']
        assert out['metrics']['stratified'] is expect, text
    bad = invoke('T05', ctx, {'stratify': '随便'})
    assert bad['status'] == 'error'
    assert '只接受是/否' in bad['message']
