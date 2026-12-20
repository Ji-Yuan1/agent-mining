"""流程编排测试：完整流程、非法顺序拦截、保存与复现。"""
from __future__ import annotations

from pathlib import Path

from core import dataset_manager
from core.pipeline import Pipeline


def test_full_classification_flow():
    """标准化→划分→贝叶斯→指标→混淆矩阵 应完整跑通并出图。"""
    dataset_manager.ensure_builtin()
    pipe = Pipeline('iris').add_step('T02').add_step('T05').add_step('T08').add_step('T13').add_step('T14')
    out = pipe.run(save_record=False)
    assert out['status'] == 'success'
    assert out['metrics']['accuracy'] > 0.6
    assert len(out['figures']) == 1
    assert [t['tool_id'] for t in out['trace']] == ['T02', 'T05', 'T08', 'T13', 'T14']


def test_invalid_order_blocked_before_run():
    """模型前没有训练测试划分时，应在执行前拦下。"""
    pipe = Pipeline('iris').add_step('T08')
    out = pipe.run(save_record=False)
    assert out['status'] == 'error'
    assert '训练测试划分' in out['message']
    assert out['trace'] == []


def test_save_and_load_reproducible(tmp_path: Path):
    """保存流程 JSON 再加载执行，指标应与原来完全一致。"""
    pipe = Pipeline('wine').add_step('T02').add_step('T05').add_step('T09').add_step('T13')
    path = tmp_path / 'flow.json'
    pipe.save(path)
    loaded = Pipeline.load(path)
    first = pipe.run(save_record=False)
    second = loaded.run(save_record=False)
    assert first['status'] == 'success' and second['status'] == 'success'
    assert first['metrics']['accuracy'] == second['metrics']['accuracy']
    assert first['metrics']['f1'] == second['metrics']['f1']


def test_cluster_flow_with_pca():
    """降维→K 均值→轮廓系数→聚类图 的聚类链应跑通。"""
    dataset_manager.ensure_builtin()
    pipe = Pipeline('digits').add_step('T02').add_step('T06').add_step('T15').add_step('T18').add_step('T23')
    out = pipe.run(save_record=False)
    assert out['status'] == 'success'
    assert out['metrics']['components'] == 2
    assert out['metrics']['n_clusters'] == 3


def test_scaling_after_split_is_correct_and_before_split_leaks():
    """标准化只能在划分之后做：之前做会泄漏测试集信息（提示），之后做才真正生效。"""
    dataset_manager.ensure_builtin()
    leaky = Pipeline('wine').add_step('T02').add_step('T05').add_step('T11').add_step('T13').run(save_record=False)
    ok = Pipeline('wine').add_step('T05').add_step('T02').add_step('T11').add_step('T13').run(save_record=False)
    no_scale = Pipeline('wine').add_step('T05').add_step('T11').add_step('T13').run(save_record=False)
    # 划分前标准化：必须提示数据泄漏，不能用"没生效"来搪塞
    assert any('数据泄漏' in text for text in leaky['warnings'])
    assert not any('数据泄漏' in text for text in ok['warnings'])
    # 划分后标准化：参数只在训练集上拟合，训练/测试集确实变了，指标随之变化
    assert ok['metrics']['accuracy'] != no_scale['metrics']['accuracy']


def test_cluster_after_split_raises_warning():
    """划分之后聚类会用全量样本，需提示而不是让用户误以为用了训练集。"""
    dataset_manager.ensure_builtin()
    out = Pipeline('iris').add_step('T05').add_step('T01').add_step('T15').add_step('T18').run(save_record=False)
    assert out['status'] == 'success'
    warnings = out['warnings']
    assert any('全部样本' in text for text in warnings)
    # 缺失填充不认训练/测试集，划分后做等于只作用于全量数据，必须说清
    assert any('只作用于完整数据' in text for text in warnings)


def test_cluster_only_flow_has_no_order_warning():
    """聚类任务里标准化在聚类前是正确顺序，不应产生警告。"""
    dataset_manager.ensure_builtin()
    out = Pipeline('iris').add_step('T02').add_step('T15').add_step('T18').run(save_record=False)
    assert out['warnings'] == []


def test_evaluate_and_plot_steps_require_upstream_context():
    """评估/画图类工具缺上游时，应在运行前给出中文提示，而不是内部键名 pred/y_true、labels。"""
    dataset_manager.ensure_builtin()
    cases = {
        'T29': '回归模型',
        'T24': '分类模型',
        'T18': '聚类步骤',
    }
    for tool_id, expect in cases.items():
        out = Pipeline('iris').add_step(tool_id).run(save_record=False)
        assert out['status'] == 'error'
        assert expect in out['message'], out['message']
        assert 'pred/y_true' not in out['message']
        assert out['trace'] == []


def test_split_with_missing_target_skips_stratify():
    """目标列带空值时应自动取消分层并提示补缺失值，而不是抛 Input y contains NaN。"""
    import pandas as pd

    df = pd.DataFrame({'a': list(range(10)), 'target': [0, 1] * 4 + [0, None]})
    record = dataset_manager.save_dataset(df.to_csv(index=False).encode('utf-8'),
                                          'nan_split.csv', '空标签划分集', 'target')
    try:
        out = Pipeline(record['dataset_id']).add_step('T05').run(save_record=False)
        assert out['status'] == 'success', out['message']
        assert out['metrics']['stratified'] is False
        assert '缺失值填充' in out['trace'][0]['message']
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])


def test_validate_columns_catches_typo_before_run():
    """列名打错属于语义错误：要在运行前给出中文提示与可用列，而不是等工具抛错。"""
    dataset_manager.ensure_builtin()
    pipe = Pipeline('iris').add_step('T21', {'x': '花瓣长度', 'y': '花萼宽度'})
    df, _ = dataset_manager.get_dataset('iris')
    problems = pipe.validate_columns(df.columns)
    assert problems and '没有的列' in problems[0]
    out = pipe.run(save_record=False)
    assert out['status'] == 'error'
    assert '可用列' in out['message'] and 'sepal_width_cm' in out['message']
    assert out['trace'] == []


def test_confusion_matrix_counts_are_recorded_in_metrics():
    """混淆矩阵计数要进指标，否则运行记录里只剩一张图、无法复现数字。"""
    dataset_manager.ensure_builtin()
    out = Pipeline('iris').add_step('T05').add_step('T08').add_step('T14').run(save_record=False)
    assert out['status'] == 'success'
    matrix = out['metrics']['confusion_matrix']
    assert len(matrix) == 3 and all(len(row) == 3 for row in matrix)
    assert sum(sum(row) for row in matrix) == out['metrics']['test_rows']
