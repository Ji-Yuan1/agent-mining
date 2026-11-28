"""流程编排测试：完整流程、非法顺序拦截、保存与复现。"""
from __future__ import annotations

from pathlib import Path

from core import dataset_manager
from core.pipeline import Pipeline


def test_full_classification_flow():
    dataset_manager.ensure_builtin()
    pipe = Pipeline('iris').add_step('T02').add_step('T05').add_step('T08').add_step('T13').add_step('T14')
    out = pipe.run(save_record=False)
    assert out['status'] == 'success'
    assert out['metrics']['accuracy'] > 0.6
    assert len(out['figures']) == 1
    assert [t['tool_id'] for t in out['trace']] == ['T02', 'T05', 'T08', 'T13', 'T14']


def test_invalid_order_blocked_before_run():
    pipe = Pipeline('iris').add_step('T08')
    out = pipe.run(save_record=False)
    assert out['status'] == 'error'
    assert '训练测试划分' in out['message']
    assert out['trace'] == []


def test_save_and_load_reproducible(tmp_path: Path):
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
    dataset_manager.ensure_builtin()
    pipe = Pipeline('digits').add_step('T02').add_step('T06').add_step('T15').add_step('T18').add_step('T23')
    out = pipe.run(save_record=False)
    assert out['status'] == 'success'
    assert out['metrics']['components'] == 2
    assert out['metrics']['n_clusters'] == 3


def test_preprocess_after_split_raises_warning():
    """划分之后再做标准化不会影响训练/测试集，必须给出提示而不是静默失效。"""
    dataset_manager.ensure_builtin()
    ok = Pipeline('wine').add_step('T02').add_step('T05').add_step('T11').add_step('T13').run(save_record=False)
    late = Pipeline('wine').add_step('T05').add_step('T02').add_step('T11').add_step('T13').run(save_record=False)
    assert ok['warnings'] == []
    assert late['warnings'] and '划分' in late['warnings'][0]
    # 顺序错了，标准化确实没作用到训练/测试集，指标回到未标准化水平
    no_scale = Pipeline('wine').add_step('T05').add_step('T11').add_step('T13').run(save_record=False)
    assert late['metrics']['accuracy'] == no_scale['metrics']['accuracy']
    assert late['metrics']['accuracy'] != ok['metrics']['accuracy']


def test_cluster_after_split_raises_warning():
    """划分之后聚类会用全量样本，需提示而不是让用户误以为用了训练集。"""
    dataset_manager.ensure_builtin()
    out = Pipeline('iris').add_step('T05').add_step('T02').add_step('T15').add_step('T18').run(save_record=False)
    assert out['status'] == 'success'
    warnings = out['warnings']
    assert any('全部样本' in text for text in warnings)
    assert any('只作用于完整数据' in text for text in warnings)


def test_cluster_only_flow_has_no_order_warning():
    dataset_manager.ensure_builtin()
    out = Pipeline('iris').add_step('T02').add_step('T15').add_step('T18').run(save_record=False)
    assert out['warnings'] == []
