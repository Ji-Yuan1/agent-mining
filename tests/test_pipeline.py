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
