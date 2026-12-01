"""回归链路测试：注册、端到端指标、意图识别与规划。"""
from __future__ import annotations

from core import dataset_manager
from core.agent import executor, intent as intent_parser, selector
from core.tool_registry import invoke, list_tools


def housing_ctx() -> dict:
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('california_housing')
    return {'data': df, 'target': meta['target_col']}


def test_regression_tools_registered():
    ids = {spec.tool_id for spec in list_tools()}
    assert {'T26', 'T27', 'T28', 'T29'} <= ids


def test_regression_chain_metrics():
    ctx = housing_ctx()
    split = invoke('T05', ctx, {'test_size': 0.3, 'random_state': 42, 'stratify': False})
    assert split['status'] == 'success'
    ctx.update(split['state'])
    model = invoke('T26', ctx, {})
    assert model['status'] == 'success'
    ctx.update(model['state'])
    metrics = invoke('T28', ctx, {})
    assert metrics['status'] == 'success'
    assert metrics['metrics']['rmse'] > 0
    assert -1.0 <= metrics['metrics']['r2'] <= 1.0


def test_regression_plot_returns_figure():
    ctx = housing_ctx()
    ctx.update(invoke('T05', ctx, {'random_state': 42, 'stratify': False})['state'])
    ctx.update(invoke('T27', ctx, {'n_estimators': 20})['state'])
    out = invoke('T29', ctx, {})
    assert out['status'] == 'success'
    assert out['figure'] and out['figure'].endswith('.png')


def test_sentence_maps_to_regression_plan():
    parsed = intent_parser.parse('我想研究加州的房价，使用数据挖掘工具，给我结论')
    assert parsed['task_type'] == 'regression'
    assert [d['dataset_id'] for d in parsed['datasets']] == ['california_housing']
    plan = selector.build_plan(parsed, dataset_manager.find_dataset('california_housing'))
    assert plan['supported']
    assert [step['tool_id'] for step in plan['steps']] == ['T05', 'T27', 'T28', 'T29']


def test_random_forest_regression_beats_plain_forest_mapping():
    """「随机森林回归」不能被词典抢先识别成分类器 T10。"""
    parsed = intent_parser.parse('用随机森林回归预测房价')
    assert parsed['algorithm'] == 'T27'


def test_agent_runs_housing_end_to_end():
    res = executor.run_task('预测加州房价，给出 RMSE 和 R²', save_record=False)
    assert res['status'] == 'success'
    assert res['dataset']['dataset_id'] == 'california_housing'
    assert 'rmse' in res['metrics'] and 'r2' in res['metrics']
    assert any('R²' in line for line in res['explanation'])
