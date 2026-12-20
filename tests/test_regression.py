"""回归链路测试：注册、端到端指标、意图识别与规划。"""
from __future__ import annotations

from core import dataset_manager
from core.agent import executor, intent as intent_parser, selector
from core.tool_registry import invoke, list_tools


def housing_ctx() -> dict:
    """取加州房价数据与目标列名，构造回归工具上下文。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('california_housing')
    return {'data': df, 'target': meta['target_col']}


def test_regression_tools_registered():
    """T26~T29 四个回归工具都应注册。"""
    ids = {spec.tool_id for spec in list_tools()}
    assert {'T26', 'T27', 'T28', 'T29'} <= ids


def test_regression_chain_metrics():
    """划分→线性回归→回归指标应得到合理范围内的 RMSE 与 R²。"""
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


def test_model_returns_full_prediction_table():
    """结果里要能拿到完整预测（不只是前 10 行），且预测列排在最前。"""
    ctx = housing_ctx()
    ctx.update(invoke('T05', ctx, {'random_state': 42, 'stratify': False})['state'])
    out = invoke('T27', ctx, {'n_estimators': 20})
    assert out['status'] == 'success'
    table = out['data']
    assert list(table.columns)[0] == 'prediction'
    assert len(table) == out['metrics']['n_test'], '返回的应是完整测试集而不是截断的前 10 行'


def test_llm_plan_gets_completed_with_metrics_and_figure(monkeypatch):
    """大模型只给「划分 + 模型」时，执行前要补上指标与对比图，否则用户看不到结果。"""
    from core.agent import llm

    parsed = intent_parser.parse('用线性回归预测糖尿病')
    monkeypatch.setattr(llm, 'parse', lambda text, timeout=None: parsed)
    monkeypatch.setattr(llm, 'plan', lambda *a, **k: [
        {'tool_id': 'T05', 'params': {'stratify': False}, 'why': ''},
        {'tool_id': 'T26', 'params': {}, 'why': ''},
    ])
    monkeypatch.setattr(llm, 'explain', lambda *a, **k: None)
    res = executor.run_task('用线性回归预测糖尿病', use_llm=True, save_record=False)
    assert res['status'] == 'success'
    assert res['planner'] == 'llm'
    assert [s['tool_id'] for s in res['plan']['steps']] == ['T05', 'T26', 'T28', 'T29']
    assert 'r2' in res['metrics']
    assert res['figures'], '回归任务至少要有一张对比图'


def test_regression_plot_returns_figure():
    """预测-真实对比图工具应生成 PNG 文件。"""
    ctx = housing_ctx()
    ctx.update(invoke('T05', ctx, {'random_state': 42, 'stratify': False})['state'])
    ctx.update(invoke('T27', ctx, {'n_estimators': 20})['state'])
    out = invoke('T29', ctx, {})
    assert out['status'] == 'success'
    assert out['figure'] and out['figure'].endswith('.png')


def test_sentence_maps_to_regression_plan():
    """「研究加州的房价…」应识别为回归并规划随机森林回归四步链。"""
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
    """整句自然语言请求应自动选中房价数据，跑完回归并输出 RMSE 与 R²。"""
    res = executor.run_task('预测加州房价，给出 RMSE 和 R²', save_record=False)
    assert res['status'] == 'success'
    assert res['dataset']['dataset_id'] == 'california_housing'
    assert 'rmse' in res['metrics'] and 'r2' in res['metrics']
    assert any('R²' in line for line in res['explanation'])


def test_plain_random_forest_with_regression_wording_maps_to_regressor():
    """「用随机森林做回归」的算法线索应对齐到随机森林回归 T27。"""
    parsed = intent_parser.parse('用随机森林对糖尿病数据做回归，给出 RMSE 和 R2')
    assert parsed['task_type'] == 'regression'
    assert parsed['algorithm'] == 'T27'


def test_regression_with_text_features_auto_encodes_before_model():
    """带文本特征列的回归数据：自然语言回归应自动补类别编码，而不是到模型步才报错。"""
    import pandas as pd

    name = '回归文本列验收样例'
    n = 40
    df = pd.DataFrame({
        '面积': [50 + (i % 12) * 10 for i in range(n)],
        '区域': ['东', '西', '南', '北'] * (n // 4),
        '评分': [round(1 + (i % 9) * 0.5, 2) for i in range(n)],
        '价格': [round(100 + i * 7.3 + (i % 5) * 1.7, 2) for i in range(n)],
    })
    record = dataset_manager.save_dataset(
        df.to_csv(index=False).encode('utf-8'), 'regression_text_demo.csv', name, '价格')
    try:
        res = executor.run_task(f'用{name}数据做线性回归', save_record=False)
        assert res['status'] == 'success', res.get('question') or res.get('result', {}).get('message')
        ids = [step['tool_id'] for step in res['plan']['steps']]
        assert ids.index('T04') < ids.index('T05') < ids.index('T26')
        assert 'r2' in res['metrics']
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])
