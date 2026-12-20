"""交叉验证工具的测试：折数、指标口径与异常输入。"""
from __future__ import annotations

import pandas as pd

from core import dataset_manager
from core.tool_registry import invoke, list_tools


def iris_ctx() -> dict:
    """取鸢尾花数据与目标列名，构造工具调用的上下文。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('iris')
    return {'data': df, 'target': meta['target_col']}


def test_cross_validation_registered_as_evaluate():
    """T25 应注册在 evaluate 类别下且只适用于分类。"""
    specs = {spec.tool_id: spec for spec in list_tools()}
    assert 'T25' in specs
    assert specs['T25'].category == 'evaluate'
    assert specs['T25'].task_types == ['classification']


def test_cross_validation_reports_folds_and_spread():
    """3 折交叉验证应输出 3 行结果、均值/标准差与每折图。"""
    out = invoke('T25', iris_ctx(), {'algo': 'T10', 'folds': 3, 'random_state': 42})
    assert out['status'] == 'success', out['message']
    metrics = out['metrics']
    assert metrics['cv_folds'] == 3
    assert metrics['cv_algorithm'] == '随机森林'
    # 鸢尾花三折交叉验证的准确率应在 0.85 以上，且标准差是有限小数
    assert 0.85 <= metrics['cv_accuracy_mean'] <= 1.0
    assert metrics['cv_accuracy_std'] >= 0
    assert len(out['data']) == 3, '每折一行'
    assert out['figure'], '应输出每折准确率图'


def test_cross_validation_rejects_unknown_algorithm():
    """未知算法编号应在参数校验阶段被拒绝。"""
    out = invoke('T25', iris_ctx(), {'algo': 'T99'})
    assert out['status'] == 'error'
    assert '参数不合法' in out['message']


def test_cross_validation_rejects_continuous_target():
    """回归数据上做交叉验证会算出 0.9% 的"准确率"并被解释成稳定，必须在入口拦下。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('diabetes')
    out = invoke('T25', {'data': df, 'target': meta['target_col']}, {})
    assert out['status'] == 'error'
    assert '连续数值' in out['message']
    assert 'T28' in out['message']


def test_cross_validation_needs_enough_samples():
    """样本不够分 5 折时应给出中文错误。"""
    df = pd.DataFrame({'a': [1, 2, 3, 4], 'target': [0, 1, 0, 1]})
    out = invoke('T25', {'data': df, 'target': 'target'}, {'folds': 5})
    assert out['status'] == 'error'
    assert '不够分' in out['message']


def test_sentence_with_cross_validation_builds_single_step():
    """说"交叉验证"时，选配应只给 T25，不再另外划分训练测试集。"""
    from core import dataset_manager
    from core.agent import intent, selector

    parsed = intent.parse('用鸢尾花数据做 5 折交叉验证，看看准确率稳不稳')
    assert parsed['task_type'] == 'classification'
    assert parsed['cross_validate'] is True
    assert parsed['cv_folds'] == 5

    meta = next(m for m in dataset_manager.list_datasets() if m['dataset_id'] == 'iris')
    plan = selector.build_plan(parsed, meta)
    assert [s['tool_id'] for s in plan['steps']] == ['T25']
    assert plan['steps'][0]['params']['folds'] == 5
    assert plan['supported'] is True


def test_stratified_folds_fall_back_when_class_too_small():
    """某类只有 2 条而折数取 5 时，分层不可行，应自动退回普通分折并说明。"""
    df = pd.DataFrame({
        'a': list(range(10)),
        'target': [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
    })
    out = invoke('T25', {'data': df, 'target': 'target'}, {'folds': 5, 'stratify': True})
    assert out['status'] == 'success', out['message']
    assert '自动改为普通分折' in out['message']
