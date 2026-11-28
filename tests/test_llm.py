"""大模型解析层的单元测试：只测配置、校验、回退与串联，不依赖外部网络。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.agent import executor, intent, llm  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv('LLM_API_KEY', raising=False)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('LLM_BASE_URL', raising=False)
    monkeypatch.delenv('LLM_MODEL', raising=False)
    yield


def test_not_configured_means_unavailable():
    assert llm.available() is False
    assert llm.parse('把鸢尾花分成 3 类') is None


def test_config_reads_env(monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'sk-test')
    monkeypatch.setenv('LLM_BASE_URL', 'http://127.0.0.1:8765/v1/')
    monkeypatch.setenv('LLM_MODEL', 'mock-model')
    cfg = llm.config()
    assert cfg['api_key'] == 'sk-test'
    assert cfg['base_url'] == 'http://127.0.0.1:8765/v1'
    assert cfg['model'] == 'mock-model'
    assert llm.available() is True


def test_extract_json_tolerates_fence_and_prose():
    raw = '好的，解析如下：\n```json\n{"task_type": "clustering"}\n```\n完成'
    assert llm._extract_json(raw) == {'task_type': 'clustering'}


def test_to_intent_validates_task_type():
    assert llm._to_intent({'task_type': 'classify'}, '随便') is None
    # 图表类型非法不再整包作废，只按「未指定图表」处理
    parsed = llm._to_intent({'task_type': 'clustering', 'chart': 'pie'}, '随便')
    assert parsed is not None and parsed['chart'] is None


def test_to_intent_maps_algorithm_and_chart():
    parsed = llm._to_intent({'task_type': 'classification', 'algorithm': '随机森林',
                             'dataset_hint': '健身会员', 'need_metrics': True,
                             'fill_missing': True}, '帮我看看这些会员会不会流失，用随机森林')
    assert parsed['task_type'] == 'classification'
    assert parsed['algorithm'] == 'T10'
    assert parsed['datasets'][0]['terms'] == ['健身会员']
    assert parsed['source'] == 'llm'
    assert parsed['need_metrics'] is True
    assert parsed['fill_missing'] is True


def test_visualize_defaults_to_hist_when_chart_missing():
    parsed = llm._to_intent({'task_type': 'visualize'}, '给我画个图看看')
    assert parsed['task_type'] == 'visualize'
    assert parsed['chart'] == 'hist'


def test_llm_dataset_hint_is_normalized_to_registered_id():
    """模型给的是口语名「红酒数据」，必须归一成 registry 里的 wine，否则检索不到会追问。"""
    text = '帮我看下红酒数据里各个特征之间有没有关系'
    parsed = llm._to_intent({'task_type': 'visualize', 'chart': 'heatmap',
                             'dataset_hint': '红酒数据'}, text)
    assert parsed['datasets'][0]['dataset_id'] == 'wine'
    assert 'dataset' not in parsed['ambiguous']
    assert parsed['chart'] == 'heatmap'


def test_chart_enum_placeholder_is_tolerated():
    """模型有时会把枚举整串照抄（scatter|hist|box|heatmap），不能因此让整次解析作废。"""
    text = '对客户流失样例数据集，进行分类，画出可视化图，预判以后客户数量走向'
    parsed = llm._to_intent({'task_type': 'classification', 'chart': 'scatter|hist|box|heatmap',
                             'dataset_hint': '客户流失样例数据集', 'need_metrics': True,
                             'need_plot': True}, text)
    assert parsed is not None
    assert parsed['task_type'] == 'classification'
    assert parsed['chart'] in (None, 'scatter')  # 取第一个合法项，分类任务不强制图表
    viz = llm._to_intent({'task_type': 'visualize', 'chart': 'scatter|hist|box|heatmap'}, '画个图看看')
    assert viz['chart'] == 'scatter'


def test_algo_placeholder_string_means_no_algorithm():
    parsed = llm._to_intent({'task_type': 'classification', 'algorithm': '空字符串'}, '做分类')
    assert parsed['algorithm'] is None


def test_cluster_count_accepts_chinese_numeral():
    parsed = llm._to_intent({'task_type': 'clustering', 'n_clusters': '三'}, '分成三类')
    assert parsed['n_clusters'] == 3


def test_executor_prefers_llm_and_keeps_structure():
    fake = llm._to_intent({'task_type': 'visualize', 'chart': 'scatter',
                           'need_plot': True}, '画个散点图')
    original = llm.parse
    try:
        llm.parse = lambda text, timeout=10.0: fake
        result = executor.run_task('画个散点图', save_record=False, use_llm=True)
        assert result['parser'] == 'llm'
        assert result['intent']['task_type'] == 'visualize'
        # 结构与规则解析一致，下游所需字段齐备
        assert set(intent.parse('画个散点图')) <= set(result['intent'])
    finally:
        llm.parse = original


def test_executor_falls_back_to_rules_when_llm_returns_none():
    original = llm.parse
    try:
        llm.parse = lambda text, timeout=10.0: None
        result = executor.run_task('帮我看看这些人能不能分成几类',
                                   save_record=False, use_llm=True)
        assert result['parser'] == 'rule'
        assert result['intent']['task_type'] == 'clustering'
    finally:
        llm.parse = original


def test_executor_rule_mode_skips_llm_entirely():
    def boom(text, timeout=10.0):
        raise AssertionError('强制规则模式时不应调用大模型')

    original = llm.parse
    try:
        llm.parse = boom
        result = executor.run_task('用决策树做分类，给出准确率', save_record=False, use_llm=False)
        assert result['parser'] == 'rule'
        assert result['intent']['task_type'] == 'classification'
    finally:
        llm.parse = original
