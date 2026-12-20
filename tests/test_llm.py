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
    """每个用例前清掉大模型环境变量，测试不受本机配置影响。"""
    monkeypatch.delenv('LLM_API_KEY', raising=False)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('LLM_BASE_URL', raising=False)
    monkeypatch.delenv('LLM_MODEL', raising=False)
    yield


def test_not_configured_means_unavailable():
    """没配 Key 时 available() 为 False，解析直接返回 None。"""
    assert llm.available() is False
    assert llm.parse('把鸢尾花分成 3 类') is None


def test_config_reads_env(monkeypatch):
    """接口配置从环境变量读取，并去掉 base_url 末尾斜杠。"""
    monkeypatch.setenv('LLM_API_KEY', 'sk-test')
    monkeypatch.setenv('LLM_BASE_URL', 'http://127.0.0.1:8765/v1/')
    monkeypatch.setenv('LLM_MODEL', 'mock-model')
    cfg = llm.config()
    assert cfg['api_key'] == 'sk-test'
    assert cfg['base_url'] == 'http://127.0.0.1:8765/v1'
    assert cfg['model'] == 'mock-model'
    assert llm.available() is True


def test_timeout_defaults_and_is_configurable(monkeypatch):
    """推理型模型一句话要 15~25 秒，默认超时必须显著大于 10 秒，否则每次调用都静默失败。"""
    assert llm.config()['timeout'] >= 30
    monkeypatch.setenv('LLM_TIMEOUT', '7')
    assert llm.config()['timeout'] == 7.0
    monkeypatch.setenv('LLM_TIMEOUT', 'not-a-number')
    assert llm.config()['timeout'] == llm.DEFAULT_TIMEOUT


def test_explanation_numbers_must_match_real_metrics():
    """模型写说明时可以措辞自由，但数字必须是本地算出来的那些。"""
    metrics = {'accuracy': 0.9111, 'precision': 0.9155, 'f1': 0.9107,
               'n_test': 45, 'n_rows': 442, 'n_cols': 11}
    ok = [
        '测试集 45 条样本，准确率 91.11%。',
        '共 442 行、11 列，数值列 11 个。',
        '准确率约 91.1%，按 4 步流程完成，第 2 步是分类。',
    ]
    bad = [
        '准确率高达 95%。',
        '精确率达到 0.99，远超预期。',
        '测试集有 500 条样本。',
    ]
    for line in ok:
        assert llm.numbers_grounded(line, metrics), line
    for line in bad:
        assert not llm.numbers_grounded(line, metrics), line


def test_bogus_explanation_is_dropped_and_falls_back(monkeypatch):
    """解释里数字对不上时整句丢弃；全丢就返回 None（执行器随后用模板）。"""
    monkeypatch.setenv('LLM_API_KEY', 'sk-test')
    monkeypatch.setenv('LLM_BASE_URL', 'http://127.0.0.1:1/v1')
    monkeypatch.setenv('LLM_MODEL', 'mock-model')
    monkeypatch.setattr(llm, '_chat', lambda cfg, payload, timeout: '{"lines": ["准确率 95%。"]}')
    assert llm.explain('分类', {'name': 'x'}, {'accuracy': 0.9111}, []) is None
    assert '数字与真实指标不符' in llm.last_error()

    monkeypatch.setattr(llm, '_chat', lambda cfg, payload, timeout:
                        '{"lines": ["准确率 95%。", "测试集 45 条样本，准确率 91.11%。"]}')
    kept = llm.explain('分类', {'name': 'x'}, {'accuracy': 0.9111, 'n_test': 45}, [])
    assert kept == ['测试集 45 条样本，准确率 91.11%。']
    assert '已丢弃' in llm.last_error(), '被拦下的句子要能被界面说明'


def test_failure_reason_is_recorded_for_ui(monkeypatch):
    """调用失败不能只是返回 None，必须留下可显示的原因。"""
    monkeypatch.setenv('LLM_API_KEY', 'sk-test')
    monkeypatch.setenv('LLM_BASE_URL', 'http://127.0.0.1:1/v1')
    monkeypatch.setenv('LLM_MODEL', 'mock-model')
    assert llm.parse('初步研究糖尿病的数据特征', timeout=0.5) is None
    assert llm.last_error(), '失败原因要能被界面读到'


def test_extract_json_tolerates_fence_and_prose():
    """模型输出带 Markdown 代码块和前后废话时也能抠出 JSON。"""
    raw = '好的，解析如下：\n```json\n{"task_type": "clustering"}\n```\n完成'
    assert llm._extract_json(raw) == {'task_type': 'clustering'}


def test_to_intent_validates_task_type():
    """task_type 非法时整体作废，图表类型非法只按未指定处理。"""
    assert llm._to_intent({'task_type': 'classify'}, '随便') is None
    # 图表类型非法不再整包作废，只按「未指定图表」处理
    parsed = llm._to_intent({'task_type': 'clustering', 'chart': 'pie'}, '随便')
    assert parsed is not None and parsed['chart'] is None
    # 「全部做一遍」的宽泛请求是合法任务类型，不能当成未知意图
    full = llm._to_intent({'task_type': 'full'}, '对鸢尾花做所有能做的数据挖掘工作')
    assert full is not None and full['task_type'] == 'full'


def test_to_intent_maps_algorithm_and_chart():
    """中文算法名应映射成工具编号，数据集提示原样保留。"""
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
    """可视化任务没给图表类型时默认直方图。"""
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
    """模型照抄「空字符串」占位词应视为没有指定算法。"""
    parsed = llm._to_intent({'task_type': 'classification', 'algorithm': '空字符串'}, '做分类')
    assert parsed['algorithm'] is None


def test_cluster_count_accepts_chinese_numeral():
    """簇数写成中文「三」也能转成整数 3。"""
    parsed = llm._to_intent({'task_type': 'clustering', 'n_clusters': '三'}, '分成三类')
    assert parsed['n_clusters'] == 3


def test_thinking_mode_defaults_off_for_glm5(monkeypatch):
    """GLM-5 始终思考，应默认用最低力度 low；GLM-4.5 可关闭；其他模型不下发。"""
    monkeypatch.setenv('LLM_MODEL', 'glm-5.3-flash')
    assert llm.thinking_mode() == 'low'
    assert llm._thinking_fields() == {'thinking': {'type': 'enabled'},
                                      'reasoning_effort': 'low'}
    monkeypatch.setenv('LLM_THINKING', 'high')
    assert llm.thinking_mode() == 'high'
    assert llm._thinking_fields()['reasoning_effort'] == 'high'
    monkeypatch.setenv('LLM_MODEL', 'glm-4.5-air')
    monkeypatch.delenv('LLM_THINKING')
    assert llm.thinking_mode() == 'disabled'
    assert llm._thinking_fields() == {'thinking': {'type': 'disabled'}}
    # 不支持该参数的其他模型不下发 thinking 字段
    monkeypatch.setenv('LLM_MODEL', 'gpt-4o-mini')
    assert llm.thinking_mode() is None
    assert llm._thinking_fields() == {}


def test_executor_prefers_llm_and_keeps_structure():
    """执行器优先采用大模型解析结果，且字段结构与规则解析一致。"""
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
    """大模型返回 None 时自动退回本地规则解析。"""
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
    """use_llm=False 时完全不调用大模型。"""
    def boom(text, timeout=10.0):
        """强制规则模式时若仍调用大模型，就应让测试失败。"""
        raise AssertionError('强制规则模式时不应调用大模型')

    original = llm.parse
    try:
        llm.parse = boom
        result = executor.run_task('用决策树做分类，给出准确率', save_record=False, use_llm=False)
        assert result['parser'] == 'rule'
        assert result['intent']['task_type'] == 'classification'
    finally:
        llm.parse = original
