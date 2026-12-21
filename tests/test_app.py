"""界面冒烟测试：确保页面能无异常渲染。"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / 'app.py'


def test_app_renders_without_exception():
    """页面首次加载不抛异常，并显示标题。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert '数据挖掘自动化工具' in at.title[0].value


def test_sidebar_expand_button_is_not_hidden_by_css():
    """侧边栏收起后的「展开」按钮位于 stToolbar 内，样式不能把整个工具栏隐藏。"""
    source = APP.read_text(encoding='utf-8')
    assert '[data-testid="stToolbar"] {display: none;}' not in source
    assert '[data-testid="stAppDeployButton"]' in source


def test_cv_button_adds_at_most_one_step():
    """「加一步交叉验证」不能重复点击后堆出多条 T25。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.session_state['steps'] = []
    at.run()
    cv_buttons = [button for button in at.button if button.label.startswith('＋ 加一步交叉验证')]
    assert cv_buttons, '分类数据集应提供交叉验证快捷按钮'
    cv_buttons[0].click()
    at.run()
    assert sum(1 for step in at.session_state['steps'] if step['tool_id'] == 'T25') == 1
    cv_buttons = [button for button in at.button if button.label.startswith('＋ 加一步交叉验证')]
    assert cv_buttons[0].disabled is True, '已有交叉验证时按钮应禁用'


def test_delete_step_button_deletes_exact_row():
    """每行一个删除按钮：点第 3 步必须删第 3 步，并回显删掉的是哪一步。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.session_state['steps'] = [
        {'tool_id': 'T05', 'params': {}},
        {'tool_id': 'T08', 'params': {}},
        {'tool_id': 'T13', 'params': {}},
        {'tool_id': 'T14', 'params': {}},
    ]
    at.run()
    [button for button in at.button if button.label == '删第 3 步'][0].click()
    at.run()
    assert [step['tool_id'] for step in at.session_state['steps']] == ['T05', 'T08', 'T14']
    assert any('第 3 步：分类指标' in item.value for item in at.success)


def test_branch_compare_panel_produces_diff_table():
    """手动模式的分支对比：点一下应给出「指标 / 方案 A / 方案 B / 差值」四列表。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.session_state['branch_a'] = [
        {'tool_id': 'T02', 'params': {}}, {'tool_id': 'T05', 'params': {}},
        {'tool_id': 'T08', 'params': {}}, {'tool_id': 'T13', 'params': {}}]
    at.session_state['branch_b'] = [
        {'tool_id': 'T05', 'params': {}}, {'tool_id': 'T08', 'params': {}},
        {'tool_id': 'T13', 'params': {}}]
    at.run()
    buttons = [b for b in at.button if b.label == '对比 A 与 B']
    assert buttons, '手动模式应有分支对比入口'
    buttons[0].click()
    at.run()
    assert not at.exception
    tables = [list(d.value.columns) for d in at.dataframe]
    assert any('差值（B−A）' in columns for columns in tables), tables


def test_manual_recommended_flow_runs_end_to_end():
    """手动模式：一键填入推荐流程 → 执行流程 → 结果区出现指标。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.session_state['steps'] = []
    at.run()
    [b for b in at.button if b.label == '一键填入推荐流程'][0].click()
    at.run()
    ids = [step['tool_id'] for step in at.session_state['steps']]
    assert 'T05' in ids and 'T13' in ids, '分类数据集推荐流程应包含划分与指标'
    [b for b in at.button if b.label == '执行流程'][0].click()
    at.run()
    assert not at.exception
    res = at.session_state['manual_result']
    assert res['status'] == 'success'
    assert 'accuracy' in res['metrics'] and res['metrics']['accuracy'] > 0


def test_natural_language_entry_runs_taskbook_example():
    """自然语言窗口：任务书示例问句应直接给出准确率、精确率与召回率。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value('自然语言')
    at.run()
    box = next(w for w in at.text_area if w.label == '任务描述')
    box.set_value('对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率')
    at.run()
    next(b for b in at.button if b.label == '执行').click()
    at.run()
    assert not at.exception
    res = at.session_state['agent_result']
    assert res['status'] == 'success'
    metrics = res['metrics']
    assert {'accuracy', 'precision', 'recall'} <= set(metrics)
    assert res['explanation']
