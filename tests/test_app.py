"""界面冒烟测试：确保页面能无异常渲染。"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / 'app.py'


def test_app_renders_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert '数据挖掘自动化工具' in at.title[0].value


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
