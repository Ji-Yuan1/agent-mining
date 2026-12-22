"""界面冒烟测试：确保页面能无异常渲染。"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / 'app.py'


def _open_manual(at: AppTest) -> None:
    """把主区工作模式切到「手动流程」并等待页面重跑。"""
    at.radio[0].set_value('手动流程')
    at.run()


def test_app_renders_without_exception():
    """页面首次加载不抛异常，默认进入自然语言模式并显示标题。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert '数据挖掘自动化工具' in at.title[0].value
    assert at.radio[0].value == '自然语言'


def test_sidebar_expand_button_is_not_hidden_by_css():
    """侧边栏收起后的「展开」按钮位于 stToolbar 内，样式不能把整个工具栏隐藏。"""
    source = APP.read_text(encoding='utf-8')
    assert '[data-testid="stToolbar"] {display: none;}' not in source
    assert '[data-testid="stAppDeployButton"]' in source


def test_cv_button_adds_at_most_one_step():
    """「加一步交叉验证」不能重复点击后堆出多条 T25。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    _open_manual(at)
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
    _open_manual(at)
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
    _open_manual(at)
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


def test_manual_empty_state_fills_recommended_flow_before_running():
    """手动模式空状态：点「一键填入推荐流程」只填步骤链，不自动执行；确认后点「执行流程」才运行。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    _open_manual(at)
    assert at.session_state['steps'] == []
    next(b for b in at.button if b.label == '一键填入推荐流程').click()
    at.run()
    assert not at.exception
    ids = [step['tool_id'] for step in at.session_state['steps']]
    assert 'T05' in ids and 'T13' in ids, '分类数据集推荐流程应包含划分与指标'
    assert at.session_state['manual_result'] is None, '填入步骤后不应自动执行'
    next(b for b in at.button if b.label == '执行流程').click()
    at.run()
    assert not at.exception
    res = at.session_state['manual_result']
    assert res['status'] == 'success'
    assert 'accuracy' in res['metrics'] and res['metrics']['accuracy'] > 0


def test_manual_empty_state_can_switch_to_natural_language():
    """手动模式空状态的次按钮应切回自然语言模式。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    _open_manual(at)
    next(b for b in at.button if b.label == '改用一句话自动完成').click()
    at.run()
    assert at.radio[0].value == '自然语言'


def test_natural_language_entry_runs_taskbook_example():
    """自然语言窗口（默认模式）：任务书示例问句应给出解释与精确率、召回率。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    box = next(w for w in at.text_area if w.label == '任务描述')
    box.set_value('对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率')
    at.run()
    next(b for b in at.button if b.label == '运行').click()
    at.run()
    assert not at.exception
    res = at.session_state['agent_result']
    assert res['status'] == 'success'
    metrics = res['metrics']
    assert {'accuracy', 'precision', 'recall'} <= set(metrics)
    assert res['explanation']
    assert any('结果解释' in item.value for item in at.markdown)
    assert any('解析来源' in item.value for item in at.caption)
    assert any('解析结果' in item.value for item in at.markdown)


def test_natural_language_example_button_runs_in_one_click():
    """自然语言示例胶囊：点一下应自动填入并直接执行。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    pills = at.button_group[0]
    assert any(option.startswith('当前数据推荐') for option in pills.options), pills.options
    pills.set_value(next(option for option in pills.options if option.startswith('当前数据推荐')))
    at.run()
    assert not at.exception
    res = at.session_state['agent_result']
    assert res and res['status'] in ('success', 'need_clarification', 'unsupported')


def test_reset_requires_confirmation_when_steps_exist():
    """有步骤链时「重置当前流程」先二次确认，确认后才清空。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    _open_manual(at)
    at.session_state['steps'] = [{'tool_id': 'T05', 'params': {}}]
    at.run()
    next(b for b in at.button if b.label == '重置当前流程').click()
    at.run()
    assert 'confirm_reset' in at.session_state
    assert at.session_state['confirm_reset'] is True
    assert [s['tool_id'] for s in at.session_state['steps']] == ['T05']
    next(b for b in at.button if b.label == '确认重置').click()
    at.run()
    assert at.session_state['steps'] == []
    assert 'confirm_reset' not in at.session_state


def test_mode_switch_keeps_steps_and_last_result():
    """手动 / 自然语言切换不丢步骤链与上一次结果；只有切数据集才清空。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    _open_manual(at)
    next(b for b in at.button if b.label == '一键填入推荐流程').click()
    at.run()
    next(b for b in at.button if b.label == '执行流程').click()
    at.run()
    steps_before = [s['tool_id'] for s in at.session_state['steps']]
    assert steps_before and at.session_state['manual_result']['status'] == 'success'
    at.radio[0].set_value('自然语言')
    at.run()
    assert [s['tool_id'] for s in at.session_state['steps']] == steps_before
    assert at.session_state['manual_result']['status'] == 'success'
    at.radio[0].set_value('手动流程')
    at.run()
    assert [s['tool_id'] for s in at.session_state['steps']] == steps_before
    assert at.session_state['manual_result']['status'] == 'success'


def test_upload_csv_shows_preview_and_inferred_task():
    """上传 CSV 后显示前 5 行预览、推荐目标列与推断出的任务类型。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    next(b for b in at.button if b.label == '上传 CSV 数据集').click()
    at.run()
    csv_text = '年龄,月收入,是否购买\n20,3000,否\n30,5000,是\n40,8000,是\n25,4200,否\n35,6500,是\n28,3900,否\n'
    next(item for item in at.file_uploader if item.key == 'csv_upload').upload(
        '预览样本.csv', csv_text.encode('utf-8'), 'text/csv')
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    assert at.dataframe[0].value.shape[0] == 5
    caps = [item.value for item in at.caption]
    assert any('推荐目标列' in cap and '是否购买' in cap for cap in caps), caps
    assert any('分类' in cap for cap in caps), caps


def test_dataset_switch_feedback_uses_toast():
    """切换数据集用 toast 轻提示，不再占用侧栏整行。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    selector = next(item for item in at.selectbox if item.key == 'dataset_label')
    other = next(option for option in selector.options if option != selector.value)
    selector.set_value(other)
    at.run()
    assert not at.exception
    assert any('已切换到' in item.value for item in at.toast), [t.value for t in at.toast]


def test_manual_advanced_params_are_folded():
    """手动模式的高级参数收进默认折叠的 expander，常用参数直接显示。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    _open_manual(at)
    tool_picker = next(item for item in at.selectbox if item.label == '具体工具')
    tool_picker.set_value(next(option for option in tool_picker.options if option.endswith('缺失值填充')))
    at.run()
    labels = [getattr(item, 'label', '') or item.proto.label for item in at.expander]
    assert any('高级参数' in label for label in labels), labels


def test_manual_error_offers_one_click_preprocess_fix():
    """缺 T01/T04 导致执行报错时，一键补齐预处理并重新执行成功。"""
    from core import dataset_manager

    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    next(b for b in at.button if b.label == '上传 CSV 数据集').click()
    at.run()
    csv_text = ('年龄,城市,是否续费\n25,北京,是\n,上海,否\n35,北京,是\n'
                '28,深圳,否\n45,上海,是\n31,北京,否\n')
    next(item for item in at.file_uploader if item.key == 'csv_upload').upload(
        '预处理测试.csv', csv_text.encode('utf-8'), 'text/csv')
    at.run()
    name_box = next(item for item in at.text_input if item.label == '数据集名称')
    name_box.set_value('临时预处理测试数据')
    at.run()
    next(b for b in at.button if b.label == '入库').click()
    at.run()
    created = next((item for item in dataset_manager.list_datasets()
                    if item['source'] == 'upload' and item['name'] == '临时预处理测试数据'), None)
    created_id = created['dataset_id'] if created else None
    try:
        assert created_id and created_id.startswith('u_')
        assert any('已入库并切换到' in item.value for item in at.toast)
        # 上传面板已关闭，用新会话选中新入库的数据集继续验证手动流程
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.run()
        selector = next(item for item in at.selectbox if item.key == 'dataset_label')
        selector.set_value(next(option for option in selector.options
                                if '临时预处理测试数据' in option))
        at.run()
        _open_manual(at)
        at.session_state['steps'] = [
            {'tool_id': 'T05', 'params': {}}, {'tool_id': 'T08', 'params': {}},
            {'tool_id': 'T13', 'params': {}}]
        at.run()
        next(b for b in at.button if b.label == '执行流程').click()
        at.run()
        assert at.session_state['manual_result']['status'] == 'error'
        next(b for b in at.button if b.label == '自动补齐预处理并重新执行').click()
        at.run()
        ids = [step['tool_id'] for step in at.session_state['steps']]
        assert ids[:2] == ['T01', 'T04'], ids
        assert at.session_state['manual_result']['status'] == 'success'
    finally:
        if created_id:
            dataset_manager.delete_dataset(created_id)


def test_responsive_layout_and_sidebar_rules_present():
    """小屏侧栏默认收起、窄屏并排列上下堆叠的规则保留在页面配置与样式中。"""
    source = APP.read_text(encoding='utf-8')
    assert "initial_sidebar_state='auto'" in source
    assert '@media (max-width: 900px)' in source
    assert '[data-testid="stColumn"]' in source


def test_manual_diagnosis_summary_and_recommended_next_step():
    """手动模式首屏只显示一行诊断摘要；点「推荐下一步」能直接加入工具。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    _open_manual(at)
    caps = [item.value for item in at.caption]
    assert any('**数据诊断**' in cap and '推荐流程' in cap for cap in caps), caps
    next_button = next(b for b in at.button if b.label.startswith('＋ 推荐下一步'))
    next_button.click()
    at.run()
    assert [step['tool_id'] for step in at.session_state['steps']] == ['T05']
    assert any('已加入推荐下一步' in item.value for item in at.success)


def test_header_help_sidebar_chips_and_single_run_button():
    """顶部说明收进弹层，侧栏显示数据集小标签，自然语言区只留一个「运行」主按钮。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    labels = [b.label for b in at.button]
    assert '运行' in labels and '执行' not in labels
    assert len(at.get('popover')) >= 1
    assert any('ds-chip' in item.value for item in at.sidebar.markdown)
    dataset_select = next(item for item in at.selectbox if item.key == 'dataset_label')
    assert all(option.startswith(('[内置]', '[上传]')) for option in dataset_select.options)


def test_manual_run_shows_status_banner_and_report_download():
    """手动执行完显示顶部结论条，并可下载完整 HTML 分析报告。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    _open_manual(at)
    next(b for b in at.button if b.label == '一键填入推荐流程').click()
    at.run()
    next(b for b in at.button if b.label == '执行流程').click()
    at.run()
    assert not at.exception
    assert any('**执行完成**' in item.value for item in at.success)
    download_labels = [getattr(node, 'label', '') or node.proto.label
                       for node in at.get('download_button')]
    assert any('下载完整分析报告（HTML）' in label for label in download_labels), download_labels


def test_theme_config_defines_cohesive_palette():
    """主题配置存在：主色、圆角与字体层级统一，不覆盖工具栏行为。"""
    config = APP.parent / '.streamlit' / 'config.toml'
    text = config.read_text(encoding='utf-8')
    assert 'primaryColor' in text and 'buttonRadius' in text
    assert 'toolbarMode' not in text


def test_css_does_not_override_streamlit_icon_fonts():
    """自定义样式不能全局覆盖 font-family，否则 expander 等图标会变成英文连字。"""
    source = APP.read_text(encoding='utf-8')
    style = source.split('<style>', 1)[1].split('</style>', 1)[0]
    assert 'font-family:' not in style
    assert '[class*="st-"]' not in style


def test_mode_bar_is_sticky_and_data_reads_are_cached():
    """模式切换条滚动吸顶，且数据集与诊断按校验和缓存，切换模式不必重复读盘统计。"""
    source = APP.read_text(encoding='utf-8')
    assert "key='mode_bar'" in source
    assert '.st-key-mode_bar' in source and 'position: sticky' in source
    assert 'def _load_frame' in source and 'def _cached_advice' in source
    assert 'get_advice(meta' in source


def test_redesigned_layout_hooks_present():
    """新版视觉布局：Hero、模式条、手动两栏、自然语言输入区共用同一套白卡片挂点。"""
    source = APP.read_text(encoding='utf-8')
    for token in ("key='hero'", "key='mode_bar'", "key='nl_composer'",
                  "key='manual_tools_panel'", "key='manual_steps_panel'",
                  "key='tool_info'", "key='empty_steps'", "key='upload_panel'",
                  '.st-key-hero', '.st-key-mode_bar', '.st-key-nl_composer',
                  '.st-key-manual_tools_panel', '.st-key-manual_steps_panel',
                  '.st-key-tool_info', '.st-key-empty_steps',
                  '[data-testid="stBaseButton-primary"]', '.hero-badge', '.mode-context'):
        assert token in source, token
    # 全页统一蓝色单色系，不再混用蓝紫渐变
    assert '#4F46E5' not in source and '#F5F3FF' not in source
