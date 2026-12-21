"""本轮缺陷审计（P0/P1/P2）的回归测试，防止已修复的问题再退化。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import dataset_manager, tool_registry
from core.agent import executor, intent as intent_parser
from core.pipeline import Pipeline

APP = Path(__file__).resolve().parent.parent / 'app.py'


def _option_by_text(at: AppTest, text: str):
    """按标签精确（或包含）找到按钮，避免测试依赖按钮顺序。"""
    return next(button for button in at.button if button.label == text)


def test_run_task_error_has_top_level_message():
    """执行失败时 run_task 顶层要带出 message，界面才不会只能翻内层字典。"""
    res = executor.run_task('对乳腺癌数据集用密度聚类，给出轮廓系数并画图', save_record=False)
    assert res['status'] == 'error'
    assert '轮廓系数' in res.get('message', '') or '有效簇' in res.get('message', '')


def test_app_error_result_does_not_render_success_banner():
    """失败结果即使内层 result 仍是非空字典，也不能显示「执行完成」。"""
    res = executor.run_task('对乳腺癌数据集用密度聚类，给出轮廓系数并画图', save_record=False)
    assert res['status'] == 'error' and res.get('result')
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.session_state['agent_result'] = res
    at.session_state['nl_text'] = '对乳腺癌数据集用密度聚类，给出轮廓系数并画图'
    at.run()
    assert not at.exception
    assert not any('执行完成' in item.value for item in at.success)
    assert any('有效簇' in item.value or '轮廓系数' in item.value for item in at.error)


def test_dataset_name_does_not_hijack_intent():
    """上传数据集名称里的「预测」「是否」不能把画热力图、回归请求带偏成分类。"""
    payload = 'f1,f2,是否离职\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n9,10,0\n11,12,1\n'.encode('utf-8')
    rec = dataset_manager.save_dataset(payload, 'mask_check.csv', '员工离职预测', '是否离职')
    rec2 = dataset_manager.save_dataset(
        'f1,f2,是否通过\n2,3,0\n4,5,1\n6,7,0\n8,9,1\n'.encode('utf-8'),
        'mask_check2.csv', '学生成绩是否通过', '是否通过')
    try:
        parsed = intent_parser.parse('员工离职预测数据画个热力图，看看各特征之间的关系')
        assert parsed['task_type'] == 'visualize'
        assert parsed['chart'] == 'heatmap'

        res = executor.run_task('员工离职预测数据画个热力图，看看各特征之间的关系',
                                dataset_id=rec['dataset_id'], save_record=False)
        assert res['status'] == 'success'
        assert [s['tool_id'] for s in (res.get('plan') or {}).get('steps') or []] == ['T22']

        parsed2 = intent_parser.parse('对学生成绩是否通过数据做回归预测')
        assert parsed2['task_type'] == 'regression'
    finally:
        dataset_manager.delete_dataset(rec['dataset_id'])
        dataset_manager.delete_dataset(rec2['dataset_id'])


def test_unsupported_targetless_classification_and_regression():
    """没有目标列的聚类数据请求分类/回归，要前置返回 unsupported 和建议，而不是跑到模型才报错。"""
    payload = 'f1,f2,f3\n1,2,3\n4,5,6\n7,8,9\n10,11,12\n13,14,15\n16,17,18\n'.encode('utf-8')
    rec = dataset_manager.save_dataset(payload, 'no_target.csv', '无目标聚类演示', '')
    try:
        for text, action in (('做分类', '分类'), ('做回归', '回归')):
            res = executor.run_task(text, dataset_id=rec['dataset_id'], save_record=False)
            assert res['status'] == 'unsupported'
            assert '没有设置目标列' in res.get('question', '')
            assert action in res.get('question', '')
    finally:
        dataset_manager.delete_dataset(rec['dataset_id'])


def test_integer_continuous_target_classification_is_unsupported():
    """整数型连续目标（如房价、分钟数）请求分类，应在规划期拦截为 unsupported。"""
    rows = ['f1,f2,price']
    for i in range(60):
        rows.append(f'{i},{i * 2},{1000 + i * 7}')
    payload = ('\n'.join(rows) + '\n').encode('utf-8')
    rec = dataset_manager.save_dataset(payload, 'int_price.csv', '整数房价测试', 'price')
    try:
        assert dataset_manager.find_dataset(rec['dataset_id'])['task_type'] == 'regression'
        res = executor.run_task('做分类', dataset_id=rec['dataset_id'], save_record=False)
        assert res['status'] == 'unsupported'
        assert '连续数值' in res.get('question', '')
    finally:
        dataset_manager.delete_dataset(rec['dataset_id'])


def test_preview_and_run_resolve_dataset_consistently():
    """预演默认与真跑同口径：句子点名鸢尾花时，即使侧栏当前是加州房价也应按鸢尾花预演。"""
    text = '对鸢尾花数据集，用朴素贝叶斯分类，并给出分类结果的精确率和召回率'
    preview = executor.preview_plan(text)
    assert preview['supported']
    assert preview['dataset_name'] == '鸢尾花 iris'
    res = executor.run_task(text, save_record=False)
    assert res['status'] == 'success'
    assert res['dataset']['dataset_id'] == 'iris'

    # 显式传入数据集代表勾选「强制使用左侧数据集」：此时才锁定加州房价并提示不支持
    forced = executor.preview_plan(text, 'california_housing')
    assert not forced['supported']


def test_silhouette_excludes_density_noise():
    """密度聚类的噪声点 -1 不能当簇参与轮廓系数；只有 1 个有效簇时要明确报错。"""
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler

    df = dataset_manager.get_dataset('iris')[0]
    X = StandardScaler().fit_transform(df.iloc[:, :-1])
    labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
    assert int((labels == -1).sum()) == 34  # 固定场景前提：2 个有效簇 + 34 个噪声点
    res = Pipeline('iris', [
        {'tool_id': 'T02', 'params': {}},
        {'tool_id': 'T16', 'params': {'eps': 0.5, 'min_samples': 5}},
        {'tool_id': 'T18', 'params': {}},
    ]).run(save_record=False)
    assert res['status'] == 'success', res.get('message')
    assert res['metrics']['noise'] == 34
    assert res['metrics']['silhouette'] == pytest.approx(0.6559, abs=1e-3)
    sil_step = next(step for step in res['trace'] if step['tool_id'] == 'T18')
    assert '噪声' in sil_step['message']

    df_one = pd.DataFrame({'f1': range(150), 'f2': range(150)})
    labels_one = pd.Series([0] * 50 + [-1] * 100, index=df_one.index)
    bad = tool_registry.invoke('T18', {'data': df_one, 'labels': labels_one})
    assert bad['status'] == 'error'
    assert '有效簇不足两个' in bad['message'] and '噪声' in bad['message']


def test_cluster_plot_single_feature_has_readable_error():
    """只有一个数值特征时 T23 不能用英文 IndexError 糊弄用户。"""
    df = pd.DataFrame({'f1': [1, 2, 3, 4], 'cluster': [0, 0, 1, 1]})
    out = tool_registry.invoke('T23', {'data': df})
    assert out['status'] == 'error'
    assert '至少需要两个数值特征' in out['message']


def test_manual_regression_rejects_discrete_numeric_target():
    """离散数值目标（0/1/2）上手动跑回归链要被拦下并提示改用分类。"""
    rows = ['f1,f2,y']
    for i in range(12):
        rows.append(f'{i},{i * 2},{i % 3}')
    payload = ('\n'.join(rows) + '\n').encode('utf-8')
    rec = dataset_manager.save_dataset(payload, 'discrete_y.csv', '离散目标回归测试', 'y')
    try:
        assert dataset_manager.find_dataset(rec['dataset_id'])['task_type'] == 'classification'
        res = Pipeline(rec['dataset_id'], [
            {'tool_id': 'T05', 'params': {}},
            {'tool_id': 'T26', 'params': {}},
            {'tool_id': 'T28', 'params': {}},
        ]).run(save_record=False)
        assert res['status'] == 'error'
        assert '离散类别' in res['message'] and '分类模型' in res['message']
    finally:
        dataset_manager.delete_dataset(rec['dataset_id'])


def test_preprocess_after_split_is_flagged_and_translated():
    """T05 后再 T01 属于错序：错误要中文说明，且自动补齐检查要能发现前置缺失的 T01。"""
    rows = ['f1,f2,y']
    for i in range(12):
        rows.append(f'{i},{"" if i in (0, 3, 6, 9) else i * 2},{i % 2}')
    payload = ('\n'.join(rows) + '\n').encode('utf-8')
    rec = dataset_manager.save_dataset(payload, 'nan_order.csv', '缺序测试', 'y')
    try:
        res = Pipeline(rec['dataset_id'], [
            {'tool_id': 'T05', 'params': {}},
            {'tool_id': 'T01', 'params': {'method': 'mean'}},
            {'tool_id': 'T08', 'params': {}},
        ]).run(save_record=False)
        assert res['status'] == 'error'
        assert '缺失值填充 T01' in res['message'] and 'T05' in res['message']
        assert 'Input X contains NaN' not in res['message']
    finally:
        dataset_manager.delete_dataset(rec['dataset_id'])


def test_knn_tiny_dataset_clamps_neighbors():
    """极小数据上 KNN 自动把邻居数压到训练集条数，并明确告知。"""
    payload = 'x1,x2,y\n1,2,0\n2,3,0\n3,4,1\n4,5,1\n'.encode('utf-8')
    rec = dataset_manager.save_dataset(payload, 'tiny.csv', '极小分类测试', 'y')
    try:
        res = Pipeline(rec['dataset_id'], [
            {'tool_id': 'T05', 'params': {'test_size': 0.3, 'stratify': True}},
            {'tool_id': 'T07', 'params': {}},
            {'tool_id': 'T13', 'params': {}},
        ]).run(save_record=False)
        assert res['status'] == 'success', res.get('message')
        knn_step = next(step for step in res['trace'] if step['tool_id'] == 'T07')
        assert knn_step['metrics']['n_neighbors'] == 2
        assert '自动调为 2' in knn_step['message']
    finally:
        dataset_manager.delete_dataset(rec['dataset_id'])


def test_upload_labels_stay_unique_for_same_shape_datasets():
    """同名、同任务类型、同行列数的两份上传数据必须有两项不同下拉标签，避免互相覆盖。"""
    p1 = 'f1,f2,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n'.encode('utf-8')
    p2 = 'f1,f2,y\n2,3,1\n4,5,0\n6,7,1\n8,9,0\n'.encode('utf-8')
    r1 = dataset_manager.save_dataset(p1, 'dup1.csv', '同名碰撞测试', 'y')
    r2 = dataset_manager.save_dataset(p2, 'dup2.csv', '同名碰撞测试', 'y')
    try:
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.run()
        selector = next(item for item in at.selectbox if item.key == 'dataset_label')
        options = list(selector.options)
        assert len(options) == len(set(options))
        mine = [opt for opt in options if opt.startswith('[上传] 同名碰撞测试')]
        assert len(mine) == 2
        manage = next(item for item in at.selectbox if item.key == 'manage_pick')
        assert len(manage.options) == len(set(manage.options))
    finally:
        dataset_manager.delete_dataset(r1['dataset_id'])
        dataset_manager.delete_dataset(r2['dataset_id'])


def test_preview_strip_uses_language_named_dataset_and_respects_force_toggle():
    """界面预演条与运行同口径；只有勾选「强制使用左侧数据集」才跟随侧栏选择。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    cal = next(opt for opt in at.selectbox(key='dataset_label').options if 'california' in opt)
    at.selectbox(key='dataset_label').set_value(cal)
    at.run()
    sentence = '对鸢尾花数据集，用朴素贝叶斯分类，并给出分类结果的精确率和召回率'
    at.text_area(key='nl_text').set_value(sentence)
    at.run()
    strip = ' '.join(m.value for m in at.markdown if '预演' in m.value)
    assert '鸢尾花' in strip and '朴素贝叶斯' in strip

    at.checkbox(key='force_dataset').set_value(True)
    at.run()
    captions = ' '.join(c.value for c in at.caption if '预演' in c.value)
    assert '连续数值' in captions or '无法直接做分类' in captions


def test_history_restore_with_work_requires_confirmation_then_restores():
    """恢复历史任务想切到另一个数据集时也要确认；确认后旧草稿清掉并恢复历史内容。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    old_id = at.session_state['active_dataset_id']
    target_label = next(opt for opt in at.selectbox(key='dataset_label').options
                        if '鸢尾花' in opt)
    target_item = next(item for item in dataset_manager.list_datasets()
                       if item['dataset_id'] == 'iris')
    at.text_area(key='nl_text').set_value('当前未运行的草稿')
    at.run()
    at.session_state['pending_dataset_label'] = target_label
    at.session_state['pending_restore'] = {
        'dataset_id': target_item['dataset_id'], 'dataset_name': '鸢尾花 iris',
        'mode': '自然语言', 'text': '把鸢尾花分成 3 类', 'steps': [], 'status': 'success'}
    at.run()
    assert at.session_state['active_dataset_id'] == old_id
    assert at.session_state['nl_text'] == '当前未运行的草稿'
    assert at.session_state['confirm_switch_dataset'] is True
    assert 'pending_restore_after_switch' in at.session_state

    _option_by_text(at, '确认切换').click()
    at.run()
    assert not at.exception
    assert at.session_state['active_dataset_id'] == target_item['dataset_id']
    assert at.session_state['nl_text'] == '把鸢尾花分成 3 类'
    assert 'pending_restore_after_switch' not in at.session_state


def test_readable_error_translates_knn_neighbor_message():
    """底层 n_neighbors 英文报错即使漏到兜底，也要翻译成中文建议。"""
    msg = tool_registry._readable_error(Exception(
        'Expected n_neighbors <= n_samples_fit, but n_neighbors = 5, '
        'n_samples_fit = 2, n_samples = 2'))
    assert 'K 近邻' in msg and '邻居数' in msg and 'Expected n_neighbors' not in msg


def test_app_switching_with_draft_requires_confirmation_and_clears():
    """只写了文字草稿（还没运行）也要弹确认；确认后草稿清空，自动切换同样受保护。"""
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    old_id = at.session_state['active_dataset_id']
    other_label = next(opt for opt in at.selectbox(key='dataset_label').options if '鸢尾花' in opt)
    at.text_area[0].set_value('这是还没运行的草稿')
    at.run()

    selector = at.selectbox(key='dataset_label')
    selector.set_value(other_label)
    at.run()
    assert at.session_state['dataset_label'] != other_label
    assert at.session_state['confirm_switch_dataset'] is True
    assert at.session_state['nl_text'] == '这是还没运行的草稿'
    assert at.session_state['active_dataset_id'] == old_id

    _option_by_text(at, '确认切换').click()
    at.run()
    assert not at.exception
    assert at.session_state['active_dataset_id'] != old_id
    assert at.session_state['nl_text'] == ''
    assert 'confirm_switch_dataset' not in at.session_state

    # 即使不是手动下拉，而是入库/恢复历史走 pending_dataset_label，有草稿时也要确认
    old_id2 = at.session_state['active_dataset_id']
    at.text_area[0].set_value('第二段草稿')
    at.run()
    another = next(opt for opt in at.selectbox(key='dataset_label').options
                   if '乳腺癌' in opt and opt != at.session_state['dataset_label'])
    at.session_state['pending_dataset_label'] = another
    at.run()
    assert at.session_state['active_dataset_id'] == old_id2
    assert at.session_state['nl_text'] == '第二段草稿'
    assert at.session_state['confirm_switch_dataset'] is True


def test_app_deleting_non_current_dataset_keeps_work():
    """删除另一个上传数据集不应切走当前数据集，也不应清空当前步骤链。"""
    p1 = 'f1,f2,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n'.encode('utf-8')
    p2 = 'f1,f2,y\n10,20,1\n30,40,0\n50,60,1\n70,80,0\n'.encode('utf-8')
    r1 = dataset_manager.save_dataset(p1, 'keep_a.csv', '删除测试甲', 'y')
    r2 = dataset_manager.save_dataset(p2, 'keep_b.csv', '删除测试乙', 'y')
    try:
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.run()
        label_a = next(opt for opt in at.selectbox(key='dataset_label').options if '删除测试甲' in opt)
        label_b = next(opt for opt in at.selectbox(key='dataset_label').options if '删除测试乙' in opt)
        at.selectbox(key='dataset_label').set_value(label_a)
        at.run()
        at.session_state['steps'] = [
            {'tool_id': 'T05', 'params': {}}, {'tool_id': 'T08', 'params': {}}]
        at.run()
        at.selectbox(key='manage_pick').set_value(label_b)
        at.run()
        at.checkbox(key=f"confirm_del_{r2['dataset_id']}").set_value(True)
        at.run()
        _option_by_text(at, '删除').click()
        at.run()
        assert not at.exception
        assert at.session_state['active_dataset_id'] == r1['dataset_id']
        assert at.session_state['dataset_label'] == label_a
        assert [s['tool_id'] for s in at.session_state['steps']] == ['T05', 'T08']
    finally:
        dataset_manager.delete_dataset(r1['dataset_id'])
        dataset_manager.delete_dataset(r2['dataset_id'])