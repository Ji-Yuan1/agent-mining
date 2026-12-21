"""自动化链路测试：任务书示例语句、聚类、数据集不存在、表述歧义与确定性。"""
from __future__ import annotations

import pytest

from core import dataset_manager
from core.agent import executor


@pytest.fixture(scope='module', autouse=True)
def prepare():
    """模块内测试共享：确保内置数据集已导入。"""
    dataset_manager.ensure_builtin()


def test_u01_taskbook_example():
    """任务书示例句：朴素贝叶斯分类应跑通并输出精确率与召回率。"""
    res = executor.run_task('对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率',
                            save_record=False)
    assert res['status'] == 'success'
    assert res['intent']['task_type'] == 'classification'
    assert res['metrics']['precision'] > 0
    assert res['metrics']['recall'] > 0
    assert len(res['explanation']) >= 2
    assert '混淆矩阵' in res['plan_desc'] or 'T14' in [s['tool_id'] for s in res['plan']['steps']]


def test_u02_clustering_with_three_clusters():
    """「分成 3 类」应选 K 均值并输出 3 簇与轮廓系数。"""
    res = executor.run_task('把鸢尾花分成 3 类，看看每一类长什么样', save_record=False)
    assert res['status'] == 'success'
    assert res['intent']['n_clusters'] == 3
    assert res['metrics']['n_clusters'] == 3
    assert 'silhouette' in res['metrics']


def test_u05_digits_pca_cluster():
    """「手写数字降成两维再聚类」应走 PCA 降维到 2 维。"""
    res = executor.run_task('手写数字降成两维再聚类，画出来', save_record=False)
    assert res['status'] == 'success'
    assert res['intent']['n_components'] == 2
    assert res['metrics']['components'] == 2


def test_u07_unknown_dataset_asks_for_choice():
    """数据集不在库中时返回候选并追问，不强行执行。"""
    res = executor.run_task('用泰坦尼克数据集做分类', save_record=False)
    assert res['status'] == 'need_clarification'
    assert res['candidates']
    assert '数据集' in res['question']


def test_relation_wording_falls_back_to_heatmap():
    """界面示例句用的是口语「有没有关系」，应解析为相关性热力图而不是追问。"""
    from core.agent import intent

    parsed = intent.parse('帮我看下红酒数据里各个特征之间有没有关系')
    assert parsed['task_type'] == 'visualize'
    assert parsed['chart'] == 'heatmap'
    res = executor.run_task('帮我看下红酒数据里各个特征之间有没有关系', save_record=False)
    assert res['status'] == 'success'
    assert res['dataset']['dataset_id'] == 'wine'
    assert [step['tool_id'] for step in res['plan']['steps']] == ['T22']


def test_u08_vague_request_asks_back():
    """既没指明任务也没有可识别动作时先追问。"""
    res = executor.run_task('帮我看下这个数据有没有异常', save_record=False)
    assert res['status'] == 'need_clarification'
    assert '任务类型' in res['question']


def test_selection_is_deterministic():
    """同一句话重复执行，数据集、步骤链与指标应完全一致。"""
    text = '乳腺癌数据用决策树分类，给出混淆矩阵'
    first = executor.run_task(text, save_record=False)
    second = executor.run_task(text, save_record=False)
    assert first['status'] == second['status'] == 'success'
    assert first['dataset']['dataset_id'] == second['dataset']['dataset_id']
    assert first['plan']['steps'] == second['plan']['steps']
    assert first['metrics']['accuracy'] == second['metrics']['accuracy']


def test_forced_classification_on_housing_is_unsupported_with_advice():
    """连续目标上强行分类应被拒绝，并建议改用聚类。"""
    res = executor.run_task('对加州房价数据做分类，给出准确率',
                            dataset_id='california_housing', save_record=False)
    assert res['status'] == 'unsupported'
    assert '连续数值' in res['question']
    assert '聚类' in res['question']


def test_uploaded_dataset_can_be_named_in_sentence():
    """上传数据集不在内置词典里，按注册表名称直白匹配应能直接选中。"""
    payload = 'f1,f2,churn\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n9,10,0\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'named_check.csv', '门店复购分析集', 'churn')
    try:
        res = executor.run_task('用门店复购分析集做分类，给出准确率', save_record=False)
        assert res['status'] == 'success'
        assert res['dataset']['dataset_id'] == record['dataset_id']
        assert 'accuracy' in res['metrics']
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])


def test_hint_with_extra_suffix_still_scores():
    """用户/模型常写「xxx数据集」，多出的后缀不应让名称命不中。"""
    from core.agent import selector

    payload = 'a,b,label\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'suffix_check.csv', '客户流失样例', 'label')
    try:
        intent = {'task_type': 'classification',
                  'datasets': [{'dataset_id': '', 'terms': ['客户流失样例数据集']}]}
        scores = selector.score_datasets(intent)
        hit = next(s for s in scores if s['dataset_id'] == record['dataset_id'])
        assert hit['score'] >= 6.5
        assert any('名称命中' in reason for reason in hit['reasons'])
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])


def test_profile_request_runs_data_overview():
    """「初步研究糖尿病的数据特征」这类最简单的探索问题，规则链路也要能落地。"""
    from core.agent import intent

    parsed = intent.parse('初步研究糖尿病的数据特征')
    assert parsed['task_type'] == 'profile'
    res = executor.run_task('初步研究糖尿病的数据特征', save_record=False)
    assert res['status'] == 'success', res.get('question')
    assert [step['tool_id'] for step in res['plan']['steps']] == ['T30']
    assert res['metrics']['n_rows'] == 442
    assert any('特征概览' in line for line in res['explanation'])


def test_profile_does_not_steal_modeling_intent():
    """句子里同时出现「特征」与建模动作时，仍按建模处理。"""
    from core.agent import intent

    assert intent.parse('用决策树分类，看哪些特征最重要')['task_type'] == 'classification'
    assert intent.parse('画个图看看数据')['task_type'] == 'visualize'


def test_distribution_wording_maps_to_histogram():
    """「看看房价的分布」是画图需求，不能因为出现「房价」就跑成回归。"""
    from core.agent import intent

    parsed = intent.parse('看看加州房价的分布')
    assert parsed['task_type'] == 'visualize'
    assert parsed['chart'] == 'hist'
    res = executor.run_task('看看加州房价的分布', save_record=False)
    assert res['status'] == 'success'
    assert [step['tool_id'] for step in res['plan']['steps']] == ['T19']


def test_bare_noun_without_action_asks_back():
    """只有名词没有动作（如「看看房价」）时先追问，不默默跑完整回归链。"""
    res = executor.run_task('看看房价', save_record=False)
    assert res['status'] == 'need_clarification'
    assert '任务类型' in res['question']


def test_clustering_explanation_names_cluster_tool():
    """聚类任务的结论不能写成"完成 分类器 分析"。"""
    res = executor.run_task('把鸢尾花分成 3 类，看看每一类长什么样', save_record=False)
    assert res['status'] == 'success'
    assert any('聚类' in line and '分类器' not in line for line in res['explanation'])


def test_full_flow_request_plans_automatically():
    """「做能做的所有数据挖掘工作」这类宽泛请求应按数据集类型自动规划，而不是反问。"""
    from core.agent import intent

    text = '对鸢尾花数据集做能做的所有数据挖掘工作和处理'
    assert intent.parse(text)['task_type'] == 'full'
    res = executor.run_task(text, save_record=False)
    assert res['status'] == 'success', res.get('question')
    ids = [step['tool_id'] for step in res['plan']['steps']]
    assert ids[0] == 'T30'
    assert 'T13' in ids and 'T14' in ids
    assert res['metrics']['accuracy'] > 0
    assert any('准确率' in line for line in res['explanation'])


def test_common_processing_wording_plans_automatically():
    """「做一些常见的处理」这类口语化宽泛说法应自动规划，而不是追问。"""
    from core.agent import intent

    text = '对这个鸢尾花数据集做一些常见的处理'
    assert intent.parse(text)['task_type'] == 'full'
    res = executor.run_task(text, save_record=False)
    assert res['status'] == 'success', res.get('question')
    assert res['plan']['steps'][0]['tool_id'] == 'T30'
    assert 'accuracy' in res['metrics']


def test_repair_steps_fixes_common_llm_order_mistakes():
    """大模型编排常见错误应被确定性修补，而不是整条回退。"""
    from core.agent import executor

    steps = [
        {'tool_id': 'T30', 'params': {}},
        {'tool_id': 'T13', 'params': {}},  # 前面没有分类模型，预测结果不存在
        {'tool_id': 'T10', 'params': {}},  # 前面没有训练测试划分
    ]
    repaired, notes = executor._repair_steps(steps)
    ids = [step['tool_id'] for step in repaired]
    assert 'T13' not in ids
    assert ids.index('T05') < ids.index('T10')
    assert notes


def test_forced_dataset_skips_candidate_scoring(monkeypatch):
    """勾选「强制使用侧栏数据集」时不应再做候选检索与打分。"""
    from core.agent import selector

    def boom(intent):
        """强制数据集时若仍去打分，就应让测试失败。"""
        raise AssertionError('强制数据集时不应调用打分')

    monkeypatch.setattr(selector, 'score_datasets', boom)
    res = executor.run_task('对这份数据做一些常见的处理', dataset_id='iris', save_record=False)
    assert res['status'] == 'success'
    assert not res.get('candidates')


def test_trend_wording_gets_honest_note():
    """语句要求「预判以后走向」时，结论里要说明时序预测不在范围内。"""
    res = executor.run_task('把鸢尾花分成 3 类，看看以后会不会变', save_record=False)
    assert res['status'] == 'success'
    assert any('时间序列' in line for line in res['explanation'])


def test_hierarchical_clustering_respects_requested_cluster_count():
    """「层次聚类分成 2 类」必须真的聚成 2 簇，不能沿用默认的 3 簇。"""
    res = executor.run_task('鸢尾花做层次聚类分成 2 类', save_record=False)
    assert res['status'] == 'success', res.get('question')
    t17 = next(step for step in res['plan']['steps'] if step['tool_id'] == 'T17')
    assert t17['params'].get('n_clusters') == 2
    assert res['metrics']['n_clusters'] == 2


def test_normalize_request_is_not_overwritten_by_standardize():
    """语句要求归一化并聚类时，不应再追加会覆盖归一化结果的标准化。"""
    from core import dataset_manager
    from core.agent import intent, selector

    parsed = intent.parse('乳腺癌数据先归一化再聚类分成 2 类')
    meta = next(m for m in dataset_manager.list_datasets() if m['dataset_id'] == 'breast_cancer')
    plan = selector.build_plan(parsed, meta)
    ids = [step['tool_id'] for step in plan['steps']]
    assert 'T03' in ids
    assert 'T02' not in ids


def test_generic_predict_on_continuous_target_runs_regression():
    """连续目标数据上的通用「预测」应按回归执行，而不是报「连续数值无法分类」。"""
    res = executor.run_task('糖尿病数据预测血糖', save_record=False)
    assert res['status'] == 'success', res.get('question')
    assert res['intent']['task_type'] == 'regression'
    assert 'r2' in res['metrics']
    assert res['dataset']['dataset_id'] == 'diabetes'


def test_explicit_classification_on_continuous_target_still_gives_advice():
    """句子里明说「分类」时保持用户原意，给出无法分类的替代建议而不是偷偷改成回归。"""
    res = executor.run_task('糖尿病数据做分类', save_record=False)
    assert res['status'] == 'unsupported'
    assert '连续数值' in res['question']


def test_guard_steps_moves_scaling_after_split():
    """大模型把标准化排在划分之前时，应挪到划分之后并记录修补说明。"""
    steps = [
        {'tool_id': 'T02', 'params': {}},
        {'tool_id': 'T05', 'params': {}},
        {'tool_id': 'T08', 'params': {}},
    ]
    kept, notes = executor._guard_steps(steps, 'target')
    assert [step['tool_id'] for step in kept] == ['T05', 'T02', 'T08']
    assert any('划分之后' in note for note in notes)


def test_guard_steps_folds_scaling_into_cross_validation():
    """大模型同时给出标准化与交叉验证时，缩放并进 T25 在每一折内部完成。"""
    steps = [
        {'tool_id': 'T02', 'params': {}},
        {'tool_id': 'T25', 'params': {'algo': 'T08', 'folds': 5}},
    ]
    kept, notes = executor._guard_steps(steps, 'target')
    assert [step['tool_id'] for step in kept] == ['T25']
    assert kept[0]['params']['scale'] is True
    assert any('每一折' in note for note in notes)


def test_uploaded_name_with_suffix_matches_business_name():
    """上传名带尺寸后缀（宽表_3000x3000）时，用户只说业务名也要能对上。"""
    import pandas as pd

    from core.agent import selector

    df = pd.DataFrame({'特征甲': [11, 22, 33, 44], '特征乙': [44, 33, 22, 11], '标签': [0, 1, 0, 1]})
    rec = dataset_manager.save_dataset(df.to_csv(index=False).encode('utf-8'),
                                       'wide_demo.csv', '电商用户行为宽表_3000x3000', '标签')
    try:
        # 情形一：大模型只给出带「数据集」后缀的口语线索
        by_hint = selector.score_datasets({
            'datasets': [{'dataset_id': '', 'terms': ['电商用户行为数据集']}],
            'task_type': 'unknown', 'text': ''})
        assert by_hint[0]['dataset_id'] == rec['dataset_id']
        assert by_hint[0]['score'] >= 6

        # 情形二：没有线索，只能靠句子里念出的业务名对上
        by_sentence = selector.score_datasets({
            'datasets': [], 'task_type': 'unknown',
            'text': '对电商用户行为数据集做分类'})
        assert by_sentence[0]['dataset_id'] == rec['dataset_id']
    finally:
        dataset_manager.delete_dataset(rec['dataset_id'])
