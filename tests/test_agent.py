"""自动化链路测试：任务书示例语句、聚类、数据集不存在、表述歧义与确定性。"""
from __future__ import annotations

import pytest

from core import dataset_manager
from core.agent import executor


@pytest.fixture(scope='module', autouse=True)
def prepare():
    dataset_manager.ensure_builtin()


def test_u01_taskbook_example():
    res = executor.run_task('对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率',
                            save_record=False)
    assert res['status'] == 'success'
    assert res['intent']['task_type'] == 'classification'
    assert res['metrics']['precision'] > 0
    assert res['metrics']['recall'] > 0
    assert len(res['explanation']) >= 2
    assert '混淆矩阵' in res['plan_desc'] or 'T14' in [s['tool_id'] for s in res['plan']['steps']]


def test_u02_clustering_with_three_clusters():
    res = executor.run_task('把鸢尾花分成 3 类，看看每一类长什么样', save_record=False)
    assert res['status'] == 'success'
    assert res['intent']['n_clusters'] == 3
    assert res['metrics']['n_clusters'] == 3
    assert 'silhouette' in res['metrics']


def test_u05_digits_pca_cluster():
    res = executor.run_task('手写数字降成两维再聚类，画出来', save_record=False)
    assert res['status'] == 'success'
    assert res['intent']['n_components'] == 2
    assert res['metrics']['components'] == 2


def test_u07_unknown_dataset_asks_for_choice():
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
    res = executor.run_task('帮我看下这个数据有没有异常', save_record=False)
    assert res['status'] == 'need_clarification'
    assert '任务类型' in res['question']


def test_selection_is_deterministic():
    text = '乳腺癌数据用决策树分类，给出混淆矩阵'
    first = executor.run_task(text, save_record=False)
    second = executor.run_task(text, save_record=False)
    assert first['status'] == second['status'] == 'success'
    assert first['dataset']['dataset_id'] == second['dataset']['dataset_id']
    assert first['plan']['steps'] == second['plan']['steps']
    assert first['metrics']['accuracy'] == second['metrics']['accuracy']


def test_forced_classification_on_housing_is_unsupported_with_advice():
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
