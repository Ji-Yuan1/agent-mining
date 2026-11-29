"""数据集顾问的建议逻辑测试：只读内置数据集，不联网、不建库。"""
import pandas as pd

from core import advisor, dataset_manager


def _meta(name_key: str) -> dict:
    for meta in dataset_manager.list_datasets():
        if name_key in meta['name']:
            return meta
    raise AssertionError(f'找不到数据集 {name_key}')


def test_classification_advice_mentions_flow_and_labels():
    advice = advisor.advise(_meta('iris'))
    assert advice['task'] == 'classification'
    assert '训练测试划分' in advice['flow'] and '混淆矩阵' in advice['flow']
    assert advice['can_do'], '应给出可做的事'
    assert any('鸢尾花' in sentence for sentence in advice['sentences'])


def test_regression_advice_refuses_classification():
    advice = advisor.advise(_meta('california'))
    assert advice['task'] == 'regression'
    assert any('分类' in item for item in advice['cant_do'])
    assert '回归' in advice['summary']
    assert advice['flow'].count('标准化') <= 1, '流程步骤不应重复'


def test_text_and_missing_columns_lead_flow():
    for meta in dataset_manager.list_datasets():
        if meta.get('target_col') and meta['task_type'] == 'classification':
            advice = advisor.advise(meta)
            if '缺失值填充' in advice['flow']:
                assert advice['flow'].startswith('缺失值填充'), '填充必须排在第一步'


def test_name_that_is_dataset_id_is_not_used_in_sentences(monkeypatch):
    df = pd.DataFrame({'feature_1': [1, 2, 3, 4], 'feature_2': [2, 3, 4, 5],
                       'churn': [0, 0, 1, 1]})
    monkeypatch.setattr(advisor.dataset_manager, 'get_dataset', lambda _id: (df, None))
    advice = advisor.advise({'dataset_id': 'u_ab0ab4818b', 'name': 'u_ab0ab4818b',
                             'target_col': 'churn', 'task_type': 'classification'})
    assert 'u_ab0ab4818b' not in ' '.join(advice['sentences'])
    assert '这份数据' in advice['sentences'][0]
    assert dataset_manager.display_name({'name': '鸢尾花 iris'}) == '鸢尾花 iris'
    assert dataset_manager.display_name({'name': 'u_ab0ab4818b'}) == '未命名数据集'


def test_capability_counts_come_from_tool_registry():
    from core.tool_registry import list_tools

    advice = advisor.advise(_meta('iris'))
    n_classify = sum(1 for spec in list_tools() if spec.category == 'classify')
    assert f'{n_classify} 种' in advice['can_do'][0], '分类器数量应与注册表一致'
    n_cluster = sum(1 for spec in list_tools() if spec.category == 'cluster')
    assert f'{n_cluster} 种' in advice['can_do'][2], '聚类数量应与注册表一致'

    reg = advisor.advise(_meta('california'))
    assert f'{len(list_tools())} 个工具' in reg['cant_do'][1]


def test_clustering_advice_requires_standardization(monkeypatch):
    df = pd.DataFrame({'年龄': [20, 30, 40, 50, 60], '月消费': [1, 2, 300, 4, 5],
                       '偏好品类': ['A', 'A', 'B', 'B', 'C']})
    monkeypatch.setattr(advisor.dataset_manager, 'get_dataset', lambda _id: (df, None))
    advice = advisor.advise({'dataset_id': 'x', 'name': '用户行为分群',
                             'target_col': None, 'task_type': 'clustering'})
    assert '标准化' in advice['flow'] and '轮廓系数' in advice['flow']
    assert any('分类' in item for item in advice['cant_do'])
    assert '没有答案列' in advice['summary']
