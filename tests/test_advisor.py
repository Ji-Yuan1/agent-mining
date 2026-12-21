"""数据集顾问的建议逻辑测试：确保内置数据集可用，不联网、不依赖已有注册表。"""
import pandas as pd

from core import advisor, dataset_manager


def _meta(name_key: str) -> dict:
    """按名称关键字找到内置数据集的元信息。"""
    dataset_manager.ensure_builtin()
    for meta in dataset_manager.list_datasets():
        if name_key in meta['name']:
            return meta
    raise AssertionError(f'找不到数据集 {name_key}')


def test_classification_advice_mentions_flow_and_labels():
    """分类数据：建议要给出完整流程、可做事项与带数据集名的示例句。"""
    advice = advisor.advise(_meta('iris'))
    assert advice['task'] == 'classification'
    assert '训练测试划分' in advice['flow'] and '混淆矩阵' in advice['flow']
    assert advice['can_do'], '应给出可做的事'
    assert any('鸢尾花' in sentence for sentence in advice['sentences'])


def test_regression_advice_refuses_classification():
    """回归数据：不能建议分类，推荐流程步骤不能重复。"""
    advice = advisor.advise(_meta('california'))
    assert advice['task'] == 'regression'
    assert any('分类' in item for item in advice['cant_do'])
    assert '回归' in advice['summary']
    assert advice['flow'].count('标准化') <= 1, '流程步骤不应重复'


def test_text_and_missing_columns_lead_flow():
    """有缺失值时，「缺失值填充」必须排在推荐流程第一步。"""
    from pathlib import Path
    for meta in dataset_manager.list_datasets():
        # 注册表里可能残留文件已丢失的历史记录，跳过以免环境差异导致误报
        if not Path(meta['file_path']).exists():
            continue
        if meta.get('target_col') and meta['task_type'] == 'classification':
            advice = advisor.advise(meta)
            if '缺失值填充' in advice['flow']:
                assert advice['flow'].startswith('缺失值填充'), '填充必须排在第一步'


def test_name_that_is_dataset_id_is_not_used_in_sentences(monkeypatch):
    """数据集名若是内部编号，示例句里不能把它当名字念出来。"""
    df = pd.DataFrame({'feature_1': [1, 2, 3, 4], 'feature_2': [2, 3, 4, 5],
                       'churn': [0, 0, 1, 1]})
    monkeypatch.setattr(advisor.dataset_manager, 'get_dataset', lambda _id: (df, None))
    advice = advisor.advise({'dataset_id': 'u_ab0ab4818b', 'name': 'u_ab0ab4818b',
                             'target_col': 'churn', 'task_type': 'classification'})
    assert 'u_ab0ab4818b' not in ' '.join(advice['sentences'])
    assert '这份数据' in advice['sentences'][0]
    assert dataset_manager.display_name({'name': '鸢尾花 iris'}) == '鸢尾花 iris'
    assert dataset_manager.display_name({'name': 'u_ab0ab4818b'}) == '未命名数据集'


def test_steps_mark_flow_done_and_point_to_next(monkeypatch):
    """已加入的步骤要在推荐流程里标已完成，并把下一步指向第一个未做的。"""
    df = pd.DataFrame({'年龄': [20, 30, 40, 50], '消费': [1.0, 2.0, None, 4.0],
                       '是否续费': [0, 1, 0, 1]})
    monkeypatch.setattr(advisor.dataset_manager, 'get_dataset', lambda _id: (df, None))
    meta = {'dataset_id': 'x', 'name': '续费样例', 'target_col': '是否续费',
            'task_type': 'classification'}

    fresh = advisor.advise(meta)
    assert fresh['next_step']['tool_id'] == 'T01', '有缺失值时第一步应是填充'
    assert all(not item['done'] for item in fresh['flow_items'])

    partial = advisor.advise(meta, ['T01'])
    assert partial['next_step']['tool_id'] == 'T05'
    done_map = {item['tool_id']: item['done'] for item in partial['flow_items']}
    assert done_map['T01'] is True and done_map['T05'] is False
    assert any('步骤链里已加入' in tip for tip in partial['tips']), '填充完成后不再重复"先做填充"'

    finished = advisor.advise(meta, ['T01', 'T05', 'T10', 'T13', 'T14'])
    assert finished['next_step'] is None


def test_any_classifier_fills_the_model_slot(monkeypatch):
    """推荐里写的是随机森林，但用户加的是朴素贝叶斯，也算"训练模型"这步完成。"""
    df = pd.DataFrame({'a': [1.0, 2.0, 3.0, 4.0], 'b': [2.0, 3.0, 4.0, 5.0],
                       'label': [0, 0, 1, 1]})
    monkeypatch.setattr(advisor.dataset_manager, 'get_dataset', lambda _id: (df, None))
    meta = {'dataset_id': 'x', 'name': '样例', 'target_col': 'label', 'task_type': 'classification'}

    advice = advisor.advise(meta, ['T05', 'T08', 'T13', 'T14'])
    model_slot = advice['flow_items'][1]
    assert model_slot['done'] is True
    assert model_slot['name'] == '朴素贝叶斯', '显示用户实际选的分类器，而不是推荐里的随机森林'
    assert advice['next_step'] is None


def test_capability_counts_come_from_tool_registry():
    """建议里的「共 N 种」必须跟工具注册表的真实数量一致。"""
    from core.tool_registry import list_tools

    advice = advisor.advise(_meta('iris'))
    n_classify = sum(1 for spec in list_tools() if spec.category == 'classify')
    assert f'{n_classify} 种' in advice['can_do'][0], '分类器数量应与注册表一致'
    n_cluster = sum(1 for spec in list_tools() if spec.category == 'cluster')
    assert f'{n_cluster} 种' in advice['can_do'][2], '聚类数量应与注册表一致'

    reg = advisor.advise(_meta('california'))
    n_regression = sum(1 for spec in list_tools() if spec.category == 'regression')
    assert f'{n_regression} 种' in reg['can_do'][0], '回归模型数量应与注册表一致'
    assert '随机森林回归' in reg['flow'], '回归数据集应推荐回归流程'


def test_clustering_advice_requires_standardization(monkeypatch):
    """聚类数据：推荐流程必须包含标准化与轮廓系数，并说明不能做分类。"""
    df = pd.DataFrame({'年龄': [20, 30, 40, 50, 60], '月消费': [1, 2, 300, 4, 5],
                       '偏好品类': ['A', 'A', 'B', 'B', 'C']})
    monkeypatch.setattr(advisor.dataset_manager, 'get_dataset', lambda _id: (df, None))
    advice = advisor.advise({'dataset_id': 'x', 'name': '用户行为分群',
                             'target_col': None, 'task_type': 'clustering'})
    assert '标准化' in advice['flow'] and '轮廓系数' in advice['flow']
    assert any('分类' in item for item in advice['cant_do'])
    assert '没有答案列' in advice['summary']
