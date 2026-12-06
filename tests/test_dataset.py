"""数据集管理测试：内置导入、重启恢复、CSV 入库、重复校验与删除。"""
from __future__ import annotations

import pytest

from core import dataset_manager


@pytest.fixture(scope='module', autouse=True)
def prepare():
    dataset_manager.ensure_builtin()


def test_builtin_iris_shape():
    df, meta = dataset_manager.get_dataset('iris')
    assert df.shape == (150, 5)
    assert meta['task_type'] == 'classification'
    assert meta['n_features'] == 4
    assert meta['target_col'] == 'target'


def test_builtin_registered():
    ids = {item['dataset_id'] for item in dataset_manager.list_datasets()}
    assert {'iris', 'wine', 'digits', 'breast_cancer', 'diabetes'} <= ids


def test_persistence_across_reconnect():
    first = dataset_manager.find_dataset('wine')
    dataset_manager.init_db()
    second = dataset_manager.find_dataset('wine')
    assert first['checksum'] == second['checksum']


def test_csv_roundtrip_and_delete():
    payload = 'a,b,target\n1,2,0\n3,4,1\n5,6,0\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'roundtrip.csv', '临时回环集', 'target')
    df, meta = dataset_manager.get_dataset(record['dataset_id'])
    assert df.shape == (3, 3)
    assert meta['source'] == 'upload'
    assert dataset_manager.delete_dataset(record['dataset_id']) is True
    with pytest.raises(KeyError):
        dataset_manager.get_dataset(record['dataset_id'])


def test_duplicate_upload_rejected():
    payload = 'x,y\n1,2\n3,4\n5,6\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'dup_a.csv', '重复集A', 'y')
    with pytest.raises(ValueError):
        dataset_manager.save_dataset(payload, 'dup_b.csv', '重复集B', 'y')
    dataset_manager.delete_dataset(record['dataset_id'])


def test_unparseable_csv_returns_readable_valueerror():
    cases = [b'', b'\n\n', bytes(range(256)), b'a,b\n', b'a\n1\n2\n']
    for payload in cases:
        with pytest.raises(ValueError):
            dataset_manager.save_dataset(payload, 'bad.csv')


def test_builtin_csv_used_without_download():
    """仓库自带 CSV 的内置集应能直接读取，不依赖联网下载。"""
    df, target, task_type = dataset_manager._load_builtin_csv(
        dataset_manager.BUILTIN_DIR / 'california_housing.csv')
    assert len(df) == 20640
    assert target == 'target'
    assert task_type == 'regression'


def test_failed_save_leaves_no_temp_file():
    with pytest.raises(ValueError):
        dataset_manager.save_dataset(b'', 'empty.csv')
    assert list(dataset_manager.DATA_DIR.glob('_tmp_*')) == []


def test_rename_keeps_id_and_file():
    payload = 'p,q,target\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'rename_src.csv', '原名', 'target')
    updated = dataset_manager.rename_dataset(record['dataset_id'], '新名字')
    assert updated['name'] == '新名字'
    again = dataset_manager.find_dataset(record['dataset_id'])
    assert again['name'] == '新名字'
    assert again['file_path'] == record['file_path'] and again['checksum'] == record['checksum']
    with pytest.raises(ValueError):
        dataset_manager.rename_dataset(record['dataset_id'], '   ')
    assert dataset_manager.find_dataset(record['dataset_id'])['name'] == '新名字'
    dataset_manager.delete_dataset(record['dataset_id'])


def test_save_without_target_marks_clustering():
    """目标列传空字符串表示不设目标列，整份数据按聚类入库。"""
    payload = ('年龄,消费,品类\n18,120,数码\n25,80,服饰\n40,300,家居\n').encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'cluster_only.csv', '纯聚类集', '')
    try:
        assert record['target_col'] is None
        assert record['task_type'] == 'clustering'
        assert record['n_features'] == 3
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])


def test_float_binary_target_is_classification():
    """CSV 里标签写成 0.0/1.0 时（pandas 读成 float）仍应按分类处理，不能推成回归流程。"""
    payload = 'f1,f2,label\n1,2,0.0\n3,4,1.0\n5,6,0.0\n7,8,1.0\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'float_label.csv', '浮点标签集', 'label')
    try:
        assert record['task_type'] == 'classification'
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])


def test_chinese_columns_are_kept():
    """中文表头不能被清洗成 col/col_2，否则模型里看不出列含义。"""
    payload = '月费(元),是否续费\n199,是\n260,否\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'cn_cols.csv', '中文列名', '是否续费')
    try:
        import pandas as pd
        df, _ = dataset_manager.get_dataset(record['dataset_id'])
        assert list(df.columns) == ['月费_元', '是否续费']
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])
