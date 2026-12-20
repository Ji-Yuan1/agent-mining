"""数据集管理测试：内置导入、重启恢复、CSV 入库、重复校验与删除。"""
from __future__ import annotations

import pytest

from core import dataset_manager


@pytest.fixture(scope='module', autouse=True)
def prepare():
    """模块内测试共享：确保内置数据集已导入。"""
    dataset_manager.ensure_builtin()


def test_builtin_iris_shape():
    """内置鸢尾花：150 行 × 4 特征 + 目标列，任务类型为分类。"""
    df, meta = dataset_manager.get_dataset('iris')
    assert df.shape == (150, 5)
    assert meta['task_type'] == 'classification'
    assert meta['n_features'] == 4
    assert meta['target_col'] == 'target'


def test_builtin_registered():
    """启动后至少登记了五个常用内置数据集。"""
    ids = {item['dataset_id'] for item in dataset_manager.list_datasets()}
    assert {'iris', 'wine', 'digits', 'breast_cancer', 'diabetes'} <= ids


def test_persistence_across_reconnect():
    """重复初始化数据库后，已有记录的校验值不变。"""
    first = dataset_manager.find_dataset('wine')
    dataset_manager.init_db()
    second = dataset_manager.find_dataset('wine')
    assert first['checksum'] == second['checksum']


def test_csv_roundtrip_and_delete():
    """上传 CSV 后能取回，删除后再查询会报不存在。"""
    payload = 'a,b,target\n1,2,0\n3,4,1\n5,6,0\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'roundtrip.csv', '临时回环集', 'target')
    df, meta = dataset_manager.get_dataset(record['dataset_id'])
    assert df.shape == (3, 3)
    assert meta['source'] == 'upload'
    assert dataset_manager.delete_dataset(record['dataset_id']) is True
    with pytest.raises(KeyError):
        dataset_manager.get_dataset(record['dataset_id'])


def test_duplicate_upload_rejected():
    """相同内容的 CSV 第二次上传会被拒绝。"""
    payload = 'x,y\n1,2\n3,4\n5,6\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'dup_a.csv', '重复集A', 'y')
    with pytest.raises(ValueError):
        dataset_manager.save_dataset(payload, 'dup_b.csv', '重复集B', 'y')
    dataset_manager.delete_dataset(record['dataset_id'])


def test_unparseable_csv_returns_readable_valueerror():
    """空文件、二进制等无法解析的 CSV 应抛 ValueError 而不是底层异常。"""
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
    """入库失败后不能残留临时文件。"""
    with pytest.raises(ValueError):
        dataset_manager.save_dataset(b'', 'empty.csv')
    assert list(dataset_manager.DATA_DIR.glob('_tmp_*')) == []


def test_rename_keeps_id_and_file():
    """改名只改显示名称，编号、文件与校验值保持不变。"""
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


def test_gbk_csv_preview_and_import_agree():
    """GBK 文件：预览（读字节）与入库必须走同一套编码探测，不能一个成一个败。"""
    text = '身高,体重,是否超标\n170,65,否\n180,90,是\n'
    payload = text.encode('gb18030')
    preview = dataset_manager.read_csv_any(payload)
    assert list(preview.columns) == ['身高', '体重', '是否超标']
    record = dataset_manager.save_dataset(payload, 'gbk.csv', 'GBK 数据', '是否超标')
    try:
        df, _ = dataset_manager.get_dataset(record['dataset_id'])
        assert df.shape == (2, 3) and list(df.columns) == list(preview.columns)
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])


def test_upload_sidecar_records_name_and_target():
    """上传数据的名称与目标列要写进旁文件：注册表丢失时据此恢复，而不是变成乱码 id。"""
    payload = 'a,b,target\n1,2,0\n3,4,1\n5,6,0\n'.encode('utf-8')
    record = dataset_manager.save_dataset(payload, 'sidecar.csv', '旁文件集', 'target')
    try:
        sidecar = dataset_manager._read_sidecar(record['dataset_id'])
        assert sidecar['name'] == '旁文件集'
        assert sidecar['target_col'] == 'target'
        dataset_manager.rename_dataset(record['dataset_id'], '改名后')
        assert dataset_manager._read_sidecar(record['dataset_id'])['name'] == '改名后'
    finally:
        dataset_manager.delete_dataset(record['dataset_id'])
    assert not dataset_manager._sidecar(record['dataset_id']).exists()


def test_orphan_upload_csv_is_registered_again(tmp_path, monkeypatch):
    """注册表被删（换机器）后，uploads 目录里的 CSV 应自动补登记，不再是看不见的孤儿。"""
    uploads = tmp_path / 'uploads'
    uploads.mkdir()
    (uploads / 'u_0123456789.csv').write_text(
        '身高,体重,是否超标\n170,65,否\n180,90,是\n', encoding='utf-8')
    monkeypatch.setattr(dataset_manager, 'UPLOAD_DIR', uploads)
    monkeypatch.setattr(dataset_manager, '_SYNCED', False)
    try:
        added = dataset_manager.sync_uploads(force=True)
        assert 'u_0123456789' in added
        meta = dataset_manager.find_dataset('u_0123456789')
        assert meta is not None
        # 没有旁文件时按最后一列当目标列、名称回退成「未命名数据集」，而不是把 id 当名字
        assert meta['target_col'] == '是否超标'
        assert meta['task_type'] == 'classification'
        assert meta['name'].startswith('未命名数据集')
    finally:
        dataset_manager.delete_dataset('u_0123456789')
        monkeypatch.setattr(dataset_manager, '_SYNCED', False)


def test_resync_keeps_no_target_clustering_dataset(tmp_path, monkeypatch):
    """注册表重建后，旁文件 target_col=null 的聚类数据仍应保持「无目标列」。"""
    import json

    uploads = tmp_path / 'uploads'
    uploads.mkdir()
    dataset_id = 'u_0123456790'
    (uploads / f'{dataset_id}.csv').write_text(
        '年龄,消费,品类\n18,120,数码\n25,80,服饰\n40,300,家居\n', encoding='utf-8')
    (uploads / f'{dataset_id}.json').write_text(json.dumps({
        'dataset_id': dataset_id, 'name': '纯聚类恢复集', 'target_col': None,
        'task_type': 'clustering', 'created_at': '2026-12-20T00:00:00',
    }, ensure_ascii=False), encoding='utf-8')
    monkeypatch.setattr(dataset_manager, 'UPLOAD_DIR', uploads)
    monkeypatch.setattr(dataset_manager, '_SYNCED', False)
    try:
        added = dataset_manager.sync_uploads(force=True)
        assert dataset_id in added
        meta = dataset_manager.find_dataset(dataset_id)
        assert meta['target_col'] is None
        assert meta['task_type'] == 'clustering'
        assert meta['n_features'] == 3
        assert meta['name'] == '纯聚类恢复集'
    finally:
        dataset_manager.delete_dataset(dataset_id)
        monkeypatch.setattr(dataset_manager, '_SYNCED', False)
