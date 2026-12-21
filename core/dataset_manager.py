"""数据集注册表：SQLite 存储、内置数据集导入、CSV 入库与统一取数接口。"""
from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
import io
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn import datasets

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
BUILTIN_DIR = DATA_DIR / 'builtin'
UPLOAD_DIR = DATA_DIR / 'uploads'
DB_PATH = DATA_DIR / 'registry.db'

# (数据集标识, 中文名称, 加载函数)
BUILTIN_SETS = [
    ('iris', '鸢尾花 iris', datasets.load_iris),
    ('wine', '红酒 wine', datasets.load_wine),
    ('digits', '手写数字 digits', datasets.load_digits),
    ('breast_cancer', '乳腺癌 breast_cancer', datasets.load_breast_cancer),
    ('diabetes', '糖尿病 diabetes', datasets.load_diabetes),
    ('california_housing', '加州房价 california_housing', datasets.fetch_california_housing),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    source     TEXT NOT NULL,
    task_type  TEXT NOT NULL,
    n_samples  INTEGER NOT NULL,
    n_features INTEGER NOT NULL,
    target_col TEXT,
    file_path  TEXT NOT NULL,
    checksum   TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _connect() -> sqlite3.Connection:
    """打开 SQLite 连接，并让查询结果支持按列名访问。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def connection():
    """提交后关闭连接，避免句柄泄漏。"""
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


SKIP_FILE = DATA_DIR / 'builtin_skip.json'


def _skip_keys() -> set[str]:
    """读取加载失败、需要跳过的内置数据集编号集合。"""
    if not SKIP_FILE.exists():
        return set()
    try:
        return set(json.loads(SKIP_FILE.read_text(encoding='utf-8')))
    except (json.JSONDecodeError, OSError):
        return set()


def _mark_skip(key: str) -> None:
    """记录一个加载失败的内置数据集，避免每次启动都重复尝试。"""
    keys = _skip_keys()
    keys.add(key)
    SKIP_FILE.write_text(json.dumps(sorted(keys), ensure_ascii=False), encoding='utf-8')


def _slug(text: str) -> str:
    """把文件名转成只含字母、数字、下划线与中文的安全文件名片段。"""
    clean = re.sub(r'[^0-9A-Za-z\u4e00-\u9fa5]+', '_', text).strip('_')
    return clean or 'dataset'


def _clean_columns(columns) -> list[str]:
    """规范化列名：保留中文，括号、空格与标点转下划线，避免解析时产生非法标识。"""
    out = []
    for col in columns:
        name = str(col).strip()
        name = name.replace(' (cm)', '_cm').replace('(', '_').replace(')', '')
        name = re.sub(r'\s+', '_', name)
        # 汉字、字母、数字与下划线保留，其余字符折叠成下划线（中文列名不再被抹成 col）
        name = re.sub(r'[^\w\u4e00-\u9fa5]+', '_', name).strip('_')
        out.append(name or 'col')
    # 去重，保持顺序
    seen: dict[str, int] = {}
    result = []
    for name in out:
        if name in seen:
            seen[name] += 1
            result.append(f'{name}_{seen[name]}')
        else:
            seen[name] = 1
            result.append(name)
    return result


def infer_task_type(df: pd.DataFrame, target_col: str | None) -> str:
    """按目标列推断任务类型：无目标列为聚类，离散取值为分类，连续取值为回归。"""
    if not target_col or target_col not in df.columns:
        return 'clustering'
    series = df[target_col]
    if not pd.api.types.is_numeric_dtype(series):
        return 'classification'
    unique = series.nunique(dropna=True)
    # 数值目标以 20 个不同取值为界：与工具层 is_continuous_target 保持同一口径，
    # 避免出现「数据集判成分类、分类工具却按 >20 校验拒绝」的自相矛盾
    if pd.api.types.is_integer_dtype(series) and unique <= 20:
        return 'classification'
    # 0.0/1.0 这类浮点标签本质是类别（CSV 里带小数点很常见），
    # 取值很少且都是整数时按分类处理，否则会被误判成回归、推荐出回归流程
    if pd.api.types.is_float_dtype(series) and 1 < unique <= 20:
        values = series.dropna()
        if bool((values == values.round()).all()):
            return 'classification'
    return 'regression'


def _bunch_to_frame(bunch) -> tuple[pd.DataFrame, str, str]:
    """把 sklearn 数据集转换为 DataFrame，返回 (数据, 目标列名, 任务类型)。"""
    columns = _clean_columns(bunch.feature_names)
    df = pd.DataFrame(bunch.data, columns=columns)
    target = pd.Series(bunch.target)
    names = getattr(bunch, 'target_names', None)
    if names is not None and len(names) == target.nunique() and not pd.api.types.is_float_dtype(target):
        target = target.map(lambda i: str(names[int(i)]))
    df['target'] = target.values
    task_type = infer_task_type(df, 'target')
    return df, 'target', task_type


def checksum_of(path: Path) -> str:
    """计算文件的 SHA-256，用于判断同一文件是否重复入库。"""
    sha = hashlib.sha256()
    sha.update(path.read_bytes())
    return sha.hexdigest()


def _first_line(source) -> str:
    """取文件首行文本，用于判断分隔符；读不出来返回空串。"""
    try:
        if isinstance(source, (bytes, bytearray)):
            raw = bytes(source)[:8192]
        else:
            with open(source, 'rb') as handle:
                raw = handle.read(8192)
    except OSError:
        return ''
    for encoding in ('utf-8-sig', 'utf-8', 'gb18030'):
        try:
            return raw.decode(encoding).splitlines()[0]
        except (UnicodeDecodeError, IndexError):
            continue
    return ''


def read_csv_any(source, nrows: int | None = None) -> pd.DataFrame:
    """读取 CSV（文件路径或字节流），返回列名已清洗的 DataFrame。

    先用 C 引擎按逗号快速读取（大文件比 python 引擎快一个数量级），
    只有首行出现分号/制表符/竖线等其它分隔符时，才退回 python 引擎做分隔符探测。
    nrows 用于只读前若干行做预览，避免把整份大文件读进内存。
    """
    head = _first_line(source)
    need_sniff = (',' not in head) and any(ch in head for ch in ';\t|')
    attempts = [(None, 'python')] if need_sniff else [(',', 'c'), (None, 'python')]
    last: Exception | None = None
    for encoding in ('utf-8-sig', 'utf-8', 'gb18030'):
        for sep, engine in attempts:
            try:
                if isinstance(source, (bytes, bytearray)):
                    df = pd.read_csv(io.BytesIO(bytes(source)), sep=sep, engine=engine,
                                     encoding=encoding, nrows=nrows)
                else:
                    df = pd.read_csv(source, sep=sep, engine=engine,
                                     encoding=encoding, nrows=nrows)
            except (UnicodeDecodeError, csv.Error, pd.errors.EmptyDataError,
                    pd.errors.ParserError) as exc:
                last = exc
                continue
            df.columns = _clean_columns(df.columns)
            return df
    raise ValueError(f'CSV 解析失败，请检查文件编码与分隔符：{last}')


_read_csv_any = read_csv_any


def _sidecar(dataset_id: str) -> Path:
    """上传数据的元信息旁文件：注册表被删/换机器时用它恢复名称与目标列。"""
    return UPLOAD_DIR / f'{dataset_id}.json'


def _read_sidecar(dataset_id: str) -> dict:
    """读取上传数据的元信息旁文件；文件不存在或损坏时返回空字典。"""
    path = _sidecar(dataset_id)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_sidecar(record: dict) -> None:
    """把名称、目标列等元信息写入旁文件，写失败不影响主流程。"""
    payload = {key: record.get(key) for key in ('dataset_id', 'name', 'target_col',
                                                'task_type', 'created_at')}
    try:
        _sidecar(record['dataset_id']).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    except OSError:
        pass


# 进程内只自动补登记一次；测试或显式 force=True 可重新扫描
_SYNCED = False


def sync_uploads(force: bool = False) -> list[str]:
    """把 uploads 目录里存在、但注册表里没有的 CSV 自动补登记。

    registry.db 不入库（换机器会重建），而上传的 CSV 会跟着仓库走；
    没有这一步，克隆后这些 CSV 就成了界面上看不见的孤儿文件。
    返回本次补登记的数据集编号。
    """
    global _SYNCED
    if _SYNCED and not force:
        return []
    _SYNCED = True
    added: list[str] = []
    if not UPLOAD_DIR.exists():
        return added
    with connection() as conn:
        rows = {row['dataset_id']: dict(row)
                for row in conn.execute('SELECT * FROM datasets').fetchall()}
        for path in sorted(UPLOAD_DIR.glob('u_*.csv')):
            dataset_id = path.stem
            meta = _read_sidecar(dataset_id)
            existing = rows.get(dataset_id)
            if existing and Path(existing['file_path']).exists():
                if not meta:
                    _write_sidecar(existing)   # 老数据补一份旁文件，方便下次恢复
                continue
            try:
                df = _read_csv_any(path)
            except (OSError, ValueError):
                continue
            if df.empty or df.shape[1] < 2:
                continue
            if 'target_col' in meta:
                side_target = meta.get('target_col')
                # 旁文件里 target_col 为 null 表示「不设目标列」（聚类数据），
                # 不能当成缺失而回退到最后一列，否则重建注册表后聚类数据会变成分类数据
                if side_target in (None, ''):
                    target = None
                else:
                    target = side_target if side_target in df.columns else df.columns[-1]
            else:
                target = df.columns[-1]
            record = {
                'dataset_id': dataset_id,
                'name': str(meta.get('name') or f'未命名数据集（{dataset_id}）'),
                'source': 'upload',
                'task_type': str(meta.get('task_type') or infer_task_type(df, target)),
                'n_samples': len(df),
                'n_features': df.shape[1] - (1 if target else 0),
                'target_col': target,
                'file_path': str(path),
                'checksum': checksum_of(path),
                'created_at': str(meta.get('created_at')
                                  or datetime.fromtimestamp(path.stat().st_mtime)
                                  .isoformat(timespec='seconds')),
            }
            _insert(conn, record)
            _write_sidecar(record)
            added.append(dataset_id)
    return added


def init_db() -> None:
    """建表并初始化注册表，首次运行或数据库丢失时调用。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BUILTIN_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with connection() as conn:
        conn.executescript(SCHEMA)
    sync_uploads()


def _insert(conn, record: dict) -> None:
    """按主键 INSERT OR REPLACE 写入一条数据集记录。"""
    columns = ('dataset_id,name,source,task_type,n_samples,n_features,'
               'target_col,file_path,checksum,created_at')
    placeholders = ','.join(f':{name}' for name in columns.split(','))
    conn.execute(
        f'INSERT OR REPLACE INTO datasets ({columns}) VALUES ({placeholders})',
        record,
    )


def _load_builtin_csv(path: Path) -> tuple[pd.DataFrame, str, str]:
    """直接从随仓库分发的 CSV 读取内置数据，避免联网下载。"""
    df = pd.read_csv(path)
    target = 'target' if 'target' in df.columns else None
    return df, target, infer_task_type(df, target)


def ensure_builtin(force: bool = False) -> list[str]:
    """导入内置数据集，已存在则跳过。返回本次新增的数据集标识。"""
    init_db()
    added: list[str] = []
    existing = {row['dataset_id'] for row in list_datasets()}
    skipped = _skip_keys()
    for key, label, loader in BUILTIN_SETS:
        if key in existing and not force:
            continue
        if key in skipped and not force:
            continue
        path = BUILTIN_DIR / f'{key}.csv'
        if path.exists() and path.stat().st_size > 0 and not force:
            # 仓库里已带成品 CSV 时直接读取，断网也能用
            try:
                df, target, task_type = _load_builtin_csv(path)
            except (OSError, ValueError, pd.errors.ParserError):
                _mark_skip(key)
                continue
        else:
            try:
                bunch = loader()
            except Exception:
                _mark_skip(key)
                continue
            df, target, task_type = _bunch_to_frame(bunch)
            df.to_csv(path, index=False, encoding='utf-8')
        record = {
            'dataset_id': key,
            'name': label,
            'source': 'builtin',
            'task_type': task_type,
            'n_samples': len(df),
            'n_features': df.shape[1] - 1,
            'target_col': target,
            'file_path': str(path),
            'checksum': checksum_of(path),
            'created_at': datetime.now().isoformat(timespec='seconds'),
        }
        with connection() as conn:
            _insert(conn, record)
        added.append(key)
    return added


def list_datasets(task_type: str | None = None) -> list[dict]:
    """列出注册表中的数据集记录，可按任务类型过滤。"""
    init_db()
    with connection() as conn:
        rows = conn.execute('SELECT * FROM datasets ORDER BY source, name').fetchall()
    items = [dict(row) for row in rows]
    if task_type:
        items = [item for item in items if item['task_type'] == task_type]
    return items


def find_dataset(dataset_id: str) -> dict | None:
    """按数据集编号查一条记录，查不到返回 None。"""
    for item in list_datasets():
        if item['dataset_id'] == dataset_id:
            return item
    return None


def get_dataset(dataset_id: str) -> tuple[pd.DataFrame, dict]:
    """按编号取出 DataFrame 与元信息，供工具层与界面使用。"""
    meta = find_dataset(dataset_id)
    if meta is None:
        raise KeyError(f'数据集不存在：{dataset_id}')
    path = Path(meta['file_path'])
    if not path.exists():
        raise FileNotFoundError(f'数据文件缺失：{path}')
    df = pd.read_csv(path)
    return df, meta


def save_dataset(content: bytes, filename: str, name: str | None = None,
                 target_col: str | None = None, task_type: str | None = None) -> dict:
    """CSV 入库：编码探测、类型推断、默认目标列、重名校验；可手动覆盖任务类型。"""
    init_db()
    raw = DATA_DIR / f'_tmp_{_slug(filename)}'
    raw.write_bytes(content)
    try:
        df = _read_csv_any(raw)
    finally:
        raw.unlink(missing_ok=True)
    df = df.dropna(axis=1, how='all')
    if df.empty or df.shape[1] < 2:
        raise ValueError('数据至少需要一列特征与一列目标')
    # target_col 传空字符串表示「不设目标列」，整份数据按聚类处理
    if target_col == '':
        target = None
    elif target_col in (None, *tuple(df.columns)):
        target = target_col if target_col in df.columns else df.columns[-1]
    else:
        target = df.columns[-1]
    task_type = task_type if task_type in ('classification', 'clustering', 'regression') else infer_task_type(df, target)
    if target is None:
        task_type = 'clustering'
    digest = hashlib.sha256(df.to_csv(index=False).encode('utf-8')).hexdigest()
    for item in list_datasets():
        if item['checksum'] == digest:
            raise ValueError(f'该数据已存在：{item["name"]}（{item["dataset_id"]}）')
    display = name or Path(filename).stem
    dataset_id = 'u_' + digest[:10]
    path = UPLOAD_DIR / f'{dataset_id}.csv'
    df.to_csv(path, index=False, encoding='utf-8')
    record = {
        'dataset_id': dataset_id,
        'name': display,
        'source': 'upload',
        'task_type': task_type,
        'n_samples': len(df),
        'n_features': df.shape[1] - (1 if target else 0),
        'target_col': target,
        'file_path': str(path),
        'checksum': digest,
        'created_at': datetime.now().isoformat(timespec='seconds'),
    }
    with connection() as conn:
        _insert(conn, record)
    _write_sidecar(record)
    return record


def delete_dataset(dataset_id: str) -> bool:
    """删除数据记录与对应 CSV 文件，返回是否删除成功。"""
    meta = find_dataset(dataset_id)
    if meta is None:
        return False
    path = Path(meta['file_path'])
    if path.exists():
        path.unlink()
    _sidecar(dataset_id).unlink(missing_ok=True)
    with connection() as conn:
        conn.execute('DELETE FROM datasets WHERE dataset_id = ?', (dataset_id,))
    return True


def rename_dataset(dataset_id: str, new_name: str) -> dict:
    """修改数据集显示名称，标识与文件不变，返回更新后的记录。"""
    meta = find_dataset(dataset_id)
    if meta is None:
        raise KeyError(f'数据集不存在：{dataset_id}')
    name = (new_name or '').strip()
    if not name:
        raise ValueError('数据集名称不能为空')
    with connection() as conn:
        conn.execute('UPDATE datasets SET name = ? WHERE dataset_id = ?', (name, dataset_id))
    meta['name'] = name
    if meta.get('source') == 'upload':
        _write_sidecar(meta)   # 名称同步进旁文件，重建注册表时不会丢
    return meta


def update_target(dataset_id: str, target_col: str | None) -> dict:
    """修改目标列并重算任务类型，返回更新后的记录。

    target_col 传空表示「不设目标列」（按聚类处理）。数据文件本身不动，
    只改注册表与旁文件，因此同一份数据可以在分类 / 回归 / 聚类之间随时切换。
    """
    meta = find_dataset(dataset_id)
    if meta is None:
        raise KeyError(f'数据集不存在：{dataset_id}')
    path = Path(meta['file_path'])
    if not path.exists():
        raise FileNotFoundError(f'数据文件缺失：{path}')
    # 只读表头与目标列这一列：宽表（几千列）不必整份读入
    columns = list(pd.read_csv(path, nrows=0).columns)
    target = (target_col or '').strip() or None
    if target is not None and target not in columns:
        raise ValueError(f'数据里没有「{target}」这一列')
    task_type = infer_task_type(pd.read_csv(path, usecols=[target]), target) if target else 'clustering'
    n_features = len(columns) - (1 if target else 0)
    with connection() as conn:
        conn.execute('UPDATE datasets SET target_col = ?, task_type = ?, n_features = ? '
                     'WHERE dataset_id = ?', (target, task_type, n_features, dataset_id))
    meta.update({'target_col': target, 'task_type': task_type, 'n_features': n_features})
    if meta.get('source') == 'upload':
        _write_sidecar(meta)   # 目标列同步进旁文件，重建注册表后不会被覆盖回去
    return meta


_ID_LIKE = re.compile(r'^[ud]_[0-9a-f]{8,}$')

def display_name(record: dict, fallback: str = '未命名数据集') -> str:
    """显示用名称：历史记录里 name 被写成了数据集标识时，回退成「未命名数据集」。"""
    name = str(record.get('name') or '').strip()
    if not name or _ID_LIKE.match(name):
        return fallback
    return name
