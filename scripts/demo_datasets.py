"""演示数据集登记：把示例 CSV 按固定中文名入库，保证脚本在干净的注册表上也能复现。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import dataset_manager  # noqa: E402

SAMPLES = ROOT / 'data' / 'samples'

# (文件名, 入库显示名, 目标列)：显示名要和验证脚本里写的那句话对得上
DEMO_DATASETS = [
    ('fitness_churn_demo.csv', '健身会员流失演示', 'churn'),
    ('customer_churn_sample.csv', '客户流失样例', 'churn'),
]


def ensure_demo_dataset(filename: str, display_name: str, target_col: str | None = None) -> str:
    """确保示例 CSV 已按 display_name 入库并返回 dataset_id。

    已经登记过就复用；内容相同但名字不同（例如早期脚本按文件名入库）时改名，
    避免注册表被重建后自然语言里写的中文名匹配不到数据集。
    """
    path = SAMPLES / filename
    if not path.exists():
        raise FileNotFoundError(f'缺少示例数据文件：{path}')
    for item in dataset_manager.list_datasets():
        if item['name'] == display_name:
            return item['dataset_id']
    try:
        record = dataset_manager.save_dataset(path.read_bytes(), filename, display_name, target_col)
        return record['dataset_id']
    except ValueError as exc:
        match = re.search(r'(u_[0-9a-f]+)', str(exc))
        if not match:
            raise
        dataset_manager.rename_dataset(match.group(1), display_name)
        return match.group(1)


def ensure_all_demo_datasets() -> list[str]:
    """登记脚本用到的全部示例数据，返回 dataset_id 列表。"""
    return [ensure_demo_dataset(*item) for item in DEMO_DATASETS]


if __name__ == '__main__':
    for dataset_id in ensure_all_demo_datasets():
        print(dataset_id)