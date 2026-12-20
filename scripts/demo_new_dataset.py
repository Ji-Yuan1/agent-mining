"""演示：生成一份新数据集，导入注册表，再用工具链完成一次完整处理。

数据为模拟生成，仅用于演示数据管理、工具化与流程编排三个环节。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import dataset_manager
from core.pipeline import Pipeline

NAME = '健身会员流失演示'
SAMPLE = ROOT / 'data' / 'samples' / 'fitness_churn_demo.csv'


def build_frame() -> pd.DataFrame:
    """按“到店频次低、合同短、无私教”更易流失的规则生成样本。"""
    rng = np.random.default_rng(20261128)
    n = 300
    age = rng.integers(18, 61, n)
    fee = rng.choice([199, 299, 399, 499], n)
    visits = np.clip(rng.gamma(2.2, 1.3, n), 0, 7).round(1)
    contract = rng.choice([1, 3, 6, 12], n, p=[0.35, 0.3, 0.2, 0.15])
    trainer = rng.choice(['yes', 'no'], n, p=[0.35, 0.65])
    channel = rng.choice(['门店', '线上', 'app'], n, p=[0.45, 0.3, 0.25])

    z = -0.95 * (visits - 3.0) - 0.26 * (contract - 3) + 1.15 * (trainer == 'no') + 0.03 * (age - 35)
    score = z + rng.normal(0, 0.75, n)
    churn = (score > 0).astype(int)

    frame = pd.DataFrame({
        'age': age,
        'monthly_fee': fee,
        'visits_per_week': visits,
        'contract_months': contract,
        'has_trainer': trainer,
        'channel': channel,
        'churn': churn,
    })

    # 人为制造缺失，用于验证缺失值填充工具
    frame.loc[rng.random(n) < 0.05, 'visits_per_week'] = np.nan
    frame.loc[rng.random(n) < 0.04, 'monthly_fee'] = np.nan
    frame.loc[rng.random(n) < 0.03, 'channel'] = np.nan
    return frame


def import_dataset(frame: pd.DataFrame) -> dict:
    """把生成好的演示数据落盘并入库，已存在同名数据集则直接复用。"""
    dataset_manager.ensure_builtin()
    for item in dataset_manager.list_datasets():
        if item['name'] == NAME:
            return item
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SAMPLE, index=False, encoding='utf-8')
    return dataset_manager.save_dataset(SAMPLE.read_bytes(), SAMPLE.name, NAME, 'churn')


def main() -> None:
    """生成数据、入库、跑完整步骤链并打印指标与图表。"""
    frame = build_frame()
    record = import_dataset(frame)
    dataset_id = record['dataset_id']

    print('=== 数据集已入库 ===')
    print(f'标识：{dataset_id}')
    print(f'名称：{record["name"]}　来源：{record["source"]}　任务类型：{record["task_type"]}')
    print(f'规模：{record["n_samples"]} 行 × {record["n_features"]} 个特征，目标列 {record["target_col"]}')
    print('字段与缺失情况：')
    for col in frame.columns:
        missing = int(frame[col].isna().sum())
        print(f'  - {col}: {frame[col].dtype}，缺失 {missing} 条，示例值 {frame[col].dropna().iloc[0]}')
    print(f'正例比例：{frame["churn"].mean():.1%}')

    pipeline = (Pipeline(dataset_id)
                .add_step('T01', {'method': 'mean'})
                .add_step('T04', {'method': 'label'})
                .add_step('T02', {})
                .add_step('T05', {'test_size': 0.3, 'random_state': 42})
                .add_step('T09', {'max_depth': 4, 'criterion': 'gini'})
                .add_step('T13', {'average': 'macro'})
                .add_step('T14', {'normalize': False})
                .add_step('T19', {'column': 'visits_per_week', 'bins': 15})
                .add_step('T22', {'method': 'pearson'}))
    out = pipeline.run()

    print('\n=== 工具链执行 ===')
    for item in out['trace']:
        print(f'{item["step"]}. {item["tool_id"]} {item["name"]}｜{item["status"]}｜{item["message"]}｜{item["seconds"]}s')
    print('\n指标：')
    for key, value in out['metrics'].items():
        print(f'  - {key}: {value}')
    print('\n图表：')
    for path in out['figures']:
        print(f'  - {path}')
    print(f'\n运行记录：outputs/runs/{out.get("run_id")}.json')
    print(f'界面复现：数据集下拉选择「{record["name"]}」，按上述步骤依次加入步骤栈即可。')


if __name__ == '__main__':
    main()
