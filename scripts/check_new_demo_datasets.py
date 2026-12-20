"""检查 演示数据集/ 下每份 CSV 能否直接导入：行列数、缺失、目标分布、文本列、量纲跨度与推断任务类型。

只读本地文件，不写数据库、不联网。
运行：python scripts/check_new_demo_datasets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / '演示数据集'
sys.path.insert(0, str(OUT_DIR.parent))

from core.dataset_manager import infer_task_type  # noqa: E402

FILES = [
    ('门店销售流水.csv', '销售额(元)'),
    ('学生成绩是否通过.csv', '是否通过'),
    ('电商订单退货.csv', '是否退货'),
    ('用户行为分群.csv', None),
    ('医院门诊候诊时长.csv', '候诊时长(分钟)'),
    ('信用卡交易欺诈.csv', '是否欺诈'),
    ('手机套餐用户分层.csv', None),
    ('餐厅顾客满意度.csv', '满意度等级'),
    ('员工离职预测.csv', '是否离职'),
    ('健身房会员续费.csv', '是否续费'),
]


def main() -> None:
    """逐份读取演示 CSV，打印规模、目标分布、量纲跨度与推断出的任务类型。"""
    for name, target in FILES:
        path = OUT_DIR / name
        df = pd.read_csv(path, encoding='utf-8-sig')
        task = infer_task_type(df, target)
        numeric = df.select_dtypes('number')
        ratio = 0.0
        if len(numeric.columns):
            spans = (numeric.max() - numeric.min()).abs().replace(0, pd.NA).dropna()
            if len(spans):
                ratio = float(spans.max() / spans.min())

        print('=' * 72)
        print(f'{name}  {df.shape[0]} 行 × {df.shape[1]} 列   推断任务：{task}')
        text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        print(f'  缺失值合计 {int(df.isna().sum().sum())} 个；文本列 {text_cols}')
        if target:
            col = df[target]
            if pd.api.types.is_numeric_dtype(col) and col.nunique() > 30:
                print(f'  目标（连续）：最小 {col.min():.1f}，均值 {col.mean():.1f}，最大 {col.max():.1f}')
            else:
                vc = col.value_counts()
                share = (vc / len(df) * 100).round(1)
                print('  目标分布：' + '，'.join(f'{k} {v} 条({share[k]}%)' for k, v in vc.items()))
        else:
            print('  无目标列 → 导入时选「不使用目标列」，按聚类场景分析')
        print(f'  数值列跨度比约 {ratio:.1f} 倍' + ('（会提示标准化）' if ratio >= 50 else ''))


if __name__ == '__main__':
    main()
