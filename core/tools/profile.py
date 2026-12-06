"""数据概览工具：逐列看清类型、缺失、取值范围与最常见取值。

「先了解数据」是数据挖掘的第一步，也是最容易被漏掉的一步：不知道哪列是文字、
哪列有空值、取值范围差多少，后面选工具就只能靠猜。这个工具把描述统计做成一屏表格。
"""
from __future__ import annotations

import pandas as pd

from ..tool_registry import ToolSpec, result, tool


@tool(ToolSpec(
    'T30', '数据概览', 'profile',
    '逐列列出类型、缺失、取值范围、均值与最常见取值，先看清数据再选方法',
    outputs=['table'], task_types=['classification', 'clustering', 'regression'], priority='P0'))
def profile_columns(ctx: dict) -> dict:
    """输出每列一行的概览表，返回统一结构（data=表格，metrics=规模统计）。"""
    df = ctx.get('data')
    if df is None:
        raise KeyError('data')
    target = ctx.get('target')
    rows = []
    for col in df.columns:
        series = df[col]
        numeric = pd.api.types.is_numeric_dtype(series)
        row = {
            '列名': (f'{col}（目标列）' if col == target else col),
            '类型': '数值' if numeric else '文字',
            '非空': int(series.notna().sum()),
            '缺失': int(series.isna().sum()),
            '唯一值': int(series.nunique(dropna=True)),
            '最小': '—',
            '最大': '—',
            '均值': '—',
            '最常见取值': '—',
        }
        if numeric:
            valid = series.dropna()
            if len(valid):
                row['最小'] = round(float(valid.min()), 4)
                row['最大'] = round(float(valid.max()), 4)
                row['均值'] = round(float(valid.mean()), 4)
        else:
            mode = series.mode(dropna=True)
            if len(mode):
                row['最常见取值'] = str(mode.iloc[0])
        rows.append(row)

    table = pd.DataFrame(rows)
    numeric_cols = int(table.loc[table['类型'] == '数值', '列名'].count())
    text_cols = int(len(table) - numeric_cols)
    missing = int(df.isna().sum().sum())
    metrics = {
        'n_rows': int(len(df)),
        'n_cols': int(df.shape[1]),
        'n_numeric': numeric_cols,
        'n_text': text_cols,
        'n_missing': missing,
    }
    return result(
        data=table,
        metrics=metrics,
        state={'profile_table': table},
        message=(f'共 {len(df)} 行 × {df.shape[1]} 列：数值列 {numeric_cols} 个、文本列 {text_cols} 个，'
                 f'缺失值 {missing} 处'),
    )