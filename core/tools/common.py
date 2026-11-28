"""工具层公共能力：数值列筛选、特征矩阵构造与图表落盘。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
FIG_DIR = ROOT / 'outputs' / 'figs'

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def numeric_columns(df: pd.DataFrame, exclude: list[str] | None = None) -> list[str]:
    exclude = exclude or []
    cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return cols


def feature_columns(df: pd.DataFrame, target: str | None) -> list[str]:
    cols = [c for c in df.columns if c != target]
    non_numeric = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f'特征列含非数值字段 {non_numeric}，请先执行类别编码')
    if not cols:
        raise ValueError('没有可用特征列')
    return cols


def save_figure(fig, tag: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
    path = FIG_DIR / f'{tag}_{stamp}.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return str(path)


def figure_axes(figsize: tuple[float, float] = (6.4, 4.2)):
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax
