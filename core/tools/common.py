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
    """返回数值型列名，可排除指定列（如目标列）。"""
    exclude = exclude or []
    cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return cols


CONTINUOUS_UNIQUE_THRESHOLD = 20


def is_continuous_target(series: pd.Series) -> bool:
    """数值且不同取值超过阈值即视为连续目标（回归），否则按离散类别处理。"""
    if not pd.api.types.is_numeric_dtype(series):
        return False
    return int(series.nunique(dropna=True)) > CONTINUOUS_UNIQUE_THRESHOLD


def ensure_discrete_target(series: pd.Series, target_name: str, tool_label: str) -> None:
    """分类类工具的前置校验：连续目标列直接报可读错误，绝不静默算出无意义指标。"""
    if is_continuous_target(series):
        unique = int(series.nunique(dropna=True))
        raise ValueError(
            f'目标列「{target_name}」是连续数值（{unique} 个不同取值），{tool_label}处理不了连续目标；'
            '回归任务请改用「回归指标 T28」（MAE、RMSE、R²），或把目标列分成几档后再做分类'
        )


def ensure_numeric_target(series: pd.Series, target_name: str, tool_label: str,
                          task_type: str | None = None) -> None:
    """回归类工具的前置校验：文字目标或系统判定的分类目标改去分类，绝不静默算回归指标。"""
    if not pd.api.types.is_numeric_dtype(series):
        raise ValueError(
            f'目标列「{target_name}」是文字类别，{tool_label}只能预测连续数值；'
            '要预测类别请改用「分类」模型（T07~T12）'
        )
    # 数据集本身被识别为分类任务（离散数值标签，如 0/1/2 或 0.0/1.0）时，不允许套回归；
    # 用户上传时手动把任务类型覆盖为 regression 的则尊重其选择。
    if task_type == 'classification':
        unique = int(series.nunique(dropna=True))
        raise ValueError(
            f'目标列「{target_name}」是离散类别（{unique} 个取值），{tool_label}只能预测连续数值；'
            '这是分类任务，请改用分类模型（T07~T12）；如确实要做回归，请重新上传并把任务类型设为「回归」'
        )


def feature_columns(df: pd.DataFrame, target: str | None) -> list[str]:
    """返回特征列名，遇到非数值列直接报错并提示先做类别编码。"""
    cols = [c for c in df.columns if c != target]
    non_numeric = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f'特征列含非数值字段 {non_numeric}，请先执行类别编码')
    if not cols:
        raise ValueError('没有可用特征列')
    return cols


def save_figure(fig, tag: str) -> str:
    """把图表保存到 outputs/figs 并返回绝对路径，文件名带毫秒时间戳避免覆盖。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
    path = FIG_DIR / f'{tag}_{stamp}.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return str(path)


def figure_axes(figsize: tuple[float, float] = (6.4, 4.2)):
    """创建固定尺寸的画布与坐标轴，供各可视化工具复用。"""
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax
