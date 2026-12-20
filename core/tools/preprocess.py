"""预处理工具：缺失值填充、标准化、归一化、类别编码、训练测试划分与主成分降维。"""
from __future__ import annotations

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from ..tool_registry import Param, ToolSpec, result, tool
from .common import feature_columns, numeric_columns


@tool(ToolSpec(
    'T01', '缺失值填充', 'preprocess', '按列填充缺失值，支持均值、中位数、众数与常数',
    params=[
        Param('method', 'choice', 'mean', '填充方式', ['mean', 'median', 'mode', 'constant']),
        Param('constant_value', 'float', 0.0, '固定填充值，仅在填充方式选「固定常数」时生效'),
        Param('columns', 'columns', None, '参与填充的列，留空表示存在缺失的全部列', kind='any'),
    ],
    outputs=['data'], task_types=['classification', 'clustering', 'regression'], priority='P0'))
def fill_missing(ctx: dict, method: str = 'mean', constant_value: float = 0.0,
                 columns: list | None = None) -> dict:
    """T01 缺失值填充：按列用均值、中位数、众数或常数补空值，文本列自动用众数。"""
    df = ctx['data'].copy()
    cols = columns or [c for c in df.columns if df[c].isna().any()]
    if not cols:
        return result(data=df, metrics={'filled': 0}, message='没有需要填充的缺失值')
    filled = 0
    for col in cols:
        if col not in df.columns:
            raise KeyError(col)
        missing = int(df[col].isna().sum())
        if missing == 0:
            continue
        if method == 'constant':
            value = constant_value
        elif not pd.api.types.is_numeric_dtype(df[col]):
            value = df[col].mode(dropna=True).iloc[0]
        elif method == 'mean':
            value = df[col].mean()
        elif method == 'median':
            value = df[col].median()
        else:
            value = df[col].mode(dropna=True).iloc[0]
        df[col] = df[col].fillna(value)
        filled += missing
    return result(data=df, metrics={'filled': filled, 'columns': len(cols)},
                  message=f'共填充 {filled} 个缺失值，涉及 {len(cols)} 列')


@tool(ToolSpec(
    'T02', '标准化', 'preprocess', '按列做零均值单位方差变换，适用于距离类与核方法',
    params=[Param('columns', 'columns', None, '参与标准化的列，留空表示全部数值特征')],
    outputs=['data'], task_types=['classification', 'clustering', 'regression'], priority='P0'))
def standardize(ctx: dict, columns: list | None = None) -> dict:
    """T02 标准化：按列做零均值、单位方差变换；已划分数据时只用训练集拟合参数。"""
    df = ctx['data'].copy()
    target = ctx.get('target')
    cols = columns or numeric_columns(df, [target] if target else None)
    if not cols:
        raise ValueError('没有可用于标准化的数值列')
    scaler = StandardScaler()
    # 已经划分训练集/测试集时，标准化参数只能在训练集上算，再分别转换两边。
    # 用全量数据算均值方差会把测试集的信息带进训练过程（数据泄漏），指标会虚高。
    train, test = ctx.get('train'), ctx.get('test')
    if train is not None and test is not None:
        cols = [c for c in cols if c in train.columns and c in test.columns]
        if not cols:
            raise ValueError('没有可同时用于训练集与测试集的数值列')
        train, test = train.copy(), test.copy()
        scaler.fit(train[cols])
        train[cols] = scaler.transform(train[cols])
        test[cols] = scaler.transform(test[cols])
        df[cols] = scaler.transform(df[cols])
        return result(data=df,
                      metrics={'n_features': len(cols), 'scaler_fit_on': '仅训练集'},
                      state={'train': train, 'test': test},
                      message=f'已用训练集拟合标准化参数并分别转换：训练集 {len(train)} 条、测试集 {len(test)} 条（未使用测试集统计量）')
    scaled = scaler.fit_transform(df[cols])
    for index, col in enumerate(cols):
        df[col] = scaled[:, index]
    return result(data=df, metrics={'n_features': len(cols)},
                  message=f'已标准化 {len(cols)} 个特征列')


@tool(ToolSpec(
    'T03', '归一化', 'preprocess', '按列缩放到指定区间，默认 0 至 1',
    params=[
        Param('low', 'float', 0.0, '区间下界'),
        Param('high', 'float', 1.0, '区间上界'),
        Param('columns', 'columns', None, '参与归一化的列，留空表示全部数值特征'),
    ],
    outputs=['data'], task_types=['classification', 'clustering', 'regression'], priority='P0'))
def normalize(ctx: dict, low: float = 0.0, high: float = 1.0, columns: list | None = None) -> dict:
    """T03 归一化：把数值列线性缩放到 [low, high]，默认 [0, 1]。"""
    if low >= high:
        raise ValueError('归一化区间下界必须小于上界')
    df = ctx['data'].copy()
    target = ctx.get('target')
    cols = columns or numeric_columns(df, [target] if target else None)
    scaler = MinMaxScaler(feature_range=(low, high))
    train, test = ctx.get('train'), ctx.get('test')
    if train is not None and test is not None:
        # 与标准化同理：缩放范围只能用训练集计算，测试集和全量数据都按这个范围转换
        cols = [c for c in cols if c in train.columns and c in test.columns]
        if not cols:
            raise ValueError('没有可同时用于训练集与测试集的数值列')
        train, test = train.copy(), test.copy()
        scaler.fit(train[cols])
        train[cols] = scaler.transform(train[cols])
        test[cols] = scaler.transform(test[cols])
        df[cols] = scaler.transform(df[cols])
        return result(data=df,
                      metrics={'n_features': len(cols), 'scaler_fit_on': '仅训练集'},
                      state={'train': train, 'test': test},
                      message=f'已用训练集拟合归一化参数并分别转换：训练集 {len(train)} 条、测试集 {len(test)} 条（未使用测试集统计量）')
    scaled = scaler.fit_transform(df[cols])
    for index, col in enumerate(cols):
        df[col] = scaled[:, index]
    return result(data=df, metrics={'n_features': len(cols)},
                  message=f'已把 {len(cols)} 个特征归一化到 [{low}, {high}]')


@tool(ToolSpec(
    'T04', '类别编码', 'preprocess', '把文本类别列转换为数值，支持标签编码与独热编码',
    params=[
        Param('method', 'choice', 'label', '编码方式', ['label', 'onehot']),
        Param('columns', 'columns', None, '参与编码的列，留空表示全部文本列（不含目标列）', kind='text'),
    ],
    outputs=['data'], task_types=['classification', 'clustering', 'regression'], priority='P0'))
def encode_categorical(ctx: dict, method: str = 'label', columns: list | None = None) -> dict:
    """T04 类别编码：文本列转成编号（标签编码）或拆成 0/1 列（独热编码）。"""
    df = ctx['data'].copy()
    target = ctx.get('target')
    cols = [c for c in df.columns if c != target and not pd.api.types.is_numeric_dtype(df[c])
            ] if columns is None else list(columns)
    # 目标列永远不参与编码：独热编码会把它拆成「目标列_类别」两列、原列名消失，
    # 后面的建模与交叉验证就再也读不到目标列。参数写错时在这里兜住，不靠调用方自觉。
    dropped = [c for c in cols if c == target]
    if dropped:
        cols = [c for c in cols if c != target]
    cols = [c for c in cols if c in df.columns]
    auto_used = False
    if not cols:
        # 参数里只写了目标列（或写的列都不存在）：不报错，退回自动识别文本列，
        # 否则下一步建模会直接卡在「特征列含非数值字段」
        auto = [c for c in df.columns if c != target
                and not pd.api.types.is_numeric_dtype(df[c])]
        if auto:
            cols = auto
            auto_used = True
        else:
            note = f'（已跳过目标列「{target}」，它不能参与编码）' if dropped else ''
            return result(data=df, metrics={'encoded': 0},
                          message='没有需要编码的文本列' + note)
    if method == 'label':
        mapping = {}
        for col in cols:
            encoder = LabelEncoder()
            df[col] = encoder.fit_transform(df[col].astype(str))
            mapping[col] = {str(k): int(v) for k, v in zip(encoder.classes_, range(len(encoder.classes_)))}
        state = {'label_map': mapping}
        message = f'已对 {len(cols)} 列做标签编码'
    else:
        before = df.shape[1]
        df = pd.get_dummies(df, columns=cols, drop_first=False)
        bool_cols = [c for c in df.columns if df[c].dtype == bool]
        df[bool_cols] = df[bool_cols].astype(int)
        state = {'onehot_columns': list(cols), 'expanded': df.shape[1] - before}
        message = f'已对 {len(cols)} 列做独热编码，列数由 {before} 增加到 {df.shape[1]}'
    if dropped:
        message += f'（已跳过目标列「{target}」，它不能参与编码）'
    if auto_used:
        message += '（指定的列不可用，已自动识别文本列）'
    return result(data=df, metrics={'encoded': len(cols)}, state=state, message=message)


@tool(ToolSpec(
    'T05', '训练测试划分', 'preprocess', '按比例划分训练集与测试集，分类任务可分层抽样',
    params=[
        Param('test_size', 'float', 0.3, '测试集比例', min=0.05, max=0.9),
        Param('random_state', 'int', 42, '随机种子'),
        Param('stratify', 'bool', True, '分类任务是否按类别分层'),
    ],
    outputs=['train', 'test'], task_types=['classification', 'regression'], priority='P0'))
def split_dataset(ctx: dict, test_size: float = 0.3, random_state: int = 42,
                  stratify: bool = True) -> dict:
    """T05 训练测试划分：按比例切分数据，分类任务默认按类别分层抽样。"""
    df = ctx['data']
    target = ctx.get('target')
    if not target or target not in df.columns:
        raise ValueError('划分训练测试集需要目标列，当前数据未指定目标列')
    strat = None
    note = ''
    if stratify:
        missing = int(df[target].isna().sum())
        if missing:
            # 分层抽样要求标签完整；带空值时 sklearn 会直接抛 Input y contains NaN
            note = f'；目标列有 {missing} 条空值，已取消分层抽样，建议先做「缺失值填充 T01」'
        else:
            counts = df[target].value_counts()
            strat = df[target] if len(counts) > 1 and counts.min() >= 2 else None
    train, test = train_test_split(df, test_size=test_size, random_state=random_state, stratify=strat)
    return result(
        data=None,
        metrics={'train_rows': len(train), 'test_rows': len(test), 'stratified': strat is not None},
        state={'train': train, 'test': test},
        message=f'训练集 {len(train)} 条，测试集 {len(test)} 条{note}')


@tool(ToolSpec(
    'T06', '主成分降维', 'preprocess', '标准化后用主成分分析降到指定维数，便于聚类与可视化',
    params=[
        Param('n_components', 'int', 2, '保留的主成分个数', min=1, max=20),
        Param('columns', 'columns', None, '参与降维的列，留空表示全部数值特征'),
    ],
    outputs=['data'], task_types=['clustering', 'classification'], priority='P1'))
def pca_reduce(ctx: dict, n_components: int = 2, columns: list | None = None) -> dict:
    """T06 主成分降维：先标准化再做 PCA，保留前 n_components 个主成分。"""
    df = ctx['data']
    target = ctx.get('target')
    cols = columns or feature_columns(df, target)
    if n_components > len(cols):
        raise ValueError(f'主成分个数不得超过特征数 {len(cols)}')
    # PCA 对量纲敏感：先标准化，避免数值大的列主导主成分
    scaled = StandardScaler().fit_transform(df[cols])
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(scaled)
    out = pd.DataFrame(reduced, columns=[f'PC{i + 1}' for i in range(n_components)], index=df.index)
    if target and target in df.columns:
        out[target] = df[target].values
    ratio = float(pca.explained_variance_ratio_.sum())
    return result(data=out,
                  metrics={'explained_variance': round(ratio, 4), 'components': n_components},
                  state={'pca_columns': list(out.columns[:n_components])},
                  message=f'降维到 {n_components} 维，累计方差贡献率 {ratio:.2%}')
