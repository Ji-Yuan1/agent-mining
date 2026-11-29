"""数据集顾问：按数据实况给出「这份数据能做什么」的中文建议。

纯本地规则，不调用任何在线接口，断网可用；输出只用于界面展示与示例句，
不影响任何工具取值。判定依据全部来自真实读到的 DataFrame，不做猜测。
"""
from __future__ import annotations

import pandas as pd

from . import dataset_manager
from .tool_registry import get_spec, list_tools


def _count_tools(category: str) -> int:
    """按工具注册表的真实条目计数，能力清单里的数字随之变化，不会写死。"""
    return sum(1 for spec in list_tools() if spec.category == category)


def _short_name(meta: dict) -> str:
    """句子里的数据集名：去掉英文别名后缀（「鸢尾花 iris」→「鸢尾花」），
    名称若是数据标识则改用「这份」，避免出现「用 u_ab0ab4818b 数据」。"""
    name = dataset_manager.display_name(meta, fallback='')
    parts = name.split()
    return parts[0] if parts else '这份'


def _names(tool_ids: list[str]) -> str:
    labels = []
    for tool_id in tool_ids:
        try:
            labels.append(get_spec(tool_id).name)
        except KeyError:
            labels.append(tool_id)
    return ' → '.join(labels)


def _scale_needed(df: pd.DataFrame, cols: list[str]) -> tuple[bool, float]:
    """列与列取值范围相差 50 倍以上时，判定需要标准化（否则大数值列会主导距离）。"""
    spans = []
    for col in cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            span = df[col].max() - df[col].min()
            if pd.notna(span) and span > 0:
                spans.append(float(span))
    if len(spans) < 2:
        return False, 1.0
    return max(spans) / min(spans) >= 50, max(spans) / min(spans)


def advise(meta: dict) -> dict:
    """生成建议：结论、可做/不可做、推荐流程、示例句与注意事项。"""
    df, _ = dataset_manager.get_dataset(meta['dataset_id'])
    target = meta.get('target_col')
    task = meta.get('task_type')
    short = _short_name(meta)
    rows, cols = df.shape

    feature_cols = [c for c in df.columns if c != target]
    text_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    missing = int(df.isna().sum().sum())
    missing_cols = [c for c in df.columns if df[c].isna().any()]
    need_scale, span_ratio = _scale_needed(df, feature_cols)

    tips: list[str] = []
    can_do: list[str] = []
    cant_do: list[str] = []
    flow: list[str] = []
    sentences: list[str] = []

    # 预处理顺序与工具链一致：填充 → 编码 → 标准化 → 划分 → 模型 → 评估 → 画图
    if missing:
        flow.append('T01')
        shown_cols = '、'.join(missing_cols[:3])
        tips.append(f'有 {missing} 处缺失值（{shown_cols}），第一步先「缺失值填充」，否则部分模型直接报错。')
    if text_cols:
        flow.append('T04')
        shown_cols = '、'.join(text_cols[:3])
        tips.append(f'{len(text_cols)} 个文本列（{shown_cols}），必须先「类别编码」把文字变成数字，否则模型读不懂。')
    if need_scale:
        flow.append('T02')
        tips.append(f'各列数值范围相差约 {span_ratio:.0f} 倍，先「标准化」，否则数值大的列会主导距离与聚类结果。')

    if task == 'classification' and target in df.columns:
        series = df[target]
        counts = series.value_counts(dropna=True)
        n_class = int(counts.size)
        share = float(counts.iloc[0] / counts.sum()) if counts.sum() else 0
        detail = '、'.join(f'{k} {int(v)} 条' for k, v in counts.items())
        summary = (f'这是一份分类数据：{rows} 行 × {cols} 列，目标列「{target}」有 {n_class} 个类别'
                   f'（{detail}）。适合训练分类模型、看指标与画图。')
        can_do = [f'分类建模（朴素贝叶斯、决策树、随机森林等 {_count_tools("classify")} 种）',
                  f'评估指标与混淆矩阵（{_count_tools("evaluate")} 个评估工具）',
                  f'聚类分组（K 均值 / 密度 / 层次，共 {_count_tools("cluster")} 种）',
                  '画直方图 / 箱线图 / 散点图 / 热力图']
        cant_do = ['回归建模：目标列是类别，不是连续数值']

        flow += ['T05', 'T10', 'T13', 'T14']
        if share >= 0.75:
            tips.append(f'类别不平衡：{counts.index[0]} 占 {share:.0%}，只看准确率会被多数类带偏，'
                        '重点看精确率、召回率与 F1。')
        if rows < 200:
            tips.append(f'只有 {rows} 条样本，测试集很少，指标波动大，结论用于验证流程而非业务决策。')
        if n_class > 2:
            tips.append(f'目标列是 {n_class} 类多分类，混淆矩阵会变成 {n_class}×{n_class}，看图时注意对角线。')
        if len(feature_cols) >= 30:
            tips.append(f'特征有 {len(feature_cols)} 列，画图或聚类前可先做主成分降维（T06）。')

        sentences = [
            f'用{short}数据跑随机森林，看看准确率怎么样',
            f'对{short}数据集，用朴素贝叶斯分类，给出精确率和召回率',
            f'{short}数据用决策树分类，画出混淆矩阵',
            f'把{short}数据分成 3 类，和分类结果对照着看',
        ]

    elif task == 'clustering' or not target:
        summary = (f'这是一份没有答案列的数据：{rows} 行 × {cols} 列，共 {len(feature_cols)} 个特征。'
                   '没有“标准答案”，做不了分类，但可以聚类分组、降维和画图。')
        can_do = [f'聚类分组（K 均值 / 密度聚类 / 层次聚类，共 {_count_tools("cluster")} 种）',
                  '轮廓系数评估分组质量',
                  '主成分降维后画图', '画直方图 / 箱线图 / 散点图 / 热力图']
        cant_do = ['分类建模：没有目标列，不知道要预测什么',
                   '准确率 / 混淆矩阵：同上，没有答案可比']
        flow += ['T02', 'T15', 'T18', 'T23']
        tips.append('聚类前务必「标准化」：否则数值大的列会主导距离，分组结果会失真。')
        if rows < 100:
            tips.append(f'只有 {rows} 条样本，簇数不宜超过 3，否则每簇样本太少。')
        sentences = [
            f'{short}数据标准化后分成 3 类，看轮廓系数',
            f'把{short}数据分成 4 类，画出聚类结果图',
            f'{short}数据画个散点图，看看分布',
            f'{short}数据画个热力图，看看各特征之间的关系',
        ]

    else:  # regression：连续目标
        col = df[target] if target in df.columns else None
        rng = ''
        if col is not None and pd.api.types.is_numeric_dtype(col):
            rng = f'（约 {col.min():.4g} ~ {col.max():.4g}，均值 {col.mean():.4g}）'
        summary = (f'这是一份回归型数据：{rows} 行 × {cols} 列，目标列「{target}」是连续数值{rng}。'
                   '系统目前只做分类、聚类与可视化，不能训练回归模型。')
        can_do = [f'聚类分组（把样本按特征分成若干群，共 {_count_tools("cluster")} 种）', '画图看分布与相关性',
                  '标准化 / 归一化 / 降维等预处理']
        cant_do = ['分类建模：连续数值没有类别标签，会被系统拦下并给替代建议',
                   f'回归建模：注册表里 {len(list_tools())} 个工具没有回归类，做不了']
        flow += ['T02', 'T15', 'T18', 'T23']
        tips.append('想拿它练分类，需要另找一份带类别标签的数据；这份适合练聚类与画图。')
        sentences = [
            f'把{short}数据分成 3 类，看看每一类有什么特点',
            f'{short}数据画个散点图',
            f'{short}数据画个热力图，看看各特征之间的关系',
            f'{short}数据画个箱线图，看看有没有异常值',
        ]

    flow = [tool_id for index, tool_id in enumerate(flow) if tool_id not in flow[:index]]

    return {
        'summary': summary,
        'can_do': can_do,
        'cant_do': cant_do,
        'flow': _names(flow),
        'sentences': sentences,
        'tips': tips,
        'task': task,
    }
