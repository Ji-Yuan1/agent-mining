"""数据集顾问：按数据实况给出「这份数据能做什么」的中文建议。

纯本地规则，不调用任何在线接口，断网可用；输出只用于界面展示与示例句，
不影响任何工具取值。判定依据全部来自真实读到的 DataFrame，不做猜测。

advise() 支持传入当前步骤链（steps），从而：
- 把已加入的步骤在推荐流程里标成"已完成"，不再重复建议；
- 给出"下一步该做哪一步"，解决新手在手动模式里"打开 30 个工具不知道选哪个"的问题。
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import dataset_manager
from .tool_registry import get_spec, list_tools

# 每一步"为什么要现在做"，用于手动流程里的下一步提示
NEXT_WHY = {
    'T01': '数据里有空白格子，多数模型遇到会直接报错，先补上',
    'T02': '各列数值范围差得太多，不拉齐量纲，数值大的列会左右结果',
    'T03': '把数值压到 0~1，方便比较不同列的变化幅度',
    'T04': '模型只认数字，文字列必须先变成编号',
    'T05': '分成训练集和测试集，才能检验模型在"没见过的数据"上的表现',
    'T06': '特征太多时先合并成少数几列，画图和聚类都更清楚',
    'T10': '先用随机森林跑一个稳定的基线，看看准确率大概什么水平',
    'T13': '算出准确率、精确率、召回率与 F1，判断模型好不好',
    'T14': '看具体哪些类别被分错了、错成了什么',
    'T15': '把样本分成若干组，组内相似、组间不同',
    'T18': '给分组结果打分，判断这次聚得好不好',
    'T23': '把分组结果画出来，肉眼确认每一组是否真的分开了',
    'T19': '看数值列的分布形态，先了解数据长什么样',
    'T20': '看离散程度与异常值，确认有没有离谱的数据',
    'T21': '看两个数值列之间有没有关系',
    'T22': '一张图看所有数值列两两之间的相关程度',
}


def _short_name(meta: dict) -> str:
    """句子里的数据集名：去掉英文别名后缀（「鸢尾花 iris」→「鸢尾花」），
    名称若是数据标识则改用「这份」，避免出现「用 u_ab0ab4818b 数据」。"""
    name = dataset_manager.display_name(meta, fallback='')
    parts = name.split()
    return parts[0] if parts else '这份'


def _names(tool_ids: list[str]) -> str:
    """把工具编号列表拼成「名称 → 名称」的流程字符串。"""
    labels = []
    for tool_id in tool_ids:
        try:
            labels.append(get_spec(tool_id).name)
        except KeyError:
            labels.append(tool_id)
    return ' → '.join(labels)


def _count_tools(category: str) -> int:
    """按工具注册表的真实条目计数，能力清单里的数字随之变化，不会写死。"""
    return sum(1 for spec in list_tools() if spec.category == category)


# 推荐流程里的"槽位"与可替代工具：任一个加入步骤链，就认为该步已完成
FLOW_EQUIV = {
    'T10': {'T07', 'T08', 'T09', 'T10', 'T11', 'T12'},   # 训练一个分类模型
    'T15': {'T15', 'T16', 'T17'},                          # 聚类分组
}


def _exists(tool_id: str) -> bool:
    """工具编号是否在注册表里，用于避免取名字时抛异常。"""
    return any(spec.tool_id == tool_id for spec in list_tools())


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


def _analyze_raw(dataset_id: str, task: str | None, target: str | None) -> dict:
    """读取并统计与步骤链无关的数据事实（缺失、文本列、量纲、类别分布等）。"""
    df, _ = dataset_manager.get_dataset(dataset_id)
    rows, cols = df.shape
    feature_cols = [c for c in df.columns if c != target]
    facts = {
        'rows': rows,
        'cols': cols,
        'n_features': len(feature_cols),
        'missing': int(df.isna().sum().sum()),
        'missing_cols': tuple(c for c in df.columns if df[c].isna().any()),
        'text_cols': tuple(c for c in feature_cols
                           if not pd.api.types.is_numeric_dtype(df[c])),
        'has_target': bool(target and target in df.columns),
    }
    facts['need_scale'], facts['span_ratio'] = _scale_needed(df, feature_cols)
    if task == 'classification' and facts['has_target']:
        counts = df[target].value_counts(dropna=True)
        facts['class_counts'] = tuple((k, int(v)) for k, v in counts.items())
    elif task == 'regression' and facts['has_target']:
        col = df[target]
        if pd.api.types.is_numeric_dtype(col):
            facts['target_range'] = (float(col.min()), float(col.max()), float(col.mean()))
    return facts


@lru_cache(maxsize=16)
def _analyze_cached(dataset_id: str, checksum: str, task: str | None,
                    target: str | None) -> dict:
    """按数据集指纹缓存统计结果，加删步骤时不再重读 CSV、重扫整张宽表。"""
    return _analyze_raw(dataset_id, task, target)


def _analyze(meta: dict) -> dict:
    """取数据事实：真实数据集带校验和走缓存；无校验和的临时元信息直接现算，避免串数据。"""
    checksum = meta.get('checksum') or ''
    if checksum:
        return _analyze_cached(meta['dataset_id'], checksum,
                               meta.get('task_type'), meta.get('target_col'))
    return _analyze_raw(meta['dataset_id'], meta.get('task_type'), meta.get('target_col'))


def advise(meta: dict, steps: list[str] | None = None) -> dict:
    """生成建议：结论、可做/不可做、推荐流程、示例句与注意事项。

    steps 为当前步骤链里已加入的工具编号（可含重复、可为空），用于标记已完成步骤。
    """
    target = meta.get('target_col')
    task = meta.get('task_type')
    short = _short_name(meta)
    facts = _analyze(meta)
    rows, cols = facts['rows'], facts['cols']
    n_features = facts['n_features']
    done = set(steps or [])

    text_cols = facts['text_cols']
    missing = facts['missing']
    missing_cols = facts['missing_cols']
    need_scale, span_ratio = facts['need_scale'], facts['span_ratio']

    tips: list[str] = []
    can_do: list[str] = []
    cant_do: list[str] = []
    flow: list[str] = []
    sentences: list[str] = []

    # 预处理顺序与工具链一致：填充 → 编码 → 标准化 → 划分 → 模型 → 评估 → 画图
    if missing:
        flow.append('T01')
        shown_cols = '、'.join(missing_cols[:3])
        if 'T01' in done:
            tips.append(f'有 {missing} 处缺失值（{shown_cols}），步骤链里已加入「缺失值填充」，'
                        '执行时确认它排在最前面即可。')
        else:
            tips.append(f'有 {missing} 处缺失值（{shown_cols}），第一步先「缺失值填充」，否则部分模型直接报错。')
    if text_cols:
        flow.append('T04')
        shown_cols = '、'.join(text_cols[:3])
        if 'T04' in done:
            tips.append(f'{len(text_cols)} 个文本列（{shown_cols}），步骤链里已加入「类别编码」，'
                        '排在训练模型之前即可。')
        else:
            tips.append(f'{len(text_cols)} 个文本列（{shown_cols}），必须先「类别编码」把文字变成数字，否则模型读不懂。')

    if task == 'classification' and facts['has_target']:
        class_counts = facts.get('class_counts', ())
        n_class = len(class_counts)
        total = sum(v for _, v in class_counts)
        share = float(class_counts[0][1] / total) if total else 0
        detail = '、'.join(f'{k} {int(v)} 条' for k, v in class_counts)
        summary = (f'这是一份分类数据：{rows} 行 × {cols} 列'
                   f'（{n_features} 个特征 + 目标列），目标列「{target}」有 {n_class} 个类别'
                   f'（{detail}）。适合训练分类模型、看指标与画图。')
        can_do = [f'分类建模（朴素贝叶斯、决策树、随机森林等 {_count_tools("classify")} 种）',
                  f'评估指标、混淆矩阵与交叉验证（共 {_count_tools("evaluate")} 个）',
                  f'聚类分组（K 均值 / 密度 / 层次，共 {_count_tools("cluster")} 种）',
                  '画直方图 / 箱线图 / 散点图 / 热力图']
        cant_do = ['回归建模：目标列是类别，不是连续数值']

        flow += ['T05', 'T10', 'T13', 'T14']
        if need_scale:
            # 树模型（推荐流程里的随机森林）对量纲不敏感，标准化只作可选提示，不塞进流程
            if 'T02' in done:
                tips.append(f'各列数值范围相差约 {span_ratio:.0f} 倍，步骤链里已有「标准化」；'
                            '对随机森林无影响，换 K 近邻 / SVM 时则是必需的。')
            else:
                tips.append(f'各列数值范围相差约 {span_ratio:.0f} 倍。推荐流程用随机森林，可以跳过标准化；'
                            '若换成 K 近邻 / SVM / 逻辑回归，前面必须先加一步「标准化」。')
        if share >= 0.75:
            tips.append(f'类别不平衡：{class_counts[0][0]} 占 {share:.0%}，只看准确率会被多数类带偏，'
                        '重点看精确率、召回率与 F1。')
        if rows < 200:
            tips.append(f'只有 {rows} 条样本，单次划分的测试集很少，指标波动大；'
                        '可用「交叉验证 T25」看均值与标准差，结论用于验证流程而非业务决策。')
        elif 'T25' not in done:
            tips.append('想确认准确率不是"运气好"，可在结果之外再加一步「交叉验证 T25」：'
                        '数据轮换切 5 折，每折当一次测试集，看均值与标准差。')
        if n_class > 2:
            tips.append(f'目标列是 {n_class} 类多分类，混淆矩阵会变成 {n_class}×{n_class}，看图时注意对角线。')
        if n_features >= 30:
            tips.append(f'特征有 {n_features} 列，画图或聚类前可先做主成分降维（T06）。')

        sentences = [
            f'用{short}数据跑随机森林，看看准确率怎么样',
            f'对{short}数据集，用朴素贝叶斯分类，给出精确率和召回率',
            f'{short}数据用决策树分类，画出混淆矩阵',
            f'把{short}数据分成 3 类，和分类结果对照着看',
        ]

    elif task == 'clustering' or not target:
        summary = (f'这是一份没有答案列的数据：{rows} 行 × {cols} 列，共 {n_features} 个特征（全部用于聚类或降维）。'
                   '没有“标准答案”，做不了分类，但可以聚类分组、降维和画图。')
        can_do = [f'聚类分组（K 均值 / 密度聚类 / 层次聚类，共 {_count_tools("cluster")} 种）',
                  '轮廓系数评估分组质量',
                  '主成分降维后画图', '画直方图 / 箱线图 / 散点图 / 热力图']
        cant_do = ['分类建模：没有目标列，不知道要预测什么',
                   '准确率 / 混淆矩阵：同上，没有答案可比']
        flow += ['T02', 'T15', 'T18', 'T23']
        if 'T02' in done:
            tips.append('步骤链里已加入「标准化」，聚类最依赖它，确认排在聚类之前。')
        else:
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
        rng = ''
        target_range = facts.get('target_range')
        if target_range is not None:
            lo, hi, mean = target_range
            rng = f'（约 {lo:.4g} ~ {hi:.4g}，均值 {mean:.4g}）'
        summary = (f'这是一份回归型数据：{rows} 行 × {cols} 列'
                   f'（{n_features} 个特征 + 目标列），目标列「{target}」是连续数值{rng}。'
                   '适合训练回归模型预测数值，也能画图看分布与相关性。')
        can_do = [f'回归建模（线性回归 / 随机森林回归，共 {_count_tools("regression")} 种）',
                  '回归指标（MAE、RMSE、R²）与预测真实对比图',
                  f'聚类分组（共 {_count_tools("cluster")} 种）', '画直方图 / 箱线图 / 散点图 / 热力图']
        cant_do = ['分类建模：目标列是连续数值，没有类别标签，会被系统拦下并给替代建议']
        flow += ['T05', 'T27', 'T28', 'T29']
        if need_scale:
            tips.append(f'各列数值范围相差约 {span_ratio:.0f} 倍。随机森林回归不受影响；'
                        '若换成线性回归，量纲差大会让系数难以比较，建议先「标准化」。')
        tips.append('回归不要看准确率：R² 越接近 1 越好，RMSE 与 MAE 越小越好，且与目标值同单位。')
        sentences = [
            f'用随机森林回归预测{short}数据的目标值，给出 RMSE 和 R²',
            f'对{short}数据做线性回归，看看预测效果',
            f'把{short}数据分成 3 类，看看每一类有什么特点',
            f'{short}数据画个热力图，看看各特征之间的关系',
        ]

    flow = [tool_id for index, tool_id in enumerate(flow) if tool_id not in flow[:index]]

    # 推荐流程逐项标注是否已加入，并给出下一步。
    # 模型与聚类这两步是"槽位"：用户加了朴素贝叶斯，就等于完成了"训练模型"这一步，
    # 不能因为推荐里写的是随机森林就继续让人再加一个模型。
    flow_items = []
    for tool_id in flow:
        candidates = FLOW_EQUIV.get(tool_id, {tool_id})
        used = next((tid for tid in candidates if tid in done), None)
        try:
            name = get_spec(used or tool_id).name
        except KeyError:
            name = used or tool_id
        flow_items.append({'tool_id': tool_id, 'name': name, 'done': used is not None})

    next_step = None
    for item in flow_items:
        if not item['done']:
            next_step = {'tool_id': item['tool_id'], 'name': get_spec(item['tool_id']).name
                         if _exists(item['tool_id']) else item['name'],
                         'why': NEXT_WHY.get(item['tool_id'], '按推荐流程加入这一步')}
            break

    return {
        'summary': summary,
        'can_do': can_do,
        'cant_do': cant_do,
        'flow': _names(flow),
        'flow_items': flow_items,
        'next_step': next_step,
        'sentences': sentences,
        'tips': tips,
        'task': task,
    }
