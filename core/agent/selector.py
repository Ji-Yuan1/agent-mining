"""数据集检索与工具选配：本地打分排序与能力矩阵，不依赖在线模型。"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import pandas as pd

from .. import dataset_manager
from ..tools.common import CONTINUOUS_UNIQUE_THRESHOLD, is_continuous_target

DISTANCE_TOOLS = {'T07', 'T11', 'T12'}

# 比对数据集名称时先抹掉的通用词：用户常说「用电商用户行为数据集」，
# 上传的文件却叫「电商用户行为宽表_3000x3000」，不归一化就永远对不上
_FILLER_WORDS = ('数据集', '数据表', '数据', '表格', '样本', 'csv')
_FORM_WORDS = ('宽表', '大表', '明细', '汇总')


def _norm(text: str) -> str:
    """归一化名称：去掉空白、标点与「数据集/数据」这类通用后缀。"""
    cleaned = re.sub(r'[\s_\-—·()（）\[\]【】,，。.、:：/\\|]+', '', str(text or '').lower())
    for word in _FILLER_WORDS:
        cleaned = cleaned.replace(word, '')
    return cleaned


def _core(name: str) -> str:
    """名称核心：再去掉尺寸后缀与「宽表」这类形态词，留下业务名。"""
    cleaned = _norm(name)
    cleaned = re.sub(r'\d+x\d+', '', cleaned)
    cleaned = re.sub(r'\d+', '', cleaned)
    for word in _FORM_WORDS:
        cleaned = cleaned.replace(word, '')
    return cleaned


def _name_match(term: str, item: dict) -> int:
    """名称匹配打分：核心名互相包含 +6，字符相似度高 +4，不匹配 0。"""
    term_norm = _norm(term)
    name_norm = _norm(item['name'])
    if not term_norm or not name_norm:
        return 0
    if term_norm in name_norm or name_norm in term_norm or term_norm in item['dataset_id']:
        return 6
    name_core = _core(item['name'])
    if len(name_core) >= 2 and (name_core in term_norm or term_norm in name_core):
        return 6
    if len(term_norm) >= 2 and SequenceMatcher(None, term_norm, name_norm).ratio() >= 0.6:
        return 4
    return 0


def probe(meta: dict) -> tuple[list[str], int]:
    """读取数据实况：返回（文本特征列，缺失值总数）。"""
    try:
        df, _ = dataset_manager.get_dataset(meta['dataset_id'])
    except Exception:
        return [], 0
    target = meta.get('target_col')
    text_cols = [c for c in df.columns
                 if c != target and not pd.api.types.is_numeric_dtype(df[c])]
    missing = int(df.isna().sum().sum())
    return text_cols, missing


def score_datasets(intent: dict) -> list[dict]:
    """按名称命中、任务类型匹配与来源偏好打分排序，返回候选及得分依据。"""
    items = dataset_manager.list_datasets()
    hints = intent.get('datasets', [])
    sentence = _norm(intent.get('text', ''))
    scored = []
    for item in items:
        # 打分规则：编号命中 +10、名称命中 +6、名称相近 +4、任务类型一致 +3、内置数据集 +0.5
        score = 0.0
        reasons = []
        matched = False
        for hint in hints:
            if hint['dataset_id'] == item['dataset_id']:
                score += 10
                reasons.append(f'数据集标识命中 {hint["dataset_id"]}')
                matched = True
                break
            for term in hint['terms']:
                points = _name_match(term, item)
                if points:
                    score += points
                    reasons.append(f'名称命中「{term}」' if points == 6 else f'名称相近「{term}」')
                    matched = True
                    break
            if matched:
                break
        if not matched:
            # 名称没命中时，再看句子里是否直接念出了数据集的核心名（如「用电商用户行为数据」）
            core = _core(item['name'])
            if len(core) >= 2 and core in sentence:
                score += 6
                reasons.append(f'语句里提到「{core}」')
        task_type = intent.get('task_type')
        if task_type and task_type != 'unknown' and item['task_type'] == task_type:
            score += 3
            reasons.append('任务类型一致')
        if item['source'] == 'builtin':
            score += 0.5
            reasons.append('内置数据集优先')
        scored.append({'dataset_id': item['dataset_id'], 'name': item['name'],
                       'task_type': item['task_type'], 'score': round(score, 1),
                       'reasons': reasons})
    scored.sort(key=lambda d: (-d['score'], d['dataset_id']))
    return scored


def _build_full_plan(intent: dict, meta: dict) -> dict:
    """宽泛请求（「能做的都做一遍」）的完整流程：概览 → 预处理 → 建模 → 指标 → 图表。

    用户没指定具体任务时，按数据集本身的任务类型走一条完整链路，
    比反问「你想做什么」更符合自动化工具的预期，也不引入随机选择。
    """
    task = meta.get('task_type') or 'classification'
    task_label = {'classification': '分类', 'clustering': '聚类', 'regression': '回归'}
    steps: list[dict] = [{'tool_id': 'T30', 'params': {}}]
    reasons: list[str] = [f'未指定具体任务，按数据集类型（{task_label.get(task, task)}）规划完整流程',
                          '先用数据概览看清每列类型、缺失与取值范围']

    text_cols, missing_total = probe(meta)
    if missing_total > 0:
        steps.append({'tool_id': 'T01', 'params': {'method': 'mean'}})
        reasons.append(f'数据实况检测到 {missing_total} 处缺失值，先填充再建模')
    if text_cols:
        steps.append({'tool_id': 'T04', 'params': {'method': 'label'}})
        reasons.append(f'含文本特征列（{"、".join(text_cols)}），先做标签编码')

    algo = intent.get('algorithm')
    if task == 'regression':
        chosen = algo if algo in {'T26', 'T27'} else 'T27'
        steps += [{'tool_id': 'T05', 'params': {'test_size': 0.3, 'random_state': 42, 'stratify': False}},
                  {'tool_id': chosen, 'params': {}},
                  {'tool_id': 'T28', 'params': {}},
                  {'tool_id': 'T29', 'params': {}}]
        reasons += ['回归任务划分训练集与测试集（连续目标不分层）',
                    f'按算法线索选配回归模型 {chosen}',
                    '计算 MAE、RMSE 与 R²',
                    '画预测值与真实值对比图']
    elif task == 'clustering':
        chosen = algo if algo in {'T15', 'T16', 'T17'} else 'T15'
        if chosen == 'T15':
            params = {'n_clusters': intent.get('n_clusters') or 3, 'random_state': 42}
        elif chosen == 'T17':
            params = {'n_clusters': intent.get('n_clusters') or 3}
        else:
            params = {}
        steps += [{'tool_id': 'T02', 'params': {}},
                  {'tool_id': chosen, 'params': params},
                  {'tool_id': 'T18', 'params': {}},
                  {'tool_id': 'T23', 'params': {'label_col': 'cluster'}}]
        reasons += ['聚类对特征尺度敏感，先做标准化',
                    f'按算法线索选配聚类工具 {chosen}',
                    '用轮廓系数衡量簇结构',
                    '输出聚类结果图']
    else:
        chosen = algo if algo in {'T07', 'T08', 'T09', 'T10', 'T11', 'T12'} else 'T10'
        steps += [{'tool_id': 'T05', 'params': {'test_size': 0.3, 'random_state': 42, 'stratify': True}},
                  {'tool_id': 'T02', 'params': {}},
                  {'tool_id': chosen, 'params': {}},
                  {'tool_id': 'T13', 'params': {'average': 'macro'}},
                  {'tool_id': 'T14', 'params': {'normalize': False}},
                  {'tool_id': 'T22', 'params': {'method': 'pearson'}}]
        reasons += ['划分训练集与测试集，固定随机种子保证可复现',
                    '先划分再标准化：参数只在训练集上拟合，避免测试集信息泄漏',
                    f'按算法线索选配分类器 {chosen}（未指定时用随机森林作基线）',
                    '输出准确率、精确率、召回率与 F1',
                    '输出混淆矩阵，查看各类别误判',
                    '输出特征相关性热力图，辅助判断特征之间的关系']
    return {'steps': steps, 'reasons': reasons, 'supported': True}


def build_plan(intent: dict, meta: dict) -> dict:
    """按任务类型与线索生成步骤链，返回步骤、理由与是否受支持。

    所有建模任务（分类/回归/聚类）共用同一套数据实况预处理：检测到缺失值就补 T01、
    存在文本特征列就补 T04；随后再按任务类型排划分、缩放、模型与评估步骤。
    这样带文本列与缺失值的回归数据集也不会在模型步骤才报「特征列含非数值字段」。
    """
    task = intent['task_type']
    algo = intent['algorithm']
    steps: list[dict] = []
    reasons: list[str] = []

    if task == 'full':
        return _build_full_plan(intent, meta)

    if task == 'profile':
        steps.append({'tool_id': 'T30', 'params': {}})
        reasons.append('先逐列看类型、缺失与取值范围，确认这份数据长什么样，再决定用哪种方法')
        return {'steps': steps, 'reasons': reasons, 'supported': True}

    if task == 'visualize':
        chart = intent.get('chart') or 'hist'
        mapping = {
            'scatter': ('T21', {}, '散点图：观察两个数值列之间的关系'),
            'hist': ('T19', {'bins': 20}, '直方图：查看数值列的分布形态'),
            'box': ('T20', {}, '箱线图：查看离散程度与异常值'),
            'heatmap': ('T22', {'method': 'pearson'}, '相关性热力图：查看数值特征之间的相关系数'),
        }
        tool_id, params, why = mapping[chart]
        steps.append({'tool_id': tool_id, 'params': params})
        reasons.append(why)
        if not intent.get('chart'):
            reasons.append('语句未指明图表类型，默认输出分布直方图')
        return {'steps': steps, 'reasons': reasons, 'supported': True}

    # 目标类型前置校验放在最前：任务与数据不匹配时直接给替代建议，不白排预处理步骤
    if task in ('classification', 'regression') and not meta.get('target_col'):
        action = '分类' if task == 'classification' else '回归'
        return {'steps': [], 'reasons': [
            f'数据集「{meta.get("name")}」没有设置目标列（按聚类数据管理），'
            f'不知道要预测什么，无法做{action}任务。可以改用「聚类分组」或「画图看数据」；'
            f'确实要做{action}，请在重新上传数据时指定目标列'],
            'supported': False}
    if task == 'regression' and meta.get('task_type') == 'classification':
        return {'steps': [], 'reasons': [
            f'数据集「{meta.get("name")}」的目标列「{meta.get("target_col")}」是离散类别，'
            '不适合预测连续数值。可以改用「分类」任务；确实要做回归，请换成目标列为连续数值的数据'],
            'supported': False}
    if task == 'classification':
        # 分类需要离散类别标签，目标列是连续数值（含整数型连续值，如 1000~1300 的房价）时
        # 直接说明并给替代建议，而不是让分类器在执行阶段抛底层异常
        target = meta.get('target_col')
        try:
            target_series = dataset_manager.get_dataset(meta['dataset_id'])[0][target]
            continuous = is_continuous_target(target_series)
        except Exception:
            continuous = False
        if continuous:
            unique = int(target_series.nunique(dropna=True))
            return {'steps': [], 'reasons': [
                f'数据集「{meta.get("name")}」的目标列「{target}」是连续数值'
                f'（{unique} 个不同取值，判定阈值 >{CONTINUOUS_UNIQUE_THRESHOLD}），'
                '没有类别标签，无法直接做分类任务。可以改用「聚类分组」让数据自动分组，'
                '或用「画图看数据」先分析分布；如果确实需要分类，请先把目标列分成几个档'
                '（如 低/中/高）或换成类别标签后再上传'],
                'supported': False}

    text_cols, missing_total = probe(meta)

    if intent.get('fill_missing') or missing_total > 0:
        steps.append({'tool_id': 'T01', 'params': {'method': 'mean'}})
        if intent.get('fill_missing'):
            reasons.append('语句提到缺失值，先执行缺失值填充')
        else:
            reasons.append(f'数据实况检测到 {missing_total} 处缺失值，先填充缺失值')

    if text_cols:
        steps.append({'tool_id': 'T04', 'params': {'method': 'label'}})
        reasons.append(f'数据含文本特征列（{"、".join(text_cols)}），先做标签编码')

    if intent.get('normalize'):
        steps.append({'tool_id': 'T03', 'params': {'low': 0.0, 'high': 1.0}})
        reasons.append('语句提到归一化')

    # 聚类与距离类模型默认标准化；但语句已要求归一化时不再追加标准化，
    # 否则归一化结果会被随后的标准化覆盖，白做一步。
    wants_default_scale = (task == 'clustering' or algo in DISTANCE_TOOLS) and not intent.get('normalize')
    if intent.get('standardize') or wants_default_scale:
        steps.append({'tool_id': 'T02', 'params': {}})
        why = '语句要求标准化' if intent.get('standardize') else '聚类与距离类模型对特征尺度敏感，默认标准化'
        reasons.append(why)

    if task == 'regression':
        chosen = algo if algo in {'T26', 'T27'} else 'T27'
        steps.append({'tool_id': 'T05',
                      'params': {'test_size': 0.3, 'random_state': 42, 'stratify': False}})
        reasons.append('回归任务先划分训练集与测试集；目标列是连续值，不做分层抽样')
        steps.append({'tool_id': chosen, 'params': {}})
        reasons.append(f'按算法线索选配回归模型 {chosen}；未指定时用随机森林回归作为基线')
        steps.append({'tool_id': 'T28', 'params': {}})
        reasons.append('计算 MAE、RMSE 与 R²，衡量预测值和真实值相差多少')
        steps.append({'tool_id': 'T29', 'params': {}})
        reasons.append('画预测值与真实值对比散点，点越贴近对角线说明预测越准')
        return {'steps': _scale_after_split(steps), 'reasons': reasons, 'supported': True}

    if task == 'classification':
        chosen = algo if algo in {'T07', 'T08', 'T09', 'T10', 'T11', 'T12'} else 'T08'
        if intent.get('cross_validate'):
            folds = intent.get('cv_folds') or 5
            # 交叉验证会自动切分数据，标准化必须在每一折内部做；把前面的
            # 标准化/归一化步骤并进 T25，否则参数会用上每一折的测试部分（泄漏）
            need_scale = (intent.get('standardize') or intent.get('normalize')
                          or algo in DISTANCE_TOOLS)
            steps = [s for s in steps if s['tool_id'] not in ('T02', 'T03')]
            steps.append({'tool_id': 'T25', 'params': {'algo': chosen, 'folds': folds,
                                                      'stratify': True, 'scale': need_scale,
                                                      'random_state': 42}})
            reasons.append(f'语句要求交叉验证：用 {chosen} 把数据轮流切成 {folds} 折、每折当一次测试集，'
                           '输出各折指标与均值±标准差；这一步自带建模，不需要再单独划分训练测试集'
                           + ('，标准化在每一折内部完成以免泄漏' if need_scale else ''))
            return {'steps': steps, 'reasons': reasons, 'supported': True}

        steps.append({'tool_id': 'T05', 'params': {'test_size': 0.3, 'random_state': 42, 'stratify': True}})
        reasons.append('分类任务先划分训练集与测试集，固定随机种子保证可复现')
        steps.append({'tool_id': chosen, 'params': {}})
        reasons.append(f'按算法线索选配分类器 {chosen}')
        steps.append({'tool_id': 'T13', 'params': {'average': 'macro'}})
        reasons.append('评估分类指标，输出准确率、精确率、召回率与 F1')
        steps.append({'tool_id': 'T14', 'params': {'normalize': False}})
        reasons.append('输出混淆矩阵，便于查看各类别误判')
        return {'steps': _scale_after_split(steps), 'reasons': reasons, 'supported': True}

    # 聚类任务
    n_components = intent.get('n_components')
    if intent.get('dimension') or n_components:
        k = n_components or 2
        steps.append({'tool_id': 'T06', 'params': {'n_components': k}})
        reasons.append(f'语句要求降维，先降到 {k} 维便于聚类与可视化')
    chosen = algo if algo in {'T15', 'T16', 'T17'} else 'T15'
    if chosen == 'T15':
        k = intent.get('n_clusters') or 3
        steps.append({'tool_id': 'T15', 'params': {'n_clusters': k, 'random_state': 42}})
        reasons.append(f'按簇数线索选配 K 均值，簇数取 {k}；未指定时按默认 3 并在此注明')
    elif chosen == 'T17':
        k = intent.get('n_clusters') or 3
        steps.append({'tool_id': 'T17', 'params': {'n_clusters': k}})
        reasons.append(f'按簇数线索选配层次聚类，簇数取 {k}；未指定时按默认 3 并在此注明')
    else:
        steps.append({'tool_id': chosen, 'params': {}})
        reasons.append(f'按算法线索选配聚类工具 {chosen}')
        if intent.get('n_clusters'):
            reasons.append('密度聚类按邻域密度自动决定簇数，不使用语句里的簇数')
    steps.append({'tool_id': 'T18', 'params': {}})
    reasons.append('用轮廓系数评估簇结构')
    steps.append({'tool_id': 'T23', 'params': {'label_col': 'cluster'}})
    reasons.append('输出聚类结果图')
    return {'steps': steps, 'reasons': reasons, 'supported': True}


def _scale_after_split(steps: list[dict]) -> list[dict]:
    """把标准化/归一化挪到「训练测试划分」之后。

    标准化若在划分之前做，均值和方差是用包含测试集的全量数据算出来的，
    测试集信息会漏进训练过程（数据泄漏），指标虚高。工具本身已支持在划分后
    只用训练集拟合，所以顺序要跟它对上。
    """
    ids = [s['tool_id'] for s in steps]
    if 'T05' not in ids:
        return steps
    scale = [s for s in steps if s['tool_id'] in ('T02', 'T03')]
    if not scale:
        return steps
    rest = [s for s in steps if s['tool_id'] not in ('T02', 'T03')]
    at = next(i for i, s in enumerate(rest) if s['tool_id'] == 'T05')
    return rest[:at + 1] + scale + rest[at + 1:]


def describe_plan(plan: dict, specs: dict) -> str:
    """把选配结果渲染成一句话说明，列出每一步工具名称与顺序。"""
    names = [specs.get(step['tool_id'], step['tool_id']) for step in plan['steps']]
    return ' → '.join(names)
