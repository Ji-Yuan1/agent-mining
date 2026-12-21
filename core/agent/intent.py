"""意图解析：内置词典、槽位模板与正则，把自然语言转换为结构化任务描述。"""
from __future__ import annotations

import re

DATASET_TERMS = {
    'iris': ['iris', '鸢尾花', '鸢尾'],
    'wine': ['wine', '红酒', '葡萄酒'],
    'digits': ['digits', '手写数字', '数字识别'],
    'breast_cancer': ['breast_cancer', '乳腺癌', '乳腺'],
    'diabetes': ['diabetes', '糖尿病'],
    'california_housing': ['california_housing', '加州房价', '房价', '住房'],
}

ALGO_TERMS = {
    'T08': ['朴素贝叶斯', '贝叶斯', 'naive bayes', 'naivebayes'],
    'T07': ['knn', 'k 近邻', 'k近邻', '最近邻'],
    'T09': ['决策树', 'decisiontree', 'decision tree'],
    'T10': ['随机森林', 'randomforest', 'random forest'],
    'T11': ['支持向量机', 'svm', '支持向量'],
    'T12': ['逻辑回归', 'logistic'],
    'T26': ['线性回归', 'linearregression', 'linear regression', '最小二乘'],
    'T27': ['随机森林回归', 'randomforestregressor'],
    'T15': ['kmeans', 'k 均值', 'k均值', '均值聚类'],
    'T16': ['dbscan', '密度聚类'],
    'T17': ['层次聚类', 'agglomerative'],
}

# 交叉验证是"评估方式"而不是模型线索，单独识别，避免和分类器被同一字段抢走
CV_TERMS = ['交叉验证', 'k 折', 'k折', '轮流当测试集', '反复切分', '多次切分', 'cross validation']

# 明确的回归动作词：只有出现这些说法才直接跑回归，「房价」「价格」这类名词不够
REGRESSION_VERBS = ['预测', '回归', '拟合', '估计', '估算', '推算', '预判', '预测数值']
# 除「看看/看下」外的动作词：句子只由「看看 + 名词」构成时（如「看看房价」），
# 说明不了要做预测还是只看分布，退回追问而不是直接跑一条 4 步回归链
INTENT_ACTION_HINTS = ['研究', '分析', '预测', '回归', '拟合', '估计', '估算', '推算', '预判',
                       '建模', '训练', '分类', '聚类', '画', '图', '指标', '结论', '评估',
                       '对比', '建议', '解释', '给出', '挖掘']

TASK_TERMS = {
    'classification': ['分类', '判别', '识别', '预测类别', '二分类', '多分类',
                       '预测', '会不会', '是否', '流失', '跑掉', '打标签', '归类', '哪些人'],
    'clustering': ['聚类', '分群', '分组', '簇', '分成', '分为', '划分成', '几类', '分堆', '聚一聚'],
    'regression': ['回归', '预测数值', '预测房价', '预测价格', '预测销量',
                   '房价', '价格', '销量', '连续数值'],
    'profile': ['数据特征', '数据概览', '数据概况', '特征概览', '描述统计', '统计描述',
                '数据结构', '数据情况', '基本信息', '初步研究', '初步了解', '了解一下',
                '看看数据', '数据长什么样', '看懂数据', '了解数据', '特征', '概览', '概况'],
    'visualize': ['散点图', '散点', '直方图', '分布图', '分布', '箱线图', '箱型图', '热力图',
                  '相关性图', '相关性', '有没有关系', '关系', '柱状图', '饼图', '画图', '绘图',
                  '可视化', '画出来', '画个图', '画个', '出图'],
}

CHART_TERMS = {
    'scatter': ['散点'],
    'box': ['箱线', '箱型', 'boxplot'],
    'heatmap': ['热力', '相关性', '关系'],
    'hist': ['直方', '分布', 'hist'],
}

METRIC_TERMS = ['精确率', '召回率', '准确率', 'f1', '混淆矩阵', '指标', '精准率']
PLOT_TERMS = ['画', '图', '可视化', '展示', '分布']
STANDARD_TERMS = ['标准化', 'z-score', 'zscore', '零均值', '统一量纲']
NORMALIZE_TERMS = ['归一化', '缩放到', '0-1']
MISSING_TERMS = ['缺失', '空值', '填补', '填充']
DIM_TERMS = ['降维', '主成分', 'pca']

# 宽泛的「全做」请求：没有具体任务动作时应自动规划完整流程，而不是反问用户
FULL_TERMS = ['所有数据挖掘', '全部数据挖掘', '所有能做的', '能做的所有', '能做的都做',
              '所有分析', '全部分析', '所有处理', '全部处理', '完整流程', '全流程',
              '全套', '一条龙', '尽可能全面', '尽可能多', '都做一遍',
              '常见处理', '常见的处理', '常规处理', '常规的处理', '一些处理', '一些常见的',
              '数据处理', '数据预处理', '常见的数据挖掘', '常规的数据挖掘', '帮我处理一下']
FULL_PATTERN = re.compile(
    r'(?:所有|全部|各种|完整|全套|一条龙|尽可能|一些|常见|常规|基本|简单)'
    r'.{0,10}(?:数据挖掘|分析|处理|工作|流程|步骤)')

CN_NUM = {'一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
          '六': 6, '七': 7, '八': 8, '九': 9, '十': 10}


def _to_int(text: str) -> int | None:
    """把阿拉伯数字或中文数字（一~十）转成整数，失败返回 None。"""
    text = text.strip()
    if text.isdigit():
        return int(text)
    return CN_NUM.get(text)


def _hits(haystack: str, terms: list[str]) -> list[str]:
    """返回 terms 中所有在 haystack 里出现过的词（忽略大小写）。"""
    found = []
    for term in terms:
        if term.lower() in haystack:
            found.append(term)
    return found


def detect_datasets(text: str) -> list[dict]:
    """按内置词典识别语句里提到的数据集，返回 [{dataset_id, terms}]。

    规则解析与大模型解析共用这一层：模型负责判断任务与参数，数据集名称交给词典，
    避免模型把「红酒数据」这种口语名直接当标识、导致后面检索不到。
    """
    lowered = (text or '').lower().replace('（', '(').replace('）', ')')
    hits = []
    for key, terms in DATASET_TERMS.items():
        matched = _hits(lowered, terms)
        if matched:
            hits.append({'dataset_id': key, 'terms': matched})
    return hits


def parse(text: str) -> dict:
    """解析用户语句，返回结构化任务描述与解析证据。"""
    raw = text or ''
    lowered = raw.lower().replace('（', '(').replace('）', ')')

    dataset_hits = detect_datasets(raw)

    algorithm = None
    algorithm_term = ''
    for tool_id, terms in ALGO_TERMS.items():
        matched = _hits(lowered, terms)
        if matched:
            longest = max(matched, key=len)
            if len(longest) > len(algorithm_term):
                algorithm, algorithm_term = tool_id, longest

    # 任务词判定前先遮掉数据集名称：像「员工离职预测」「学生成绩是否通过」这类名称里
    # 自带「预测」「是否」，不遮掉会把「画热力图」「做回归」带偏成分类任务。
    # 算法名同理：「逻辑回归」含「回归」、「随机森林回归」含「随机森林」。
    masked = lowered
    task_vocab = {term for terms in TASK_TERMS.values() for term in terms}
    mask_terms = set()
    for item in dataset_hits:
        for term in item['terms']:
            term_low = term.lower()
            # 内置同义词里像「房价」「数字识别」本身就可能是任务词，不遮；
            # 其余专属名称（糖尿病、鸢尾花、breast_cancer…）可以安全遮掉。
            if term_low not in task_vocab and not any(v in term_low for v in task_vocab if len(v) >= 2):
                mask_terms.add(term_low)
    try:
        from .. import dataset_manager
        for item in dataset_manager.list_datasets():
            name = (item.get('name') or '').strip().lower().replace('（', '(').replace('）', ')')
            if len(name) >= 2 and name in lowered:
                mask_terms.add(name)
    except Exception:
        pass  # 数据集注册表不可用时只按内置词典遮词，不影响解析
    for term in sorted(mask_terms, key=len, reverse=True):
        if term:
            masked = masked.replace(term, '□' * len(term))
    if algorithm_term:
        masked = masked.replace(algorithm_term, '□' * len(algorithm_term))

    task_hits = {}
    for task_type, terms in TASK_TERMS.items():
        matched = _hits(masked, terms)
        if matched:
            task_hits[task_type] = matched

    # 画图意图单独记，只有没有建模意图时才当成可视化任务，
    # 这样“用决策树分类并画混淆矩阵”仍然走分类流程
    viz_terms = task_hits.pop('visualize', [])

    # 交叉验证的识别要早于任务类型判定，它本身就是建模意图
    cv_hit = _hits(masked, CV_TERMS)
    cv_folds = None
    if cv_hit:
        match = re.search(r'([0-9一二两三四五六七八九十]+)\s*折', lowered)
        if match:
            cv_folds = _to_int(match.group(1))

    task_type = 'unknown'
    # 显式说法优先：句子里明说「分成 N 类 / 聚类」就是聚类，明说图表类型且没有分类动词就是可视化。
    # 否则「把会员流失演示分成 3 类」会被 "流失" 这个分类词抢走，选配成分类器。
    strong_cluster = bool(re.search(
        r'(?:分成|分为|聚成|划分成|归成)\s*[0-9一二两三四五六七八九十]+\s*(?:类|个簇|簇|组)', masked)) \
        or '聚类' in masked
    strong_chart = any(term in masked for term in
                       ('散点图', '散点', '直方图', '箱线图', '箱型图', '热力图', '相关性', '关系', '分布'))
    classify_verb = any(term in masked for term in ('分类', '判别', '识别', '预测'))
    if strong_cluster:
        task_type = 'clustering'
    elif strong_chart and not classify_verb:
        task_type = 'visualize'
    elif task_hits:
        # 取命中词最长的一类，避免“分成三类”被当作分类
        priority = sorted(task_hits.items(), key=lambda kv: max(len(t) for t in kv[1]), reverse=True)
        task_type = priority[0][0]
        # 「分类后看特征重要性」这类句子既有分类又有特征：有建模动作时建模优先，
        # 概览只在没有建模意图时单独成任务
        modeling = {'classification', 'clustering', 'regression'} & set(task_hits)
        if task_type == 'profile' and modeling:
            task_type = sorted(modeling, key=lambda k: max(len(t) for t in task_hits[k]), reverse=True)[0]
        # 「画个图看看数据」明确要出图，按可视化处理，不要只给一张概览表
        elif task_type == 'profile' and any(t in masked for t in ('画个', '画出来', '绘图', '可视化')):
            task_type = 'visualize'
        # 「预测房价」里“预测”只是通用动词、“房价”才是任务线索：两者同时命中时按回归处理
        generic_pred = {'预测', '预测类别'}
        if (task_type == 'classification' and 'regression' in task_hits
                and set(task_hits['classification']) <= generic_pred):
            task_type = 'regression'
    if task_type == 'unknown' and algorithm:
        if algorithm in ('T15', 'T16', 'T17'):
            task_type = 'clustering'
        elif algorithm in ('T26', 'T27'):
            task_type = 'regression'
        else:
            task_type = 'classification'
    # 算法名被遮掉之后，句子里可能只剩「预测」这类通用动词，任务类型会被判成分类：
    # 「用线性回归预测糖尿病」就该是回归。只在这种「仅靠通用动词」的情况下按算法纠正，
    # 句子里有明确任务词（如「用决策树做回归」）时仍按用户说的任务走，不替他改主意。
    if algorithm and task_type in ('classification', 'regression'):
        expected_task = {'T15': 'clustering', 'T16': 'clustering', 'T17': 'clustering',
                         'T26': 'regression', 'T27': 'regression'}.get(algorithm, 'classification')
        generic_only = set(task_hits.get(task_type, [])) <= {'预测', '预测类别', '识别'}
        if expected_task != task_type and generic_only:
            task_type = expected_task
    # 「用随机森林做回归」会被识别成随机森林分类器 T10，但任务已明确是回归：
    # 对齐到同族的随机森林回归 T27，避免界面把算法线索显示成分类器。
    if task_type == 'regression' and algorithm == 'T10':
        algorithm = 'T27'
    # 「交叉验证」只有分类才有意义，它是明确建模信号，优先于"画图"这类弱信号
    if task_type == 'unknown' and cv_hit:
        task_type = 'classification'
    if task_type == 'unknown' and viz_terms:
        task_type = 'visualize'

    # 「把所有能做的数据挖掘工作都做一遍」这类宽泛请求：没有具体任务动作，
    # 标记为 full，由 selector 按数据集类型生成完整流程，不再反问用户
    full_hit = _hits(lowered, FULL_TERMS)
    if task_type == 'unknown' and (full_hit or FULL_PATTERN.search(lowered)):
        task_type = 'full'

    # 「看看房价」「价格怎么样」只有名词没有动作，直接跑一条 4 步回归链并不稳妥：
    # 既没有预测/回归这类词、也没有任何分析方法时退回追问，让用户补一句想看什么
    if (task_type == 'regression' and algorithm not in ('T26', 'T27')
            and not _hits(masked, REGRESSION_VERBS)
            and not _hits(masked, INTENT_ACTION_HINTS)):
        task_type = 'unknown'

    chart = None
    if task_type == 'visualize':
        for name, terms in CHART_TERMS.items():
            if _hits(lowered, terms):
                chart = name
                break
        chart = chart or 'hist'

    n_clusters = None
    match = re.search(r'(?:分成|分为|聚成|划分成)\s*([0-9一二两三四五六七八九十]+)\s*(?:类|个簇|簇|组)', lowered)
    if match:
        n_clusters = _to_int(match.group(1))
    if n_clusters is None:
        match = re.search(r'([0-9一二两三四五六七八九十]+)\s*(?:个)?簇', lowered)
        if match:
            n_clusters = _to_int(match.group(1))

    n_components = None
    match = re.search(r'(?:降(?:到|成|为|至)?|压缩到)\s*([0-9一二两三四五六七八九十]+)\s*维', lowered)
    if match:
        n_components = _to_int(match.group(1))
    if n_components is None:
        match = re.search(r'([0-9一二两三四五六七八九十]+)\s*维', lowered)
        if match:
            n_components = _to_int(match.group(1))

    metrics_hit = _hits(lowered, METRIC_TERMS)
    plot_hit = _hits(lowered, PLOT_TERMS)
    standard_hit = _hits(lowered, STANDARD_TERMS)
    normalize_hit = _hits(lowered, NORMALIZE_TERMS)
    missing_hit = _hits(lowered, MISSING_TERMS)
    dim_hit = _hits(lowered, DIM_TERMS)
    if n_components and not dim_hit:
        dim_hit = ['维数']

    ambiguous = []
    if not dataset_hits:
        ambiguous.append('dataset')
    if task_type == 'unknown':
        ambiguous.append('task')
    if task_type == 'clustering' and n_clusters is None and algorithm == 'T15':
        ambiguous.append('n_clusters')

    return {
        'text': raw,
        'task_type': task_type,
        'chart': chart,
        'datasets': dataset_hits,
        'algorithm': algorithm,
        'n_clusters': n_clusters,
        'n_components': n_components,
        'need_metrics': bool(metrics_hit) or task_type in ('classification', 'regression', 'full'),
        'need_plot': bool(plot_hit) or bool(viz_terms) or task_type in ('clustering', 'visualize', 'full'),
        'standardize': bool(standard_hit),
        'normalize': bool(normalize_hit),
        'fill_missing': bool(missing_hit),
        'dimension': bool(dim_hit) or bool(n_components),
        'cross_validate': bool(cv_hit),
        'cv_folds': cv_folds,
        'ambiguous': ambiguous,
        'evidence': {
            'dataset_terms': [t for item in dataset_hits for t in item['terms']],
            'algorithm_term': algorithm_term,
            'task_terms': {k: v for k, v in task_hits.items()},
            'chart_terms': viz_terms,
            'metric_terms': metrics_hit,
            'plot_terms': plot_hit,
            'cv_terms': cv_hit,
            'full_terms': full_hit,
        },
    }


def describe(intent: dict) -> str:
    """把解析结果转成便于界面展示的一段话。"""
    task_label = {'classification': '分类', 'clustering': '聚类', 'regression': '回归',
                  'visualize': '可视化', 'profile': '数据概览', 'full': '全流程（自动规划）',
                  'unknown': '未识别'}[intent['task_type']]
    algo = intent['algorithm'] or '未指定'
    if intent['algorithm']:
        try:
            from ..tool_registry import get_spec
            algo = f'{get_spec(intent["algorithm"]).name}（{intent["algorithm"]}）'
        except Exception:  # 工具表未加载时退回编号，不影响解析展示
            pass
    dataset = '、'.join(item['dataset_id'] or '／'.join(item['terms'])
                       for item in intent['datasets']) or '未指定'
    parts = [f'任务类型：{task_label}', f'数据集线索：{dataset}', f'算法线索：{algo}']
    # 图表类型只有可视化任务才有意义，分类/聚类句里不显示，避免看起来像解析错了
    if intent.get('chart') and intent['task_type'] == 'visualize':
        chart_name = {'scatter': '散点图', 'hist': '直方图', 'box': '箱线图', 'heatmap': '热力图'}
        parts.append(f'图表类型：{chart_name.get(intent["chart"], intent["chart"])}')
    if intent['n_clusters']:
        parts.append(f'簇数：{intent["n_clusters"]}')
    if intent['n_components']:
        parts.append(f'降维维数：{intent["n_components"]}')
    if intent.get('cross_validate'):
        folds = intent.get('cv_folds')
        parts.append(f'交叉验证：{folds} 折' if folds else '交叉验证')
    parts.append('需要指标' if intent['need_metrics'] else '不需要指标')
    return '；'.join(parts)
