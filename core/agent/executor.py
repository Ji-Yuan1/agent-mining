"""执行编排与结果解释：串联解析、检索、选配与流程执行，用模板生成解释。"""
from __future__ import annotations

import pandas as pd

from .. import dataset_manager
from ..pipeline import CLASSIFIER_TOOLS, CLUSTER_TOOLS, REGRESSION_TOOLS, Pipeline
from ..tool_registry import get_spec
from . import intent as intent_parser
from . import llm
from . import selector


def _dataset_by_name(text: str) -> str | None:
    """内置词典只认固定名称，这里再按注册表里的数据集名做一次直白匹配（含上传的数据集）。

    既认完整名称出现在句子里，也认「名称核心」（去掉尺寸与宽表等形态词）出现，
    例如数据叫「电商用户行为宽表_3000x3000」、用户只说「电商用户行为」也能对上。
    """
    lowered = (text or '').lower()
    hit, hit_len = None, 0
    for item in dataset_manager.list_datasets():
        keys = [(item['name'] or '').strip().lower(), selector._core(item['name'])]
        for name in keys:
            if len(name) >= 2 and name in lowered and len(name) > hit_len:
                hit, hit_len = item['dataset_id'], len(name)
    return hit


_PROFILE_COLUMN_LIMIT = 80


def _dataset_profile(dataset_id: str) -> dict:
    """给 AI 规划器的数据集概况：列名、类型、缺失数，保持紧凑以控制请求体积。

    宽表（几千列）不能把列名整份塞进提示词：请求会膨胀到几十万 token，
    模型要么被截断、要么只顾着看列名而漏掉「必须包含建模与指标」这类规则。
    这里只列前若干列，并显式说明总列数。
    """
    try:
        df, _ = dataset_manager.get_dataset(dataset_id)
    except (KeyError, FileNotFoundError, OSError):
        return {}
    columns = list(df.columns)
    shown = columns[:_PROFILE_COLUMN_LIMIT]
    profile = {
        'n_samples': int(len(df)),
        'n_columns': len(columns),
        'columns': [{'name': col,
                     'dtype': 'numeric' if pd.api.types.is_numeric_dtype(df[col]) else 'text',
                     'missing': int(df[col].isna().sum())}
                    for col in shown],
    }
    if len(columns) > len(shown):
        profile['columns_note'] = (f'共 {len(columns)} 列，为控制长度只列出前 {len(shown)} 列；'
                                   '其余列类型与前者类似，规划时按整体特征处理即可')
    return profile


def _completion_steps(parsed: dict, tool_ids: list[str]) -> list[dict]:
    """给大模型编排的步骤链补必备环节。

    模型常只给「划分 + 模型」甚至只给预处理，跑完既没有指标也没有图，用户看到的就是
    「做了一下就没了」。这里按任务类型补齐：缺模型补模型，缺指标补指标，缺图补图。
    """
    used = set(tool_ids)
    extra: list[dict] = []
    task = parsed.get('task_type')
    if task == 'regression':
        if not used & REGRESSION_TOOLS:
            extra.append({'tool_id': 'T27', 'params': {},
                          'why': '补充随机森林回归模型：没有模型就只能停在预处理，给不出任何指标'})
        if 'T28' not in used:
            extra.append({'tool_id': 'T28', 'params': {},
                          'why': '补充回归指标（MAE、RMSE、R²），否则结果里没有可量化的结论'})
        if 'T29' not in used:
            extra.append({'tool_id': 'T29', 'params': {},
                          'why': '补充预测值与真实值对比图，便于一眼看出预测偏差'})
    elif task == 'classification' and not parsed.get('cross_validate'):
        if not used & CLASSIFIER_TOOLS and 'T25' not in used:
            extra.append({'tool_id': 'T10', 'params': {},
                          'why': '补充分类模型：没有模型就只能停在预处理，给不出任何指标'})
        if 'T13' not in used:
            extra.append({'tool_id': 'T13', 'params': {'average': 'macro'},
                          'why': '补充分类指标（准确率、精确率、召回率、F1），让结果可量化'})
        if not {'T14', 'T24'} & used:
            extra.append({'tool_id': 'T14', 'params': {'normalize': False},
                          'why': '补充混淆矩阵图，看清哪些类别被分错'})
    elif task == 'clustering':
        if not used & CLUSTER_TOOLS:
            extra.append({'tool_id': 'T15', 'params': {'n_clusters': 3, 'random_state': 42},
                          'why': '补充 K 均值聚类：没有聚类就只能停在预处理，给不出分组结果'})
        if 'T18' not in used:
            extra.append({'tool_id': 'T18', 'params': {},
                          'why': '补充轮廓系数，给聚类效果一个可比较的分数'})
        if 'T23' not in used:
            extra.append({'tool_id': 'T23', 'params': {'label_col': 'cluster'},
                          'why': '补充聚类结果图，直观确认分组是否分开'})
    return extra


def _repair_steps(steps: list[dict]) -> tuple[list[dict], list[str]]:
    """修补大模型编排里常见的顺序问题，避免整条计划直接作废。

    - 交叉验证（T25）自带建模与指标，T13/T14/T24 没有预测结果可用，直接去掉；
    - 模型前缺少训练测试划分时补上 T05；
    - 评估/画图步骤找不到上游模型或聚类时去掉。
    """
    notes: list[str] = []
    ids = [step['tool_id'] for step in steps]
    if 'T25' in ids:
        redundant = {'T13', 'T14', 'T24'}
        if any(step['tool_id'] in redundant for step in steps):
            steps = [step for step in steps if step['tool_id'] not in redundant]
            notes.append('交叉验证已自带评估结果，去掉多余的分类指标/混淆矩阵步骤')

    first_model = next((index for index, step in enumerate(steps)
                        if step['tool_id'] in CLASSIFIER_TOOLS | REGRESSION_TOOLS), None)
    if first_model is not None and 'T05' not in [s['tool_id'] for s in steps[:first_model]]:
        tool_id = steps[first_model]['tool_id']
        steps.insert(first_model, {'tool_id': 'T05',
                                   'params': {'test_size': 0.3, 'random_state': 42,
                                              'stratify': tool_id in CLASSIFIER_TOOLS}})
        notes.append('模型前缺少训练测试划分，已自动补上 T05')

    def _drop_without_upstream(target: set[str], requires: set[str]) -> list[dict]:
        """按顺序扫描，丢掉排在所需上游模型/聚类之前的评估或画图步骤。"""
        kept: list[dict] = []
        seen = False
        for step in steps:
            if step['tool_id'] in requires:
                seen = True
            if step['tool_id'] in target and not seen:
                notes.append(f'去掉缺少上游模型/聚类结果的步骤 {step["tool_id"]}')
                continue
            kept.append(step)
        return kept

    steps = _drop_without_upstream({'T13', 'T14', 'T24'}, CLASSIFIER_TOOLS)
    steps = _drop_without_upstream({'T28', 'T29'}, REGRESSION_TOOLS)
    steps = _drop_without_upstream({'T18', 'T23'}, CLUSTER_TOOLS)
    return steps, notes


def _guard_steps(steps: list[dict], target: str | None) -> tuple[list[dict], list[str]]:
    """守住「参数默认值」和「预处理必须在前」这两条硬约束。

    大模型只该决定「用哪些工具、按什么顺序」，不该改工具的默认参数、更不该把
    目标列当成普通特征喂进编码器。这里做三件事，全部记录到 notes 里让用户看见：
    1. 编码类工具的参数里若出现目标列，直接剔除；
    2. 训练测试划分与交叉验证同时出现时，去掉划分（交叉验证自带切分与建模）；
    3. 预处理步骤被排到划分之后时，挪到划分之前；
    4. 标准化/归一化排在划分之前时挪到划分之后，与交叉验证同现时并入 T25 在每折内部完成。
    """
    notes: list[str] = []
    kept: list[dict] = []
    for step in steps:
        params = dict(step.get('params') or {})
        if step['tool_id'] == 'T04':
            cols = params.get('columns')
            if isinstance(cols, list) and target and target in cols:
                params['columns'] = [c for c in cols if c != target]
                notes.append(f'编码参数里混进了目标列「{target}」，已剔除（目标列不能参与编码）')
        if step['tool_id'] == 'T05' and params.get('stratify') is False:
            # 分层抽样由工具默认值决定，不属于「任务口径」；被改掉会让类别比例失真
            params.pop('stratify')
            notes.append('训练测试划分的分层抽样被改成了「否」，已恢复默认「是」')
        kept.append({**step, 'params': params})

    ids = [s['tool_id'] for s in kept]
    if 'T25' in ids and 'T05' in ids:
        before = len(kept)
        kept = [s for s in kept if s['tool_id'] != 'T05']
        if len(kept) < before:
            notes.append('交叉验证自带切分与建模，已去掉多余「训练测试划分」步骤')

    # 预处理必须发生在建模之前：缺失填充与类别编码放到划分之后会只作用于全量数据、
    # 训练/测试集仍是原始值，指标等于没处理。标准化/归一化不在此列——它在划分之后
    # 做才是正确做法（只用训练集拟合参数），挪到前面反而造成数据泄漏。
    preprocess_ids = {'T01', 'T04'}
    split_at = next((i for i, s in enumerate(kept) if s['tool_id'] == 'T05'), None)
    if split_at is not None:
        late = [s for s in kept[split_at + 1:] if s['tool_id'] in preprocess_ids]
        if late:
            rest = [s for s in kept if not (s['tool_id'] in preprocess_ids
                                            and s in late)]
            kept = rest[:split_at] + late + rest[split_at:]
            names = '、'.join(get_spec(s['tool_id']).name for s in late)
            notes.append(f'{names}原本排在「训练测试划分」之后，已挪到划分之前'
                         '（否则训练集与测试集编码不一致）')

    # 缩放步骤（T02 标准化 / T03 归一化）：划分后做才是正确做法（只用训练集拟合），
    # 交叉验证则必须并进 T25 在每一折内部做，放在外面同样会用上测试折信息。
    scale_ids = {'T02', 'T03'}
    if 'T25' in [s['tool_id'] for s in kept] and any(s['tool_id'] in scale_ids for s in kept):
        kept = [s for s in kept if s['tool_id'] not in scale_ids]
        for step in kept:
            if step['tool_id'] == 'T25':
                step['params']['scale'] = True
        notes.append('交叉验证自带数据切分，标准化/归一化已并入 T25 在每一折内部完成，避免数据泄漏')

    split_at = next((i for i, s in enumerate(kept) if s['tool_id'] == 'T05'), None)
    if split_at is not None:
        early_scale = [s for s in kept[:split_at] if s['tool_id'] in scale_ids]
        if early_scale:
            rest = [s for s in kept if s['tool_id'] not in scale_ids]
            at = next(i for i, s in enumerate(rest) if s['tool_id'] == 'T05')
            kept = rest[:at + 1] + early_scale + rest[at + 1:]
            names = '、'.join(get_spec(s['tool_id']).name for s in early_scale)
            notes.append(f'{names}原本排在「训练测试划分」之前，已挪到划分之后'
                         '（只用训练集拟合缩放参数，避免测试集信息泄漏）')
    return kept, notes


_GENERIC_CLASSIFICATION_TERMS = {'预测', '预测类别'}
_EXPLICIT_CLASSIFICATION_CUES = ('分类', '判别', '识别', '归类', '打标签', '流失', '会不会', '是否',
                                 '哪些人', '二分类', '多分类', '类别')


def _align_task_with_dataset(parsed: dict, meta: dict) -> dict:
    """当数据集目标列是连续数值、语句只说了通用「预测」时，把任务对齐为回归。

    例：「糖尿病数据预测血糖」里的「预测」只是通用动词，不代表类别预测；糖尿病的目标列是
    连续数值，应当按回归执行，而不是因为「连续数值无法分类」整体拒绝。
    句子里出现明确分类说法（分类、判别、是否、会不会、流失……）时保持用户原意不改。
    """
    if parsed.get('task_type') != 'classification' or meta.get('task_type') != 'regression':
        return parsed
    terms = parsed.get('evidence', {}).get('task_terms', {}).get('classification')
    if terms is not None and set(terms) != {'模型判断'}:
        generic_only = set(terms) <= _GENERIC_CLASSIFICATION_TERMS
    else:
        text = parsed.get('text', '')
        generic_only = not any(cue in text for cue in _EXPLICIT_CLASSIFICATION_CUES)
    if not generic_only:
        return parsed
    ambiguous = [item for item in parsed.get('ambiguous', []) if item != 'task']
    evidence = dict(parsed.get('evidence') or {})
    evidence['task_adjusted'] = '数据集目标列是连续数值，将通用「预测」动作按回归任务处理'
    return {**parsed, 'task_type': 'regression', 'ambiguous': ambiguous, 'evidence': evidence}


_FULL_FLOW_CUES = ('常见', '常规', '完整', '全部', '处理和分析', '分析处理', '数据挖掘',
                   '挖一挖', '都做', '能做的', '都可以')


def _looks_like_full_flow(text: str, parsed: dict) -> bool:
    """判断是否属于「做一套通用处理与分析」的宽泛请求。

    这类请求要跑完整流程；大模型偶尔会理解成「只想看数据概况」而只排一步概览，
    用确定性关键词兜住，保证同一句话每次都能拿到完整流程。
    明确说「只看数据概览/统计描述」时不在此列。
    """
    if parsed.get('task_type') == 'full':
        return True
    if parsed.get('task_type') not in ('profile', 'unknown'):
        return False
    return any(cue in (text or '') for cue in _FULL_FLOW_CUES)


def _resolve_dataset(parsed: dict, text: str, dataset_id: str | None
                     ) -> tuple[str | None, dict | None, list[dict], str | None]:
    """按与 run_task 相同的规则确定数据集，返回 (编号, 元信息, 候选, 追问)。

    预演与实际运行共用这一层，避免「预演显示不支持、真跑却成功」这类前后不一致。
    """
    candidates: list[dict] = []
    if dataset_id is None:
        candidates = selector.score_datasets(parsed)
        # 语句里直接点名了某个已入库数据集（例如上传后起的中文名）时优先采用，避免多余的追问
        named = _dataset_by_name(text)
        if named:
            dataset_id = named
            hit_meta = dataset_manager.find_dataset(named)
            if hit_meta:
                candidates = [{'dataset_id': named, 'name': hit_meta['name'],
                               'task_type': hit_meta['task_type'], 'score': 10.0,
                               'reasons': ['语句里点名了这个数据集']}] + [
                                  c for c in candidates if c['dataset_id'] != named]
        elif not candidates or candidates[0]['score'] < 6:
            # 只有任务类型一致（≤3.5 分）不足以认定数据集，宁可反问也不猜
            return None, None, candidates, '请指明要分析的数据集，可使用内置数据集或先上传 CSV。'
        else:
            dataset_id = candidates[0]['dataset_id']
    try:
        _, meta = dataset_manager.get_dataset(dataset_id)
    except (KeyError, FileNotFoundError) as exc:
        return None, None, candidates, f'数据集不可用：{exc}'
    return dataset_id, meta, candidates, None


def preview_plan(text: str, dataset_id: str | None = None) -> dict:
    """本地规则预演：只解析并生成步骤链，不执行、不联网，供运行前确认。

    dataset_id 为空时按与 run_task 相同的数据集识别逻辑选数据；只有界面勾选
    「强制使用左侧选中的数据集」时才传入固定 dataset_id。
    """
    parsed = intent_parser.parse(text or '')
    if _looks_like_full_flow(text or '', parsed):
        parsed = {**parsed, 'task_type': 'full'}
    if parsed['task_type'] == 'unknown':
        return {'supported': False, 'reason': '没有识别到可执行的任务动作'}
    dataset_id, meta, _, question = _resolve_dataset(parsed, text, dataset_id)
    if question or meta is None:
        return {'supported': False, 'reason': question or '当前数据集不可用'}
    parsed = _align_task_with_dataset(parsed, meta)
    plan = selector.build_plan(parsed, meta)
    if not plan.get('supported'):
        return {'supported': False, 'reason': (plan.get('reasons') or ['当前任务不受支持'])[0]}
    task_type = meta['task_type'] if parsed['task_type'] == 'full' else parsed['task_type']
    steps = []
    for step in plan['steps']:
        try:
            name = get_spec(step['tool_id']).name
        except KeyError:
            name = step['tool_id']
        steps.append({'tool_id': step['tool_id'], 'name': name,
                      'params': dict(step.get('params') or {})})
    return {
        'supported': True,
        'dataset_name': meta['name'],
        'task_type': task_type,
        'task_cn': {'classification': '分类', 'clustering': '聚类', 'regression': '回归',
                    'profile': '数据概览', 'visualize': '可视化'}.get(task_type, task_type),
        'steps': steps,
        'step_names': ' → '.join(s['name'] for s in steps),
        'estimated_seconds': round(0.4 + 0.25 * len(steps), 1),
    }


def run_task(text: str, dataset_id: str | None = None, save_record: bool = True,
             use_llm: bool = False, progress=None) -> dict:
    """执行一次自然语言任务，返回解析、候选、计划、轨迹与解释。

    use_llm 默认 False：程序化调用与测试一律走本地规则，避免隐式联网与不可复现。
    只有界面勾选「用大模型解析这句话」或脚本显式传 True 时才调用模型；
    调用失败、超时或输出不合法时静默回退规则，并在 parser 字段标明实际来源。
    progress 为可选回调 progress(阶段, 进度比例, 说明)，供界面显示执行到哪一步。
    """
    def report(stage: str, ratio: float, detail: str = '') -> None:
        """把进度转发给界面；未传入回调时什么都不做。"""
        if progress:
            progress(stage, ratio, detail)

    report('解析意图', 0.05, '大模型正在理解这句话' if use_llm else '本地规则解析')
    parsed = None
    parser_name = 'rule'
    llm_note = ''
    if use_llm:
        parsed = llm.parse(text)
        if parsed:
            parser_name = 'llm'
            if parsed.get('task_type') == 'unknown':
                # 模型没判断出任务类型时再用本地规则试一次：
                # 规则能识别（如「把所有能做的都做一遍」）就用规则，避免明明有答案还反问用户
                fallback = intent_parser.parse(text)
                if fallback['task_type'] != 'unknown':
                    parsed = fallback
                    parser_name = 'rule'
                    llm_note = '大模型未识别出任务类型，已改用本地规则解析'
    if not parsed:
        parsed = intent_parser.parse(text)
    if _looks_like_full_flow(text, parsed):
        # 宽泛请求统一按全流程处理：大模型偶尔会把它判成「只看数据概况」，
        # 结果只跑一步概览就结束，用户会觉得「做了一下就没了」
        parsed = {**parsed, 'task_type': 'full'}
    report('解析意图', 0.2, intent_parser.describe(parsed))
    base = {'intent': parsed, 'describe': intent_parser.describe(parsed), 'parser': parser_name}
    # 回退是设计行为，但必须把「哪一段、为什么」交给界面，否则用户只会看到"没接上"
    notes: list[str] = []
    # 修补（用了大模型的编排，但替它纠正了参数/顺序）要与回退分开说，
    # 否则界面会把"修补"误报成"大模型失败了、退回本地规则"
    repair_notes: list[str] = []
    if use_llm and parser_name == 'rule':
        notes.append('解析：' + (llm_note or llm.last_error() or '返回内容不合规'))

    if parsed['task_type'] == 'unknown':
        hint = ('未能判断任务类型：这句话里没找到任务动作。可以说「初步研究这份数据的数据特征」'
                '「用决策树分类，给出准确率」「分成 3 类，看看每类长什么样」「预测房价」「画个散点图」这类带动作的说法；'
                '动作词支持数据概览（数据特征、概况、了解一下、看看数据）、'
                '分类（分类、判别、预测、会不会…）、聚类（聚类、分群、分成几类）、'
                '回归（预测房价、价格、销量这类连续数值）、画图（散点图、直方图、热力图、画个图）。')
        if dataset_id:
            hint += '侧栏数据集已锁定，补上动作词即可直接执行。'
        report('需要补充信息', 1.0, '这句话里没有可执行的任务动作')
        return {**base, 'status': 'need_clarification', 'question': hint}

    # 侧栏勾选「强制使用」时直接用指定数据集，不做候选检索与打分
    dataset_id, meta, candidates, question = _resolve_dataset(parsed, text, dataset_id)
    if question or meta is None:
        if question and question.startswith('数据集不可用'):
            report('需要补充信息', 1.0, question)
        else:
            report('需要补充信息', 1.0, '还没有确定要分析的数据集')
        return {**base, 'status': 'need_clarification', 'candidates': candidates[:5],
                'question': question or '请指明要分析的数据集，可使用内置数据集或先上传 CSV。'}

    # 数据集定下来后：先把连续目标上的通用「预测」对齐成回归，再回填数据集名称到描述里
    parsed = _align_task_with_dataset(parsed, meta)
    base['intent'] = parsed
    base['describe'] = intent_parser.describe({**parsed, 'datasets': [
        {'dataset_id': '', 'terms': [meta['name']]}]})
    report('检索数据集', 0.3, f'使用「{meta["name"]}」（{dataset_id}）')

    plan = selector.build_plan(parsed, meta)
    if not plan['supported']:
        report('当前任务不受支持', 1.0, plan['reasons'][0])
        return {**base, 'status': 'unsupported', 'question': plan['reasons'][0]}

    # full 是「按数据集类型自动规划」的宽泛请求：后续规划补全与结果解释
    # 都按数据集的真实任务类型处理，否则分类指标不会被解释
    effective_task = meta['task_type'] if parsed['task_type'] == 'full' else parsed['task_type']
    plan_intent = {**parsed, 'task_type': effective_task,
                   'full_flow': parsed['task_type'] == 'full'}
    plan['task_type'] = effective_task

    # AI 规划：让大模型在工具目录内编排完整步骤链，规则模板只作兜底。
    # 两道校验都过才采用：结构校验在 llm.plan 内（工具存在、参数合法），
    # 顺序校验在这里（Pipeline.validate），任何一道不过就回退规则编排。
    planner = 'rule'
    # 不区分任务类型：工具目录始终交给大模型，由它决定调用哪几个工具；
    # 模型超时、输出不合法或顺序校验不过时，才回退本地编排（full 回退到完整流程模板）
    if use_llm:
        report('规划流程', 0.35, '大模型正在从工具目录中挑选工具（这是最慢的一步）')
        llm_steps = llm.plan(text, plan_intent, meta, _dataset_profile(dataset_id))
        if llm_steps:
            candidate = [{'tool_id': s['tool_id'], 'params': dict(s['params'])}
                         for s in llm_steps]
            extra = _completion_steps(plan_intent, [s['tool_id'] for s in candidate])
            candidate += [{'tool_id': s['tool_id'], 'params': dict(s['params'])} for s in extra]
            candidate, repairs = _repair_steps(candidate)
            candidate, guards = _guard_steps(candidate, meta.get('target_col'))
            problems = Pipeline(dataset_id, candidate).validate()
            if not problems:
                plan = {'steps': candidate,
                        'reasons': [s['why'] for s in llm_steps if s['why']]
                                   + [s['why'] for s in extra],
                        'supported': True}
                planner = 'llm'
                repairs = repairs + guards
                repair_notes.extend(repairs)
            else:
                notes.append('规划：生成的步骤顺序不合法（' + problems[0] + '），已回退规则模板')
        elif llm.last_error():
            notes.append('规划：' + llm.last_error())
    plan['planner'] = planner
    report('规划流程', 0.5, f"已生成 {len(plan['steps'])} 步流程（来源：{'大模型' if planner == 'llm' else '本地规则'}）")

    pipeline = Pipeline(dataset_id, plan['steps'], note=text)
    result = pipeline.run(save_record=save_record, progress=progress)
    specs = {spec.tool_id: spec.name for spec in [get_spec(s['tool_id']) for s in plan['steps']]}
    report('生成解释', 0.92, '大模型正在基于真实指标撰写说明' if use_llm else '本地模板生成说明')
    explanation = explain(result, meta, plan_intent, plan)
    explainer = 'rule'
    if use_llm and result['status'] == 'success':
        # AI 解释：把真实指标与轨迹交给大模型写说明，写不出就沿用本地模板
        task_label = {'classification': '分类', 'clustering': '聚类', 'regression': '回归',
                      'profile': '数据概览', 'visualize': '可视化'}.get(
            effective_task, effective_task)
        llm_lines = llm.explain(task_label, meta, result['metrics'], result['trace'])
        if llm_lines:
            explanation = llm_lines
            explainer = 'llm'
            if llm.last_error():
                # 只丢掉部分句子：仍用模型说明，但把"哪几句被拦下"标出来
                notes.append('解释：' + llm.last_error())
        elif llm.last_error():
            notes.append('解释：' + llm.last_error())

    # 一句话里点了两个数据集（如「用鸢尾花数据预测房价」）时，选中的是能满足任务动作的那个，
    # 必须在说明里点出来：否则用户以为分析的是自己说的那份数据，看到的指标就成了张冠李戴
    mentioned_ids = [d['dataset_id'] for d in parsed.get('datasets', []) if d.get('dataset_id')]
    if result['status'] == 'success' and len(mentioned_ids) >= 2:
        mentioned_names = []
        for mentioned_id in mentioned_ids:
            hit = dataset_manager.find_dataset(mentioned_id)
            mentioned_names.append(hit['name'] if hit else mentioned_id)
        explanation = [
            f"这句话里提到了不止一个数据集（{'、'.join(mentioned_names)}），本次实际使用的是"
            f"「{meta['name']}」：按句中的任务动作只有它合适，其余数据集不适合这个任务。"
            f"如果本来就想分析另一个，请单独说一次数据集名称。"
        ] + explanation

    report('完成', 1.0, f"执行结束：{'成功' if result['status'] == 'success' else result['status']}，"
                        f"共 {len(result.get('trace', []))} 步")

    return {
        **base,
        'status': result['status'],
        # 顶层带出失败原因，界面错误分支与历史摘要不必再层层翻 result['result']
        'message': result.get('message', ''),
        'dataset': meta,
        'candidates': candidates[:5],
        'plan': plan,
        'plan_desc': selector.describe_plan(plan, specs),
        'trace': result['trace'],
        'metrics': result['metrics'],
        'figures': result['figures'],
        'explanation': explanation,
        'planner': planner,
        'explainer': explainer,
        'llm_error': '；'.join(notes),
        'llm_repairs': '；'.join(repair_notes),
        'run_id': result.get('run_id', ''),
        'result': result,
    }


def _algo_name(trace: list[dict]) -> str:
    """从执行轨迹里找出实际使用的模型名称，供结果解释使用。"""
    for item in trace:
        if item['category'] in ('classify', 'regression'):
            return item['name']
    # 聚类任务没有分类器，按实际用的聚类工具说，不能回退成「分类器」
    for item in trace:
        if item['category'] == 'cluster':
            return f'{item["name"]}（聚类）'
    # 只跑交叉验证时，具体分类器记在指标里，从那里取出来便于解释
    for item in trace:
        if item['tool_id'] == 'T25':
            used = item.get('metrics', {}).get('cv_algorithm')
            return f'{used}（交叉验证）' if used else '交叉验证'
    return '模型'


TREND_WORDS = ('趋势', '走向', '以后', '未来', '后续', '接下来', '走势')


def explain(result: dict, meta: dict, parsed: dict, plan: dict) -> list[str]:
    """按真实指标与预置阈值生成解释，不由模型生成结论。"""
    lines: list[str] = []
    if result['status'] == 'error':
        failed = next((t for t in result['trace'] if t['status'] == 'error'), None)
        step = failed['name'] if failed else '未知步骤'
        lines.append(f'执行在第 {result.get("failed_step", "?")} 步「{step}」中断：{result["message"]}')
        lines.append('建议检查数据字段与步骤顺序，或改用该步骤的替代工具后重试。')
        return lines

    metrics = result['metrics']
    task = parsed['task_type']
    algo = _algo_name(result['trace'])

    if task == 'profile':
        rows = metrics.get('n_rows', 0)
        cols = metrics.get('n_cols', 0)
        lines.append(f'在数据集「{meta["name"]}」上输出 {cols} 列的特征概览：共 {rows} 行样本，'
                     f'数值列 {metrics.get("n_numeric", 0)} 个、文本列 {metrics.get("n_text", 0)} 个，'
                     f'缺失值 {metrics.get("n_missing", 0)} 处。')
        if metrics.get('n_missing'):
            lines.append('有缺失值：建模前先加「缺失值填充 T01」，否则多数模型会直接报错。')
        if metrics.get('n_text'):
            lines.append('有文本列：建模前先加「类别编码 T04」，把文字换成数字。')
        lines.append('看完概览后按数据实况选下一步：要预测类别就做分类，要分组就做聚类，'
                     '只想看形态就加画图；量纲差异大时先做标准化。')
        lines.append('说明：概览只描述当前数据，不下结论；指标与建模结果需要另跑对应工具。')
        return lines

    if task == 'visualize':
        chart = result['trace'][0]['name'] if result['trace'] else '图表'
        lines.append(f'在数据集「{meta["name"]}」上输出 {len(result.get("figures", []))} 张{chart}。')
        lines.append('说明：该任务只做绘图，不涉及建模与指标评估；需要建模请说明分类或聚类。')
        return lines

    lines.append(f'在数据集「{meta["name"]}」上按 {len(plan["steps"])} 步流程完成 {algo} 分析。')

    cv_used = 'cv_accuracy_mean' in metrics
    if cv_used:
        folds = metrics.get('cv_folds', '若干')
        mean = metrics['cv_accuracy_mean']
        std = metrics['cv_accuracy_std']
        lines.append(f'{folds} 折交叉验证：{metrics.get("cv_samples", "全部")} 条样本轮换切分，'
                     f'每折当一次测试集，准确率均值 {mean:.2%}，标准差 {std:.2%}。')
        if std <= 0.03:
            lines.append('各折之间波动很小（标准差不超过 3 个百分点），说明这个准确率是稳定水平，'
                         '不是某一划分碰巧抽到简单样本。')
        elif std <= 0.08:
            lines.append('各折之间有中等波动（标准差 3~8 个百分点），说明指标受具体划分影响明显，'
                         '引用时应当带上区间，而不是只报一个数。')
        else:
            lines.append('各折之间波动很大（标准差超过 8 个百分点），说明样本量偏少或类别难以区分，'
                         '单次划分的数字不足以作为结论。')

    if task == 'classification' and 'accuracy' in metrics:
        acc = metrics['accuracy']
        precision = metrics['precision']
        recall = metrics['recall']
        n_test = metrics.get('n_test', metrics.get('n_samples', 0))
        lines.append(
            f'测试集 {n_test} 条样本，准确率 {acc:.2%}，精确率 {precision:.2%}，召回率 {recall:.2%}，F1 为 {metrics["f1"]:.2%}。')
        if acc >= 0.9:
            lines.append('准确率超过 0.9，说明该类别的特征区分度较好，当前流程可作为基线。')
        elif acc >= 0.75:
            lines.append('准确率处于中等水平，若需提升可增加特征或更换模型，不建议直接下结论。')
        else:
            lines.append('准确率偏低，可能是特征不足、类别重叠或参数不合适，建议先做特征相关性分析。')
        gap = precision - recall
        if gap > 0.05:
            lines.append('精确率明显高于召回率，模型偏保守，可能漏检部分正类样本。')
        elif -gap > 0.05:
            lines.append('召回率高于精确率，误报相对较多，需结合业务判断哪类错误代价更高。')
        if n_test and n_test < 50:
            lines.append(f'测试集仅 {n_test} 条，指标波动较大，宜作为流程验证而非最终评估。')
        if (not parsed.get('standardize') and not parsed.get('normalize')
                and algo in ('K 近邻', '支持向量机', '逻辑回归')):
            lines.append('该模型对特征尺度敏感，本次未做标准化，指标可能偏低于标准化后的结果。')

    if task == 'regression' and 'r2' in metrics:
        r2 = metrics['r2']
        rmse = metrics['rmse']
        mae = metrics['mae']
        n_test = metrics.get('n_test', metrics.get('n_samples', 0))
        lines.append(f'测试集 {n_test} 条样本，决定系数 R² 为 {r2:.4f}，'
                     f'均方根误差 RMSE 为 {rmse:g}，平均绝对误差 MAE 为 {mae:g}。')
        if r2 >= 0.8:
            lines.append('R² 超过 0.8，说明特征能解释目标值的大部分变化，当前流程可作为基线。')
        elif r2 >= 0.5:
            lines.append('R² 处于中等水平，特征与目标确实有关但解释力度有限，'
                         '可尝试增加特征或改用能拟合非线性的模型。')
        else:
            lines.append('R² 偏低，当前特征难以解释目标值的变化，建议先做特征相关性分析再建模。')
        lines.append(f'RMSE 可理解为「预测值平均偏离真实值约 {rmse:g}」，与目标值的量级对比着看更有意义。')
        if n_test and n_test < 50:
            lines.append(f'测试集仅 {n_test} 条，指标波动较大，宜作为流程验证而非最终评估。')

    if task == 'clustering' and 'silhouette' in metrics:
        score = metrics['silhouette']
        clusters = metrics.get('n_clusters', '若干')
        sizes = metrics.get('sizes')
        lines.append(f'聚类得到 {clusters} 个簇，轮廓系数 {score:.3f}。')
        if score >= 0.5:
            lines.append('轮廓系数大于 0.5，簇内紧密度与簇间分离度都较好。')
        elif score >= 0.35:
            lines.append('轮廓系数处于中等水平，簇之间存在一定重叠，可尝试调整簇数或先降维。')
        else:
            lines.append('轮廓系数低于 0.35，当前簇结构较弱，建议改换簇数、改用密度聚类或先做特征筛选。')
        if isinstance(sizes, dict) and sizes:
            smallest = min(sizes.values())
            largest = max(sizes.values())
            if smallest == 0:
                lines.append('存在空簇，簇数可能设置过多。')
            elif largest / max(sum(sizes.values()), 1) > 0.7:
                lines.append('存在占比超过七成的大簇，说明样本在该尺度下区分度不足。')
        if 'explained_variance' in metrics:
            lines.append(f'降维保留的累计方差贡献率为 {metrics["explained_variance"]:.2%}。')

    if result.get('figures'):
        lines.append(f'本次生成 {len(result["figures"])} 张图表，可在结果区查看。')
    if any(word in parsed.get('text', '') for word in TREND_WORDS):
        lines.append('语句里提到趋势/以后，属时间序列预测，当前工具集只做分类、聚类与可视化，'
                     '不会给出未来走势；如需预测需要另接时序模型，这里的结论只描述当前数据。')
    if cv_used:
        lines.append('说明：本次用交叉验证做评估，指标来自多折轮换、未做超参数调优，'
                     '用于判断模型稳定性而非替代人工判断。')
    else:
        lines.append('说明：以上结论基于单次运行与默认参数，未做调参与交叉验证，用于验证流程而非替代人工判断。')
    return lines
