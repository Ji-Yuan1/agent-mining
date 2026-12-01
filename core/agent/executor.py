"""执行编排与结果解释：串联解析、检索、选配与流程执行，用模板生成解释。"""
from __future__ import annotations

import pandas as pd

from .. import dataset_manager
from ..pipeline import Pipeline
from ..tool_registry import get_spec
from . import intent as intent_parser
from . import llm
from . import selector


def _dataset_by_name(text: str) -> str | None:
    """内置词典只认固定名称，这里再按注册表里的数据集名做一次直白匹配（含上传的数据集）。"""
    lowered = (text or '').lower()
    hit, hit_len = None, 0
    for item in dataset_manager.list_datasets():
        name = (item['name'] or '').strip().lower()
        if len(name) >= 2 and name in lowered and len(name) > hit_len:
            hit, hit_len = item['dataset_id'], len(name)
    return hit


def _dataset_profile(dataset_id: str) -> dict:
    """给 AI 规划器的数据集概况：列名、类型、缺失数，保持紧凑以控制请求体积。"""
    try:
        df, _ = dataset_manager.get_dataset(dataset_id)
    except (KeyError, FileNotFoundError, OSError):
        return {}
    return {
        'n_samples': int(len(df)),
        'columns': [{'name': col,
                     'dtype': 'numeric' if pd.api.types.is_numeric_dtype(df[col]) else 'text',
                     'missing': int(df[col].isna().sum())}
                    for col in df.columns],
    }


def run_task(text: str, dataset_id: str | None = None, save_record: bool = True,
             use_llm: bool = False) -> dict:
    """执行一次自然语言任务，返回解析、候选、计划、轨迹与解释。

    use_llm 默认 False：程序化调用与测试一律走本地规则，避免隐式联网与不可复现。
    只有界面勾选「用大模型解析这句话」或脚本显式传 True 时才调用模型；
    调用失败、超时或输出不合法时静默回退规则，并在 parser 字段标明实际来源。
    """
    parsed = None
    parser_name = 'rule'
    if use_llm:
        parsed = llm.parse(text)
        if parsed:
            parser_name = 'llm'
    if not parsed:
        parsed = intent_parser.parse(text)
    base = {'intent': parsed, 'describe': intent_parser.describe(parsed), 'parser': parser_name}

    if parsed['task_type'] == 'unknown':
        hint = ('未能判断任务类型：这句话里没找到任务动作。可以说「用决策树分类，给出准确率」'
                '「分成 3 类，看看每类长什么样」「预测房价」「画个散点图」这类带动作的说法；'
                '动作词支持分类（分类、判别、预测、会不会…）、'
                '聚类（聚类、分群、分成几类）、回归（预测房价、价格、销量这类连续数值）、'
                '画图（散点图、直方图、热力图、画个图）。')
        if dataset_id:
            hint += '侧栏数据集已锁定，补上动作词即可直接执行。'
        return {**base, 'status': 'need_clarification', 'question': hint}

    candidates = selector.score_datasets(parsed)

    if dataset_id is None:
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
        elif 'dataset' in parsed['ambiguous'] or not candidates or candidates[0]['score'] <= 0.5:
            return {**base, 'status': 'need_clarification', 'candidates': candidates[:5],
                    'question': '请指明要分析的数据集，可使用内置数据集或先上传 CSV。'}
        else:
            dataset_id = candidates[0]['dataset_id']

    try:
        _, meta = dataset_manager.get_dataset(dataset_id)
    except (KeyError, FileNotFoundError) as exc:
        return {**base, 'status': 'need_clarification', 'candidates': candidates[:5],
                'question': f'数据集不可用：{exc}'}

    # 数据集定下来后回填到解析结果里，避免「线索：未指定」和「实际使用 xxx」看着矛盾
    base['describe'] = intent_parser.describe({**parsed, 'datasets': [
        {'dataset_id': '', 'terms': [meta['name']]}]})

    plan = selector.build_plan(parsed, meta)
    if not plan['supported']:
        return {**base, 'status': 'unsupported', 'question': plan['reasons'][0]}

    # AI 规划：让大模型在工具目录内编排完整步骤链，规则模板只作兜底。
    # 两道校验都过才采用：结构校验在 llm.plan 内（工具存在、参数合法），
    # 顺序校验在这里（Pipeline.validate），任何一道不过就回退规则编排。
    planner = 'rule'
    if use_llm:
        llm_steps = llm.plan(text, parsed, meta, _dataset_profile(dataset_id))
        if llm_steps:
            candidate = [{'tool_id': s['tool_id'], 'params': dict(s['params'])}
                         for s in llm_steps]
            if not Pipeline(dataset_id, candidate).validate():
                plan = {'steps': candidate,
                        'reasons': [s['why'] for s in llm_steps if s['why']],
                        'supported': True}
                planner = 'llm'
    plan['planner'] = planner

    pipeline = Pipeline(dataset_id, plan['steps'], note=text)
    result = pipeline.run(save_record=save_record)
    specs = {spec.tool_id: spec.name for spec in [get_spec(s['tool_id']) for s in plan['steps']]}
    explanation = explain(result, meta, parsed, plan)
    explainer = 'rule'
    if use_llm and result['status'] == 'success':
        # AI 解释：把真实指标与轨迹交给大模型写说明，写不出就沿用本地模板
        task_label = {'classification': '分类', 'clustering': '聚类',
                      'regression': '回归'}.get(parsed['task_type'], parsed['task_type'])
        llm_lines = llm.explain(task_label, meta, result['metrics'], result['trace'])
        if llm_lines:
            explanation = llm_lines
            explainer = 'llm'

    return {
        **base,
        'status': result['status'],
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
        'run_id': result.get('run_id', ''),
        'result': result,
    }


def _algo_name(trace: list[dict]) -> str:
    for item in trace:
        if item['category'] in ('classify', 'regression'):
            return item['name']
    # 只跑交叉验证时，具体分类器记在指标里，从那里取出来便于解释
    for item in trace:
        if item['tool_id'] == 'T25':
            used = item.get('metrics', {}).get('cv_algorithm')
            return f'{used}（交叉验证）' if used else '交叉验证'
    return '分类器'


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
        if not parsed.get('standardize') and algo in ('K 近邻', '支持向量机', '逻辑回归'):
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
