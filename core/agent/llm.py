"""可选的大模型意图解析：调用 OpenAI 兼容接口，把一句话解析成结构化任务。

设计要点：
- 默认不启用；只有配置了 LLM_API_KEY 才尝试调用，任何失败都自动回退到本地规则解析
  （core/agent/intent.py），保证断网或 Key 失效时系统仍可用。
- 只使用标准库 urllib，不新增第三方依赖。
- 返回结构与 intent.parse 完全一致，下游 selector / executor 无需改动。
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..tool_registry import coerce_params, get_spec, list_tools
from .intent import (ALGO_TERMS, CN_NUM, CV_TERMS, NORMALIZE_TERMS, STANDARD_TERMS,
                     _hits, detect_datasets)

DEFAULT_BASE_URL = 'https://api.openai.com/v1'
DEFAULT_MODEL = 'gpt-4o-mini'
# 推理型模型（如 glm-5.x）一句话解析要 15~25 秒，10 秒超时会让每次调用都静默失败。
# 默认 45 秒，可用 LLM_TIMEOUT 覆盖。
DEFAULT_TIMEOUT = 45.0
# 流程规划要把完整工具目录交给模型挑选，耗时明显高于单句解析；默认给 180 秒
DEFAULT_PLAN_TIMEOUT = 180.0
TASKS = {'classification', 'clustering', 'regression', 'visualize', 'profile', 'full', 'unknown'}
CHARTS = {'scatter', 'hist', 'box', 'heatmap', ''}

# 最近一次调用失败的原因，供界面显示；成功时清空
_LAST_ERROR = ''


def last_error() -> str:
    """返回最近一次大模型调用失败的原因（无失败时为空字符串），用于界面回退提示。"""
    return _LAST_ERROR


def _set_error(text: str) -> None:
    """记录最近一次大模型调用失败的原因。"""
    global _LAST_ERROR
    _LAST_ERROR = text


def _load_dotenv() -> None:
    """读取项目根目录 .env（若存在），不覆盖已有环境变量；不依赖 python-dotenv。"""
    path = Path(__file__).resolve().parents[2] / '.env'
    if not path.exists():
        return
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    except OSError:
        return


_load_dotenv()

SYSTEM_PROMPT = """你是一个数据挖掘任务解析器，把用户的中文自然语言需求解析成 JSON。

可选工具只有这些：数据概览（逐列看类型/缺失/取值范围）、分类（决策树/随机森林/朴素贝叶斯/KNN/SVM/逻辑回归）、
聚类（KMeans/DBSCAN/层次聚类）、回归（线性回归/随机森林回归）、降维（PCA）、
可视化（散点图/直方图/箱线图/相关性热力图）、评估（分类指标/混淆矩阵/轮廓系数/回归指标）。

只输出一个 JSON 对象，不要解释、不要 Markdown 代码块。字段如下：
{
  "task_type": "profile|classification|clustering|regression|visualize|unknown",
  "dataset_hint": "用户提到的数据集名称，没有就空字符串",
  "algorithm": "只填一个算法名，例如 决策树 或 KNN 或 KMeans；没有就空字符串",
  "chart": "只填 scatter 或 hist 或 box 或 heatmap 中的一个词；不画图就空字符串",
  "n_clusters": 整数或 null,
  "n_components": 整数或 null,
  "need_metrics": true/false,
  "need_plot": true/false,
  "standardize": true/false,
  "normalize": true/false,
  "fill_missing": true/false,
  "cross_validate": true/false,
  "cv_folds": 整数或 null,
  "reason": "一句话说明你为什么这样判断"
}

判断规则：
1. 用户想预测/判别类别、分好坏、是否会流失/违约/违规，就是 classification；
2. 想分组、找人群、分成几类，就是 clustering；
3. 只想看图（散点、分布、箱线、相关性），就是 visualize，并按图表类型填 chart；
4. 想预测连续数值（血糖、房价、价格、销量、时长），填 regression；
   句子里只有通用「预测」而目标是连续数值时也归 regression；
5. 只想先了解数据（数据特征、概况、描述统计、看看数据长什么样），填 profile，chart 留空；
6. 用户要求一次做完全部/所有能做/尽可能全面，或只说「做常见的处理/常规处理/数据处理」
   而没有指出具体动作时，填 full（系统会按数据集类型自动规划完整流程），不要填 unknown；
7. 完全看不出意图时才填 unknown；
8. 字段值只能填一个具体取值，不要照抄上面用 | 连起来的可选值列表。"""


def config() -> dict:
    """读取环境变量里的接口配置，Key 优先 LLM_API_KEY；超时默认 45 秒。"""
    try:
        timeout = float(os.getenv('LLM_TIMEOUT') or DEFAULT_TIMEOUT)
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    return {
        'api_key': os.getenv('LLM_API_KEY') or os.getenv('OPENAI_API_KEY') or '',
        'base_url': (os.getenv('LLM_BASE_URL') or DEFAULT_BASE_URL).rstrip('/'),
        'model': os.getenv('LLM_MODEL') or DEFAULT_MODEL,
        'timeout': timeout,
    }


def plan_timeout() -> float:
    """流程规划的超时：默认 180 秒，可用 LLM_PLAN_TIMEOUT 覆盖。"""
    try:
        return float(os.getenv('LLM_PLAN_TIMEOUT') or DEFAULT_PLAN_TIMEOUT)
    except ValueError:
        return DEFAULT_PLAN_TIMEOUT


# 智谱 GLM 的思考模式分两类：
# - GLM-5 及之后始终思考，只能调节力度 low/high/max（low 最快）；
# - GLM-4.5~4.9 可以 enabled/disabled。
_THINKING_ALWAYS = re.compile(r'^glm-(?:[5-9](?:[.-]|$))')
_THINKING_SWITCH = re.compile(r'^glm-4\.[5-9]')


def thinking_mode() -> str | None:
    """返回思考模式设置；模型不支持该参数时返回 None。

    GLM-5 始终思考，只能调节 reasoning_effort，默认用最低力度 low 以降低延迟；
    GLM-4.5~4.9 默认关闭思考（LLM_THINKING=enabled 可打开）。
    """
    model = config()['model'].strip().lower()
    raw = (os.getenv('LLM_THINKING') or '').strip().lower()
    if _THINKING_ALWAYS.match(model):
        return raw if raw in ('low', 'high', 'max') else 'low'
    if _THINKING_SWITCH.match(model):
        return raw if raw in ('enabled', 'disabled') else 'disabled'
    return None


def _thinking_fields() -> dict[str, Any]:
    """按模型生成思考相关请求字段。

    GLM-5.3 的规则是 thinking.type 必须为 enabled，强度由 reasoning_effort 控制
    （low/high/max，默认 max）；直接传 disabled 会被接口拒绝。
    """
    mode = thinking_mode()
    if mode in ('low', 'high', 'max'):
        return {'thinking': {'type': 'enabled'}, 'reasoning_effort': mode}
    if mode in ('enabled', 'disabled'):
        return {'thinking': {'type': mode}}
    return {}


def available() -> bool:
    """是否具备调用条件：只要配置了 API Key 就返回 True。"""
    return bool(config()['api_key'])


def _extract_json(content: str) -> dict[str, Any]:
    """从模型输出里抠出 JSON，容忍 ```json 包裹与前后废话。"""
    text = content.strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.startswith('json'):
            text = text[4:]
    start, end = text.find('{'), text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        raise ValueError('模型输出里没有 JSON')
    return json.loads(text[start:end + 1])


def _algo_tool_id(name: str) -> str | None:
    """把模型给出的算法名映射成工具编号，取最长命中词避免歧义。"""
    name = (name or '').strip()
    if not name or name in ('空字符串', '无', 'none', 'None', 'unknown'):
        return None
    lowered = name.lower()
    # 取最长命中词：避免「随机森林回归」被「随机森林」抢先匹配成分类器
    best_id, best_len = None, 0
    for tool_id, terms in ALGO_TERMS.items():
        for term in _hits(lowered, terms):
            if len(term) > best_len:
                best_id, best_len = tool_id, len(term)
    return best_id


def _chart_of(obj: dict[str, Any]) -> str:
    """取图表类型：模型偶尔会把 "scatter|hist|box|heatmap" 整串照抄，
    这里逐个拆词取第一个合法项，取不到就当作没指定，而不是让整次解析作废。"""
    raw = str(obj.get('chart') or '').strip().lower()
    if not raw:
        return ''
    if raw in CHARTS:
        return raw
    for token in re.split(r'[|/,，、\s]+', raw):
        if token in CHARTS and token:
            return token
    return ''


def _to_int(value) -> int | None:
    """把模型返回的整数或中文数字转成 int，非法值返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        text = value.strip()
        return int(text) if text.isdigit() else CN_NUM.get(text)
    return None


def _to_intent(obj: dict[str, Any], text: str) -> dict[str, Any] | None:
    """校验模型输出并转成与规则解析一致的结构，字段非法就返回 None 走回退。"""
    task = str(obj.get('task_type', 'unknown')).strip()
    if task not in TASKS:
        return None
    chart = _chart_of(obj)
    if task == 'visualize' and not chart:
        chart = 'hist'

    hint = str(obj.get('dataset_hint') or '').strip()
    # 模型给的是口语名（如「红酒数据」），不能直接当数据集标识用；
    # 先按内置词典从原句识别数据集，识别不到才把模型给的名字当作待匹配线索。
    datasets = detect_datasets(text)
    if not datasets and hint:
        datasets = [{'dataset_id': '', 'terms': [hint]}]

    tool_id = _algo_tool_id(str(obj.get('algorithm') or ''))
    if tool_id and not _hits(text.lower(), ALGO_TERMS.get(tool_id, [])):
        # 模型有时会"补"一个原句里根本没提的算法；原句找不到任何对应词就丢弃，
        # 否则同一句话会因为模型自由发挥而选到不同分类器，破坏可复现性
        tool_id = None

    # 预处理开关同理：只认原句里真的出现过的词，不让模型凭印象打开
    if not _hits(text.lower(), STANDARD_TERMS):
        obj['standardize'] = False
    if not _hits(text.lower(), NORMALIZE_TERMS):
        obj['normalize'] = False

    n_clusters = _to_int(obj.get('n_clusters'))
    n_components = _to_int(obj.get('n_components'))
    need_metrics = bool(obj.get('need_metrics')) or task in ('classification', 'regression', 'full')

    # 交叉验证：模型没给时用规则兜底，避免"明明说了交叉验证却被漏掉"
    cv_folds = _to_int(obj.get('cv_folds'))
    if cv_folds is None:
        match = re.search(r'([0-9一二两三四五六七八九十]+)\s*折', text)
        if match:
            raw = match.group(1)
            cv_folds = int(raw) if raw.isdigit() else CN_NUM.get(raw)
    cross_validate = bool(obj.get('cross_validate')) or bool(_hits(text.lower(), CV_TERMS))

    ambiguous = []
    if not datasets:
        ambiguous.append('dataset')
    if task == 'unknown':
        ambiguous.append('task')

    return {
        'text': text,
        'task_type': task,
        'chart': chart or None,
        'datasets': datasets,
        'algorithm': tool_id,
        'n_clusters': n_clusters,
        'n_components': n_components,
        'need_metrics': need_metrics,
        'need_plot': bool(obj.get('need_plot')) or task in ('clustering', 'visualize', 'full'),
        'standardize': bool(obj.get('standardize')),
        'normalize': bool(obj.get('normalize')),
        'fill_missing': bool(obj.get('fill_missing')),
        'dimension': bool(obj.get('dimension')) or bool(n_components),
        'cross_validate': cross_validate,
        'cv_folds': cv_folds,
        'ambiguous': ambiguous,
        'source': 'llm',
        'evidence': {
            'dataset_terms': [hint] if hint else [],
            'algorithm_term': str(obj.get('algorithm') or ''),
            'task_terms': {task: ['模型判断']},
            'chart_terms': [chart] if chart else [],
            'metric_terms': ['need_metrics'] if need_metrics else [],
            'plot_terms': ['need_plot'] if obj.get('need_plot') else [],
            'llm_reason': str(obj.get('reason') or ''),
            'llm_model': config()['model'],
        },
    }


def parse(text: str, timeout: float | None = None) -> dict[str, Any] | None:
    """调用大模型做意图解析；未配置、网络失败或输出不合法都返回 None 并记录原因。"""
    cfg = config()
    timeout = cfg['timeout'] if timeout is None else timeout
    if not cfg['api_key']:
        _set_error('未配置 LLM_API_KEY')
        return None
    payload = {
        'model': cfg['model'],
        'temperature': 0,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': f'待解析的句子：{text}'},
        ],
    }
    content = _chat(cfg, payload, timeout)
    if content is None:
        return None
    try:
        parsed = _to_intent(_extract_json(content), text)
    except (ValueError, json.JSONDecodeError, KeyError, TypeError) as exc:
        _set_error(f'模型输出不是合法 JSON（{type(exc).__name__}）')
        return None
    if parsed is None:
        _set_error('模型输出的 task_type 不在枚举范围内')
    return parsed


def _chat(cfg: dict[str, str], payload: dict[str, Any], timeout: float,
          env_hint: str = 'LLM_TIMEOUT') -> str | None:
    """发送一次 OpenAI 兼容对话请求，返回首条回复文本；任何失败返回 None。

    env_hint 用于超时提示里指出该调大哪个环境变量（解析与规划的超时配置不同）。
    """
    # GLM-5 始终思考，按配置下发 thinking + reasoning_effort（默认 low 最快）；
    # 其他厂商不下发这些字段
    payload = {**payload, **_thinking_fields()}
    request = urllib.request.Request(
        url=f"{cfg['base_url']}/chat/completions",
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json',
                 'Authorization': f"Bearer {cfg['api_key']}"},
        method='POST',
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        content = body['choices'][0]['message']['content']
        _set_error('')
        return content
    except urllib.error.HTTPError as exc:
        detail = ''
        try:
            detail = exc.read().decode('utf-8', 'replace').strip().replace('\n', ' ')[:160]
        except Exception:  # 读不到响应体时不强求，保留状态码即可
            pass
        _set_error(f'接口返回 HTTP {exc.code}：{detail or exc.reason}')
        return None
    except TimeoutError:
        _set_error(f'请求超时（{timeout:.0f} 秒）：模型可能较慢，可换更快的模型或调大 {env_hint}')
        return None
    except urllib.error.URLError as exc:
        reason = getattr(exc, 'reason', exc)
        if 'timed out' in str(reason).lower():
            _set_error(f'请求超时（{timeout:.0f} 秒）：模型可能较慢，可换更快的模型或调大 {env_hint}')
        else:
            _set_error(f'网络不可达：{reason}')
        return None
    except (KeyError, IndexError, TypeError):
        _set_error('接口返回结构不符合 OpenAI 兼容格式（缺少 choices[0].message.content）')
        return None
    except (ValueError, json.JSONDecodeError):
        _set_error('接口返回内容不是合法 JSON')
        return None
    except OSError as exc:
        _set_error(f'网络异常：{exc}')
        return None


PLAN_PROMPT = """你是一个数据挖掘流程规划器。根据用户需求、意图解析结果与数据集概况，
从给定的工具目录中挑选工具，编排成按序执行的步骤链。

只输出一个 JSON 对象，不要解释、不要 Markdown 代码块。格式：
{"steps": [{"tool_id": "T05", "params": {}, "why": "一句话说明这步为什么需要"}]}

规划规则：
1. 只能使用工具目录里列出的工具编号与参数名，参数值必须符合声明的类型与可选值；
2. 分类任务：必须包含 T05 划分训练测试集 + 一个分类器（T07~T12）+ T13 分类指标 + T14 混淆矩阵；
   用户明确要求交叉验证时改用 T25（自带建模，不需要 T05），此时不要再加 T05/T13/T14；
3. 回归任务：必须包含 T05 划分训练测试集（stratify 填 false）+ T26 线性回归或 T27 随机森林回归
   + T28 回归指标（MAE/RMSE/R²）+ T29 预测真实对比图；缺了指标或对比图，用户看到的就是"没有结果"；
4. 聚类任务：按需加 T01/T04/T02 后，用 T15/T16/T17 聚类，再接 T18 轮廓系数、T23 聚类结果图；
5. 距离类模型（T07/T11/T12）与聚类前建议加 T02 标准化；
6. 数据概况里缺失值较多时先 T01；含文本特征列时先 T04 类别编码；
7. 用户只想看图时，按要求的图选 T19/T20/T21/T22 中的一个即可；
8. 用户没有要求的预处理不要加；普通任务整条步骤链控制在 2~6 步；
9. 用户只想了解数据（数据特征、概况、描述统计）时，只给 T30 数据概览这一步，不要再加模型；
10. 若意图解析里 full_flow 为 true（用户只说「做常见的处理/全部处理/完整流程」，
    没有点名具体方法）：由你根据用户需求与数据集概况，从工具目录里挑选一套必要且完整的流程，
    不要机械地把所有工具都排进去；至少覆盖数据概览或按需预处理、一个建模工具、对应评估指标，
    需要时再加 1~2 张图；步骤总数最多 8 步。"""


def plan(text: str, intent: dict[str, Any], meta: dict, profile: dict,
         timeout: float | None = None) -> list[dict[str, Any]] | None:
    """让大模型在工具目录内编排完整步骤链；未配置、失败或编排不合法都返回 None。

    这里只做结构校验（工具存在、参数能通过 coerce_params）；步骤顺序的合规性
    由调用方用 Pipeline.validate 复核，两层都通过才采用 AI 的编排。
    """
    cfg = config()
    timeout = plan_timeout() if timeout is None else timeout
    if not cfg['api_key']:
        _set_error('未配置 LLM_API_KEY')
        return None
    catalog = [
        {'tool_id': s.tool_id, 'name': s.name, 'category': s.category,
         'description': s.description,
         'params': [{'name': p.name, 'type': p.type, 'default': p.default,
                     'choices': p.choices, 'min': p.min, 'max': p.max}
                    for p in s.params]}
        for s in list_tools()
    ]
    brief_intent = {k: intent.get(k) for k in
                    ('task_type', 'algorithm', 'chart', 'n_clusters', 'n_components',
                     'standardize', 'normalize', 'fill_missing', 'cross_validate',
                     'cv_folds', 'need_metrics', 'need_plot')}
    brief_intent['full_flow'] = bool(intent.get('full_flow'))
    payload = {
        'model': cfg['model'],
        'temperature': 0,
        'messages': [
            {'role': 'system', 'content': PLAN_PROMPT},
            {'role': 'user', 'content': json.dumps(
                {'用户需求': text, '意图解析': brief_intent,
                 '数据集': {'name': meta.get('name'), 'target_col': meta.get('target_col'),
                           **profile},
                 '工具目录': catalog}, ensure_ascii=False)},
        ],
    }
    content = _chat(cfg, payload, timeout, 'LLM_PLAN_TIMEOUT')
    if content is None:
        return None
    try:
        steps = _extract_json(content).get('steps')
    except (ValueError, json.JSONDecodeError):
        _set_error('规划结果不是合法 JSON')
        return None
    if not isinstance(steps, list) or not (1 <= len(steps) <= 8):
        _set_error('规划结果步骤数不在 1~8 之间')
        return None
    planned: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            return None
        tool_id = str(step.get('tool_id') or '').strip()
        try:
            spec = get_spec(tool_id)
            params = coerce_params(spec, step.get('params') or {})
        except (KeyError, ValueError, TypeError) as exc:
            # 编了不存在的工具或非法参数，整条编排作废走规则兜底，并记录原因
            _set_error(f'规划里出现不可用的工具或非法参数：{tool_id}（{exc}）')
            return None
        planned.append({'tool_id': tool_id, 'params': params,
                        'why': str(step.get('why') or '').strip()})
    return planned


EXPLAIN_PROMPT = """你是一个数据挖掘结果解说员。根据给定的任务信息、真实执行指标与步骤轨迹，
用中文写给非专业用户看的结果说明。

只输出一个 JSON 对象，不要解释、不要 Markdown 代码块。格式：
{"lines": ["说明1", "说明2", ...]}

要求：
1. 3~5 条，每条一句话；先说做了什么，再解释关键数字说明什么，最后给一句稳妥的建议或局限；
2. 只能使用给定指标里真实出现的数字，禁止编造、推算或省略单位；
3. 语气平实，不下绝对结论；不确定的事情用「可能」「建议」表述。"""


_NUM_RE = re.compile(r'-?[0-9]+(?:[.][0-9]+)?')


def _leaf_numbers(value) -> set[float]:
    """把指标里出现过的数字全部摊平：含藏在字符串里的（如 top_features 的 a:0.123）。"""
    found: set[float] = set()
    if isinstance(value, bool):
        return found
    if isinstance(value, (int, float)):
        found.add(float(value))
    elif isinstance(value, str):
        for raw in _NUM_RE.findall(value):
            try:
                found.add(float(raw))
            except ValueError:
                continue
    elif isinstance(value, dict):
        for key, item in value.items():
            found |= _leaf_numbers(key)
            found |= _leaf_numbers(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            found |= _leaf_numbers(item)
    return found


def _grounded_variants(metrics: dict) -> set[float]:
    """真实指标可以合法写出的样子：原值、各种四舍五入、以及换算成百分比后的值。"""
    allowed: set[float] = set()
    for value in _leaf_numbers(metrics):
        for scaled in (value, value * 100):
            allowed.add(round(scaled, 6))
            allowed.add(round(scaled, 2))
            allowed.add(round(scaled, 1))
            allowed.add(round(scaled, 0))
    return allowed


def numbers_grounded(line: str, metrics: dict, structural_max: int = 12) -> bool:
    """这句话里的数字是否都来自真实指标。

    「442 行」「11 列」「准确率 91.11%」这类必须能在指标里找到；「第 2 步」「4 折」这类
    小整数计数属于行文需要，允许 1~structural_max 的裸整数通过。
    """
    allowed = _grounded_variants(metrics)
    for match in _NUM_RE.finditer(line):
        raw = match.group(0)
        try:
            value = float(raw)
        except ValueError:
            continue
        if value in allowed:
            continue
        is_percent = line[match.end():match.end() + 1] == '%'
        is_int = '.' not in raw
        if not is_percent and is_int and 1 <= abs(value) <= structural_max:
            continue
        return False
    return True


def _filter_grounded(lines: list[str], metrics: dict) -> list[str]:
    """丢掉数字与真实指标对不上的句子，返回剩下的；全被丢掉时返回空列表。"""
    kept = [line for line in lines if numbers_grounded(line, metrics)]
    dropped = len(lines) - len(kept)
    if dropped:
        _set_error(f'{dropped} 句说明里的数字与真实指标不符，已丢弃')
    return kept


def explain(task_label: str, meta: dict, metrics: dict, trace: list[dict],
            timeout: float | None = None) -> list[str] | None:
    """让大模型基于真实指标生成结果说明；未配置、失败或输出为空都返回 None。"""
    cfg = config()
    timeout = cfg['timeout'] if timeout is None else timeout
    if not cfg['api_key']:
        _set_error('未配置 LLM_API_KEY')
        return None
    compact_trace = [{'步骤': t.get('step'), '工具': t.get('name'),
                      '参数': t.get('params'), '状态': t.get('status')} for t in trace]
    payload = {
        'model': cfg['model'],
        'temperature': 0,
        'messages': [
            {'role': 'system', 'content': EXPLAIN_PROMPT},
            {'role': 'user', 'content': json.dumps(
                {'任务类型': task_label, '数据集': meta.get('name'),
                 '目标列': meta.get('target_col'), '真实指标': metrics,
                 '步骤轨迹': compact_trace}, ensure_ascii=False)},
        ],
    }
    content = _chat(cfg, payload, timeout)
    if content is None:
        return None
    try:
        lines = _extract_json(content).get('lines')
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(lines, list):
        return None
    cleaned = [str(line).strip() for line in lines if str(line).strip()]
    # 解释是模型写的，但数字必须是本地算出来的：对不上的句子一律丢弃，全丢则回退模板
    kept = _filter_grounded(cleaned, metrics)
    return kept or None
