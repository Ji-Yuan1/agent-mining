"""工具注册表：统一契约、参数校验与调用封装。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd


@dataclass
class Param:
    """工具参数声明：界面据此生成控件，调用前据此校验与转换。"""
    name: str
    type: str  # int / float / bool / str / choice / columns
    default: Any = None
    desc: str = ''
    choices: list = field(default_factory=list)
    min: float | None = None
    max: float | None = None
    # columns 参数的候选列范围：numeric 数值列 / text 文本列 / any 全部列，供界面按语义给出候选
    kind: str = 'numeric'


@dataclass
class ToolSpec:
    """工具规格：编号、名称、类别、说明、参数列表与适用任务。"""
    tool_id: str
    name: str
    category: str
    description: str
    params: list[Param] = field(default_factory=list)
    inputs: str = 'dataframe'
    outputs: list[str] = field(default_factory=list)
    task_types: list[str] = field(default_factory=list)
    priority: str = 'P0'


# 全局注册表：工具编号 -> (工具规格, 实现函数)
REGISTRY: dict[str, tuple[ToolSpec, Callable]] = {}


def _ensure_loaded() -> None:
    """首次访问注册表时惰性导入工具模块，保证任何入口都能拿到完整工具集。"""
    if not REGISTRY:
        from . import tools  # noqa: F401  触发各工具模块的注册


def tool(spec: ToolSpec):
    """装饰器：把函数按 ToolSpec 注册进工具表，并保留原始签名。"""
    def wrapper(func: Callable):
        """把工具登记进注册表后原样返回函数，调用方仍可直接调用。"""
        REGISTRY[spec.tool_id] = (spec, func)
        return func

    return wrapper


def result(status: str = 'success', data: Any = None, figure: str | None = None,
           metrics: dict | None = None, message: str = '', state: dict | None = None) -> dict:
    """统一构造工具返回值：状态、数据、图表、指标、状态字典与提示语。"""
    return {
        'status': status,
        'data': data,
        'figure': figure,
        'metrics': metrics or {},
        'message': message,
        'state': state or {},
    }


def list_tools(category: str | None = None) -> list[ToolSpec]:
    """按类别列出已注册工具，类别为空时返回全部。"""
    _ensure_loaded()
    specs = [spec for spec, _ in REGISTRY.values()]
    if category:
        specs = [spec for spec in specs if spec.category == category]
    return sorted(specs, key=lambda s: s.tool_id)


def get_spec(tool_id: str) -> ToolSpec:
    """按工具编号取规格，编号不存在时抛 KeyError。"""
    _ensure_loaded()
    if tool_id not in REGISTRY:
        raise KeyError(f'工具不存在：{tool_id}')
    return REGISTRY[tool_id][0]


_TRUE_WORDS = {'1', 'true', 'yes', 'y', 'on', '是', '对', '真', '开', '启用', '需要'}
_FALSE_WORDS = {'0', 'false', 'no', 'n', 'off', '否', '不', '假', '关', '关闭', '停用', '不需要'}


def _to_bool(name: str, value: Any) -> bool:
    """布尔参数严格解析：字符串 "false"/"否" 必须变 False，不能靠 bool() 一律变 True。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_WORDS:
            return True
        if text in _FALSE_WORDS:
            return False
        raise ValueError(f'参数 {name} 只接受是/否（true/false、是/否、1/0），收到「{value}」')
    raise ValueError(f'参数 {name} 只接受是/否，收到 {type(value).__name__}')


def _cast_value(param: Param, value: Any) -> Any:
    """按 Param.type 转换参数值，并检查可选值与上下限。"""
    if value is None:
        return None
    if param.type == 'int':
        value = int(value)
    elif param.type == 'float':
        value = float(value)
    elif param.type == 'bool':
        value = _to_bool(param.name, value)
    elif param.type == 'str':
        value = str(value)
    elif param.type == 'choice':
        value = str(value)
        if param.choices and value not in param.choices:
            raise ValueError(f'参数 {param.name} 取值应为 {param.choices} 之一')
    elif param.type == 'columns':
        if isinstance(value, pd.Series):
            value = value.tolist()
        if isinstance(value, (list, tuple, set)):
            value = [str(v) for v in value]
        elif isinstance(value, str):
            value = [v.strip() for v in value.split(',') if v.strip()]
    else:
        raise ValueError(f'未知参数类型：{param.type}')
    if param.min is not None and isinstance(value, (int, float)) and value < param.min:
        raise ValueError(f'参数 {param.name} 不得小于 {param.min}')
    if param.max is not None and isinstance(value, (int, float)) and value > param.max:
        raise ValueError(f'参数 {param.name} 不得大于 {param.max}')
    return value


def coerce_params(spec: ToolSpec, params: dict | None) -> dict:
    """按声明校验并转换参数，未声明的参数直接拒绝。"""
    params = params or {}
    allowed = {p.name for p in spec.params}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f'存在未声明参数：{sorted(unknown)}')
    casted: dict = {}
    for param in spec.params:
        raw = params.get(param.name, param.default)
        value = _cast_value(param, raw)
        if value is None and param.default is not None:
            value = param.default
        casted[param.name] = value
    return casted


def _readable_error(exc: Exception) -> str:
    """把常见底层异常翻译成白话；未匹配的保持原文，避免掩盖真实信息。"""
    text = str(exc)
    if 'Unknown label type' in text:
        return ('数据集的目标列是连续数值（如房价、评分），没有类别标签，无法训练分类器；'
                '请改用聚类分组或画图工具，或上传带类别标签的数据')
    if 'Input X contains NaN' in text:
        return ('特征数据里仍有缺失值，模型无法处理 NaN；请把「缺失值填充 T01」'
                '排在「训练测试划分 T05」或模型之前，否则划分后再填不会作用于训练集和测试集')
    if 'Input y contains NaN' in text or 'Input contains NaN' in text:
        return ('目标列（标签）或特征里有空值，训练测试划分与模型都无法处理；'
                '请先执行「缺失值填充 T01」再训练')
    if 'n_neighbors' in text and 'n_samples_fit' in text:
        return ('训练集样本太少，K 近邻的邻居数（n_neighbors）不能超过训练集样本数；'
                '请调小邻居数或增加样本')
    if 'Cannot extract more clusters than samples' in text:
        return '簇数不能超过样本数：把簇数调小，或换样本更多的数据'
    if 'Number of labels is' in text and 'n_samples' in text:
        return '簇数与样本数不匹配，样本太少或簇数太多，请调整簇数'
    if 'could not convert string' in text:
        return ('还有文字没有转成数字：文字在特征列时请先执行「类别编码 T04」；'
                '文字在目标列时说明这是分类数据，应改用分类模型（T07~T12）')
    return text


def invoke(tool_id: str, ctx: dict, params: dict | None = None) -> dict:
    """调用工具：成功与失败返回同一结构，异常转换为可读提示。"""
    _ensure_loaded()
    if tool_id not in REGISTRY:
        return result('error', message=f'工具不存在：{tool_id}')
    spec, func = REGISTRY[tool_id]
    try:
        casted = coerce_params(spec, params)
    except ValueError as exc:
        return result('error', message=f'参数不合法：{exc}')
    try:
        out = func(ctx, **casted)
    except KeyError as exc:
        return result('error', message=f'输入缺少必要数据：{exc}')
    except Exception as exc:  # 工具内部异常统一转可读提示
        return result('error', message=f'{spec.name}执行失败：{_readable_error(exc)}')
    if not isinstance(out, dict):
        return result('error', message=f'{spec.name}返回结构不符合契约')
    merged = result('success', out.get('data'), out.get('figure'), out.get('metrics'),
                    out.get('message', ''), out.get('state'))
    merged['status'] = out.get('status', 'success')
    return merged
