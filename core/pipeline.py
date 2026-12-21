"""流程编排：步骤栈执行、中间结果传递、流程持久化与运行记录。"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from . import dataset_manager, tools  # noqa: F401  触发工具注册
from .tool_registry import get_spec, invoke

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / 'outputs' / 'runs'

CLASSIFIER_TOOLS = {'T07', 'T08', 'T09', 'T10', 'T11', 'T12'}
REGRESSION_TOOLS = {'T26', 'T27'}
CLUSTER_TOOLS = {'T15', 'T16', 'T17'}
MODEL_TOOLS = CLASSIFIER_TOOLS | REGRESSION_TOOLS
# 这几类工具自身不产出预测/标签，依赖上游步骤写进上下文，顺序错了只能拿到内部键名
NEEDS_CLASSIFIER = {'T13', 'T14', 'T24'}
NEEDS_REGRESSOR = {'T28', 'T29'}
NEEDS_CLUSTER = {'T18', 'T23'}
# 参数名点到具体数据列的工具参数（用于运行前的列名语义校验）
# 注意不含 label_col：那是「聚类标签列的新名字」，不是数据里已有的列
COLUMN_PARAMS = {'x', 'y', 'hue', 'columns', 'group_by', 'column', 'features'}


class Pipeline:
    """线性步骤栈：数据集 -> 预处理 -> 建模 -> 评估 -> 可视化。"""

    def __init__(self, dataset_id: str, steps: list[dict] | None = None, note: str = ''):
        """保存数据集编号、步骤列表与备注；每个步骤形如 {'tool_id', 'params'}。"""
        self.dataset_id = dataset_id
        self.steps = steps or []
        self.note = note

    def add_step(self, tool_id: str, params: dict | None = None) -> 'Pipeline':
        """在步骤链末尾追加一个工具步骤，返回自身便于链式调用。"""
        get_spec(tool_id)
        self.steps.append({'tool_id': tool_id, 'params': params or {}})
        return self

    def remove_step(self, index: int) -> 'Pipeline':
        """删除指定下标的步骤，返回自身便于链式调用。"""
        if 0 <= index < len(self.steps):
            self.steps.pop(index)
        return self

    def validate(self) -> list[str]:
        """前置校验：模型要有训练测试划分，评估与画图类工具要有上游产出的预测或簇标签。

        只校验顺序（不读数据），保证报错在运行前给出，且是中文说明而不是内部键名
        （如 'pred/y_true'、'labels'）。
        """
        problems: list[str] = []
        seen_split = False
        seen_classifier = False
        seen_regressor = False
        seen_cluster = False
        for index, step in enumerate(self.steps, start=1):
            tool_id = step['tool_id']
            if tool_id in MODEL_TOOLS and not seen_split:
                problems.append(f'第 {index} 步为模型，但其前缺少训练测试划分（T05）')
            if tool_id in NEEDS_CLASSIFIER and not seen_classifier:
                problems.append(f'第 {index} 步需要分类模型的预测结果，但其前没有分类模型（T07~T12）')
            if tool_id in NEEDS_REGRESSOR and not seen_regressor:
                problems.append(f'第 {index} 步需要回归模型的预测值，但其前没有回归模型（T26/T27）')
            if tool_id in NEEDS_CLUSTER and not seen_cluster:
                problems.append(f'第 {index} 步需要聚类标签，但其前没有聚类步骤（T15~T17）')
            if tool_id == 'T05':
                seen_split = True
            if tool_id in CLASSIFIER_TOOLS:
                seen_classifier = True
            if tool_id in REGRESSION_TOOLS:
                seen_regressor = True
            if tool_id in CLUSTER_TOOLS:
                seen_cluster = True
        return problems

    def validate_columns(self, columns) -> list[str]:
        """语义校验：参数里点到不存在的列时，在运行前给出中文提示与可用列。

        顺序校验只能发现「评估排在建型前」这类结构错误；写成「画散点图但列名打错」
        这类语义错误，以前要等工具跑起来才报，晚一步才知道。
        """
        known = [str(col) for col in columns]
        known_set = set(known)
        problems: list[str] = []
        for index, step in enumerate(self.steps, start=1):
            spec = get_spec(step['tool_id'])
            params = step.get('params') or {}
            for param in spec.params:
                if param.name not in COLUMN_PARAMS:
                    continue
                value = params.get(param.name)
                if value in (None, '', []):
                    continue
                names = value if isinstance(value, (list, tuple, set)) else [value]
                missing = [str(n) for n in names if str(n) not in known_set]
                if missing:
                    preview = '、'.join(known[:8]) + ('…' if len(known) > 8 else '')
                    problems.append(f'第 {index} 步「{spec.name}」的参数「{param.name}」'
                                    f'引用了数据里没有的列：{"、".join(missing)}；可用列：{preview}')
        return problems

    def to_dict(self) -> dict:
        """把当前步骤链序列化为可存盘的结构。"""
        return {'version': 1, 'dataset_id': self.dataset_id, 'steps': self.steps, 'note': self.note}

    def save(self, path: str | Path) -> str:
        """把步骤链写入 JSON 文件并返回路径，用于复现同一流程。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')
        return str(target)

    @classmethod
    def load(cls, path: str | Path) -> 'Pipeline':
        """从 JSON 文件恢复步骤链，构造新的 Pipeline 实例。"""
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(data['dataset_id'], data.get('steps', []), data.get('note', ''))

    def run(self, save_record: bool = True, progress=None) -> dict:
        """按步骤链依次调用工具，汇总指标、图表与执行轨迹，并按需落运行记录。

        progress 为可选的进度回调 progress(阶段, 进度比例, 说明)，
        用于界面展示「执行到第几步」，不影响命令行与测试调用。
        """
        if not self.steps:
            return {'status': 'error', 'message': '步骤链为空：请先加入至少一个工具步骤再执行',
                    'trace': [], 'metrics': {}, 'figures': []}
        problems = self.validate()
        if problems:
            return {'status': 'error', 'message': '；'.join(problems), 'trace': [], 'metrics': {}, 'figures': []}

        try:
            df, meta = dataset_manager.get_dataset(self.dataset_id)
        except (KeyError, FileNotFoundError) as exc:
            # 数据集被删、文件被移走时（典型场景：加载几天前保存的流程 JSON）要给出可读提示，
            # 而不是让 KeyError 冒到界面上变成异常堆栈
            return {'status': 'error', 'message': f'数据集不可用：{exc}', 'trace': [], 'metrics': {},
                    'figures': []}
        column_problems = self.validate_columns(df.columns)
        if column_problems:
            return {'status': 'error', 'message': '；'.join(column_problems),
                    'trace': [], 'metrics': {}, 'figures': []}
        # 步骤间共享上下文：data/target/task_type 由数据集初始化，后续步骤把 train/test、pred/labels 等写进来
        ctx = {'data': df, 'target': meta['target_col'], 'task_type': meta.get('task_type')}
        trace: list[dict] = []
        figures: list[str] = []
        metrics: dict = {}
        total = len(self.steps)

        for index, step in enumerate(self.steps, start=1):
            spec = get_spec(step['tool_id'])
            if progress:
                progress('运行工具', 0.5 + 0.4 * (index - 1) / total,
                         f'第 {index}/{total} 步：{spec.name}（{spec.tool_id}）')
            started = time.perf_counter()
            out = invoke(step['tool_id'], ctx, step.get('params'))
            elapsed = round(time.perf_counter() - started, 3)
            record = {
                'step': index,
                'tool_id': spec.tool_id,
                'name': spec.name,
                'category': spec.category,
                'params': step.get('params', {}),
                'status': out['status'],
                'message': out['message'],
                'metrics': out['metrics'],
                'figure': out['figure'],
                'seconds': elapsed,
            }
            trace.append(record)
            if out['status'] == 'error':
                return {'status': 'error', 'message': f'第 {index} 步失败：{out["message"]}',
                        'trace': trace, 'metrics': metrics, 'figures': figures,
                        'dataset': meta, 'failed_step': index}
            metrics.update(out['metrics'])
            if out['figure']:
                figures.append(out['figure'])
            # 预处理会产出新的 data 并替换上下文；聚类把带簇标签的数据写回 data；其余状态统一合并
            if spec.category == 'preprocess' and out['data'] is not None:
                ctx['data'] = out['data']
            elif spec.category == 'cluster':
                ctx['data'] = out['state'].get('data', ctx['data'])
            ctx.update(out['state'])

        state = ctx
        summary = {
            'status': 'success',
            'trace': trace,
            'metrics': metrics,
            'figures': figures,
            'dataset': meta,
            'target': meta['target_col'],
            'n_steps': len(self.steps),
            'warnings': self._order_warnings(trace) + _score_warnings(metrics),
            'labels': state.get('labels'),
            'pred': state.get('pred'),
            'y_true': state.get('y_true'),
            'data': state.get('data'),
            'specs': {spec.tool_id: spec.name for spec in [get_spec(s['tool_id']) for s in self.steps]},
        }
        if save_record:
            summary['run_id'] = self._write_record(summary)
        return summary

    def _order_warnings(self, trace: list[dict]) -> list[str]:
        """顺序提醒：区分「本来就不该在划分之后做的步骤」与「在划分之前算泄漏的步骤」。

        - 缺失填充/类别编码放在划分之后：只作用于全量数据，训练/测试集仍是原始值，
          指标等同于没处理，必须提示；
        - 标准化/归一化放在划分之前：参数用到了测试集数据（数据泄漏），指标会虚高，
          也必须提示；
        - 标准化/归一化放在划分之后是正确做法（已在训练集上拟合），不再提示。
        """
        split_step = next((t['step'] for t in trace if t['tool_id'] == 'T05'), None)
        warnings: list[str] = []
        split_aware = {'T02', 'T03'}
        if split_step:
            late = [t for t in trace if t['step'] > split_step
                    and t['category'] == 'preprocess' and t['tool_id'] not in split_aware]
            if late:
                names = '、'.join(f'第 {t["step"]} 步 {t["name"]}' for t in late)
                warnings.append(f'第 {split_step} 步已划分训练集与测试集，其后的预处理（{names}）只作用于完整数据，'
                                '训练与测试仍使用划分时的原始值，指标等同于未处理；建议把预处理放在划分之前重新排一次')
            leaky = [t for t in trace if t['step'] < split_step and t['tool_id'] in split_aware]
            if leaky:
                names = '、'.join(f'第 {t["step"]} 步 {t["name"]}' for t in leaky)
                warnings.append(f'{names}排在「训练测试划分」之前，参数用到了测试集数据（数据泄漏），指标会偏高；'
                                f'建议挪到第 {split_step} 步之后，工具会自动只用训练集拟合参数')
            late_cluster = [t for t in trace if t['step'] > split_step and t['category'] == 'cluster']
            if late_cluster:
                names = '、'.join(f'第 {t["step"]} 步 {t["name"]}' for t in late_cluster)
                warnings.append(f'第 {split_step} 步已划分训练集与测试集，其后的聚类（{names}）会使用包含测试集在内的'
                                '全部样本；如果目的是评估聚类效果，可把划分删掉，避免误解指标含义')
            return warnings
        # 没有训练测试划分但有交叉验证：标准化若排在交叉验证之前，参数会用到每一折的
        # 测试部分（轻度泄漏）；正确做法是让交叉验证自己在每一折内部标准化
        cv_steps = [t for t in trace if t['tool_id'] == 'T25']
        if cv_steps:
            first_cv = cv_steps[0]['step']
            leaky = [t for t in trace if t['step'] < first_cv and t['tool_id'] in split_aware]
            if leaky:
                names = '、'.join(f'第 {t["step"]} 步 {t["name"]}' for t in leaky)
                warnings.append(f'{names}排在「交叉验证」之前，标准化参数用到了每一折的测试部分（数据泄漏），'
                                '指标会偏高；建议把这一步删掉，改用交叉验证工具自带的「每一折内部标准化」')
        return warnings

    def _write_record(self, summary: dict) -> str:
        """把本次运行摘要写入 outputs/runs，返回运行编号。"""
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')[:-3]
        record = {
            'run_id': run_id,
            'created_at': datetime.now().isoformat(timespec='seconds'),
            'dataset': summary['dataset']['name'],
            'dataset_id': self.dataset_id,
            'steps': [{'tool_id': t['tool_id'], 'name': t['name'], 'params': t['params']} for t in summary['trace']],
            'metrics': summary['metrics'],
            'figures': summary['figures'],
        }
        path = RUN_DIR / f'{run_id}.json'
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        return run_id


def _score_warnings(metrics: dict) -> list[str]:
    """指标可信度提醒：准确率贴着多数类基线、或训练集远好于测试集时，替用户说出来。

    这类情况程序不会报错，但结论很容易被误读，是"数字都对、结论错"的典型来源。
    """
    warnings: list[str] = []
    acc = metrics.get('accuracy')
    base = metrics.get('baseline_accuracy')
    if isinstance(acc, (int, float)) and isinstance(base, (int, float)) and base >= 0.6:
        if acc - base <= 0.02:
            warnings.append(
                f'准确率 {acc:.2%} 与"全部判成多数类"的基线 {base:.2%} 几乎相同，'
                '模型很可能只学会了猜多数类；请看精确率、召回率与 F1，或先处理类别不平衡')
    cv_acc = metrics.get('cv_accuracy_mean')
    cv_base = metrics.get('cv_baseline_accuracy')
    if isinstance(cv_acc, (int, float)) and isinstance(cv_base, (int, float)) and cv_base >= 0.6:
        if cv_acc - cv_base <= 0.02:
            warnings.append(
                f'交叉验证准确率 {cv_acc:.2%} 与多数类基线 {cv_base:.2%} 几乎相同，'
                '模型没有真正学到区分能力；重点看 F1 与召回率')
    train_acc = metrics.get('train_accuracy')
    test_acc = metrics.get('accuracy')
    if isinstance(train_acc, (int, float)) and isinstance(test_acc, (int, float)):
        if train_acc - test_acc >= 0.15:
            warnings.append(
                f'训练集准确率 {train_acc:.2%} 明显高于测试集 {test_acc:.2%}'
                f'（差 {train_acc - test_acc:.2%}），说明模型对训练数据过度记忆（过拟合），'
                '建议减少树深/树数量，或增加样本')
    dropped = metrics.get('cv_rows_dropped')
    if isinstance(dropped, int) and dropped > 0:
        warnings.append(
            f'交叉验证实际只用了 {metrics.get("cv_samples")} 条样本，'
            f'另有 {dropped} 条因缺失值被丢弃；若想用满全部样本，先做「缺失值填充 T01」')
    return warnings
