"""交互界面：数据集管理、手动流程编排与自然语言自动化两条入口。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import dataset_manager
from core.agent import executor, llm
from core.pipeline import Pipeline
from core.tool_registry import get_spec, list_tools

st.set_page_config(page_title='数据挖掘自动化工具', layout='wide')

CATEGORY_LABEL = {'全部': None, '预处理': 'preprocess', '分类': 'classify',
                  '聚类': 'cluster', '评估': 'evaluate', '可视化': 'visualize'}
TASK_LABEL = {'classification': '分类', 'clustering': '聚类', 'regression': '回归'}


def boot() -> None:
    """启动时初始化注册表与内置数据集，只执行一次。"""
    if 'booted' not in st.session_state:
        dataset_manager.ensure_builtin()
        st.session_state['booted'] = True
        st.session_state.setdefault('steps', [])
        st.session_state.setdefault('manual_result', None)
        st.session_state.setdefault('agent_result', None)


def render_figure(path: str) -> None:
    """把图表文件渲染到界面，文件不存在时给出提示而不是静默跳过。"""
    if path and Path(path).exists():
        st.image(path)


def _fmt(value) -> str:
    """指标统一转成字符串，避免混合类型导致表格序列化失败。"""
    if isinstance(value, bool):
        return '是' if value else '否'
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def render_result(result: dict, key: str) -> None:
    """统一渲染运行结果：状态提示、指标表、图表与执行轨迹。"""
    if not result:
        return
    if result['status'] != 'success':
        st.error(result.get('message', '执行失败'))
    metrics = result.get('metrics', {})
    if metrics:
        st.markdown('**指标**')
        rows = [{'指标': k, '数值': _fmt(v)} for k, v in metrics.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    data = result.get('data')
    if isinstance(data, pd.DataFrame) and not data.empty:
        st.markdown('**数据预览**')
        st.dataframe(data.head(10))
    for path in result.get('figures', []):
        render_figure(path)
    trace = result.get('trace')
    if trace:
        st.markdown('**执行轨迹**')
        rows = [
            {'步骤': t['step'], '工具': f"{t['tool_id']} {t['name']}",
             '参数': json.dumps(t['params'], ensure_ascii=False),
             '状态': t['status'], '耗时(秒)': t['seconds'], '说明': t['message']}
            for t in trace
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)


boot()

st.title('基于智能体的数据挖掘自动化工具')
st.caption('自动化逻辑内建：意图解析、数据集检索、工具选配、执行与解释都在本地完成，断网可运行；'
           '勾选「用大模型解析这句话」时才会调用在线接口，失败自动回退本地规则。')

items = dataset_manager.list_datasets()
if not items:
    st.error('没有可用数据集，请检查 data 目录或重新初始化。')
    st.stop()

def label_of(record: dict) -> str:
    """数据集下拉项的显示文本，入库后自动切换时复用同一格式。"""
    return (f"{record['name']}（{TASK_LABEL.get(record['task_type'], record['task_type'])}，"
            f"{record['n_samples']}×{record['n_features']}）")


labels = {label_of(item): item for item in items}

# 入库后的自动切换与提示：必须在 selectbox 实例化之前写入 widget 状态，
# 否则 Streamlit 会抛 "cannot be set after the widget is instantiated"
pending_label = st.session_state.pop('pending_dataset_label', None)
if pending_label and pending_label in labels:
    st.session_state['dataset_label'] = pending_label
flash_message = st.session_state.pop('flash_message', None)

chosen_label = st.sidebar.selectbox('数据集', list(labels.keys()), key='dataset_label')
meta = labels[chosen_label]
dataset_id = meta['dataset_id']

with st.sidebar:
    if flash_message:
        st.success(flash_message)
    st.divider()
    with st.expander('上传 CSV 数据集'):
        upload = st.file_uploader('选择 CSV 文件', type=['csv'])
        if upload is not None:
            preview = None
            try:
                upload.seek(0)
                preview = pd.read_csv(upload, sep=None, engine='python')
            except Exception as exc:
                st.warning(f'预览失败：{exc}')
            if preview is not None:
                target = st.selectbox('目标列', list(preview.columns), index=len(preview.columns) - 1)
                name = st.text_input('数据集名称', value=Path(upload.name).stem)
                st.caption('点「入库」后，这份数据才会出现在上方「数据集」下拉里。')
                if st.button('入库'):
                    upload.seek(0)
                    try:
                        record = dataset_manager.save_dataset(upload.getvalue(), upload.name, name, target)
                    except ValueError as exc:
                        # 同一份数据重复入库时，直接切到库里已有的那条，避免用户以为没成功
                        found = re.search(r'(u_[0-9a-f]+)', str(exc))
                        existing = next((i for i in items if found and i['dataset_id'] == found.group(1)), None)
                        if existing:
                            st.session_state['pending_dataset_label'] = label_of(existing)
                            st.session_state['flash_message'] = (
                                f"库中已有同内容数据「{existing['name']}」，已切换到该数据集")
                            st.rerun()
                        else:
                            st.warning(f'未能入库：{exc}')
                    else:
                        st.session_state['pending_dataset_label'] = label_of(record)
                        st.session_state['flash_message'] = (
                            f"已入库并切换到：{record['name']}（{record['task_type']}）")
                        st.rerun()
    st.divider()
    mode = st.radio('工作模式', ['手动流程', '自然语言'])
    st.caption(f"当前目标列：{meta['target_col']}；来源：{'内置' if meta['source'] == 'builtin' else '上传'}")

df, _ = dataset_manager.get_dataset(dataset_id)

if mode == '手动流程':
    left, right = st.columns([1, 1.2])
    with left:
        st.subheader('选择工具')
        category = st.selectbox('工具类别', list(CATEGORY_LABEL.keys()))
        tools = list_tools(CATEGORY_LABEL[category])
        tool_name = st.selectbox('工具', [f'{t.tool_id} {t.name}' for t in tools] if tools else ['无'])
        if tools:
            spec = next(t for t in tools if f'{t.tool_id} {t.name}' == tool_name)
            st.caption(spec.description)
            params = {}
            for param in spec.params:
                key = f'param_{spec.tool_id}_{param.name}'
                if param.type == 'int':
                    params[param.name] = st.number_input(param.desc or param.name, min_value=int(param.min or 1),
                                                         max_value=int(param.max or 1000),
                                                         value=int(param.default or 1), key=key)
                elif param.type == 'float':
                    params[param.name] = st.number_input(param.desc or param.name, min_value=float(param.min or 0.0),
                                                         max_value=float(param.max or 100.0),
                                                         value=float(param.default or 0.0), key=key)
                elif param.type == 'bool':
                    params[param.name] = st.checkbox(param.desc or param.name, value=bool(param.default), key=key)
                elif param.type == 'choice':
                    default_index = param.choices.index(param.default) if param.default in param.choices else 0
                    params[param.name] = st.selectbox(param.desc or param.name, param.choices,
                                                      index=default_index, key=key)
                elif param.type == 'columns':
                    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                    picked_cols = st.multiselect(param.desc or param.name, numeric,
                                                 default=None, key=key)
                    params[param.name] = picked_cols or None
                else:
                    params[param.name] = st.text_input(
                        param.desc or param.name, value=str(param.default or ''), key=key)
            if st.button('加入步骤'):
                st.session_state['steps'].append({'tool_id': spec.tool_id, 'params': params})
                st.success(f'已加入 {spec.name}')
        st.divider()
        st.subheader('流程文件')
        flow_path = st.text_input('保存路径', value='outputs/flow.json')
        if st.button('保存当前流程'):
            pipe = Pipeline(dataset_id, st.session_state['steps'])
            st.success(f'已保存到 {pipe.save(flow_path)}')
        flow_file = st.file_uploader('加载流程 JSON', type=['json'])
        if flow_file is not None and st.button('加载'):
            data = json.loads(flow_file.getvalue().decode('utf-8'))
            st.session_state['steps'] = data.get('steps', [])
            st.success('已加载流程')

    with right:
        st.subheader('步骤链')
        steps = st.session_state['steps']
        if steps:
            rows = []
            for index, step in enumerate(steps, start=1):
                spec = get_spec(step['tool_id'])
                rows.append({'序号': index, '工具': f'{spec.tool_id} {spec.name}',
                             '参数': json.dumps(step['params'], ensure_ascii=False)})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info('尚未添加步骤。建议顺序：预处理 → 训练测试划分 → 分类/聚类 → 评估 → 可视化。')
        col_a, col_b, col_c = st.columns(3)
        if not steps:
            st.caption('步骤链为空时执行不会有任何输出，请先在左侧把工具「加入步骤」。')
        if col_a.button('删除最后一步', disabled=not steps) and steps:
            steps.pop()
            st.rerun()
        if col_b.button('清空步骤', disabled=not steps):
            st.session_state['steps'] = []
            st.rerun()
        if col_c.button('执行流程', type='primary', disabled=not steps):
            pipe = Pipeline(dataset_id, steps)
            st.session_state['manual_result'] = pipe.run()
        render_result(st.session_state['manual_result'], 'manual')

else:
    st.subheader('用一句话描述任务')
    examples = [
        '对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率',
        '把鸢尾花分成 3 类，看看每一类长什么样',
        '手写数字降成两维再聚类，画出来',
        '乳腺癌数据用决策树分类，给出混淆矩阵',
    ]
    picked = st.selectbox('示例语句', ['（自定义）'] + examples)
    default_text = '' if picked == '（自定义）' else picked
    text = st.text_area('任务描述', value=default_text, height=90)
    force_dataset = st.checkbox('强制使用侧栏选中的数据集', value=False)

    llm_ready = llm.available()
    use_llm = st.checkbox('用大模型解析这句话', value=llm_ready,
                          help='需要配置环境变量 LLM_API_KEY（OpenAI 兼容接口，可改 LLM_BASE_URL 与 LLM_MODEL）。'
                               '不勾选、没 Key 或调用失败时自动使用本地规则解析，断网也能跑。')
    if llm_ready:
        cfg = llm.config()
        st.caption(f"大模型解析已就绪：{cfg['model']} @ {cfg['base_url']}")
    else:
        st.caption('未检测到 LLM_API_KEY，当前只用本地规则解析；配置后勾选上面的选项即可启用。')

    if st.button('执行', type='primary'):
        st.session_state['agent_result'] = executor.run_task(
            text, dataset_id if force_dataset else None, use_llm=use_llm)

    result = st.session_state['agent_result']
    if result:
        st.markdown('**解析结果**')
        st.write(result.get('describe', ''))
        st.caption('解析来源：' + ('大模型（OpenAI 兼容接口）' if result.get('parser') == 'llm'
                                  else '本地规则（词典 + 正则）'))
        if result.get('parser') == 'rule' and use_llm:
            st.caption('本次大模型解析未成功，已自动回退本地规则。')
        if result.get('candidates'):
            st.markdown('**数据集候选与得分**')
            st.dataframe(pd.DataFrame(result['candidates']), hide_index=True)
        if result.get('plan'):
            st.markdown('**选配步骤**')
            st.write(result['plan_desc'])
            st.dataframe(pd.DataFrame([{'理由': r} for r in result['plan']['reasons']]),
                         hide_index=True)
        if result['status'] == 'need_clarification':
            st.warning(result.get('question', '需要补充信息'))
        elif result['status'] == 'unsupported':
            st.info(result.get('question', '当前不支持该任务'))
        else:
            render_result(result['result'], 'agent')
            st.markdown('**结果解释**')
            for line in result.get('explanation', []):
                st.write(f'- {line}')
            if result.get('run_id'):
                st.caption(f'运行记录：outputs/runs/{result["run_id"]}.json')

    st.divider()
    st.caption('提示：本地规则链路不联网，断网可直接演示；勾选大模型解析时才调用在线接口，'
               '接口不可用会自动回退规则，不影响结果可复现。')
