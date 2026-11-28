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
from core.agent import executor, llm, selector
from core.pipeline import Pipeline
from core.tool_registry import get_spec, list_tools

st.set_page_config(page_title='数据挖掘自动化工具', layout='wide')

CATEGORY_OPTIONS = {'全部工具': None, '① 准备数据（清洗与转换）': 'preprocess', '② 训练分类模型': 'classify',
                    '③ 聚类分组': 'cluster', '④ 评估效果': 'evaluate', '⑤ 画图看数据': 'visualize'}
TASK_LABEL = {'classification': '分类', 'clustering': '聚类', 'regression': '回归'}

# UI 层白话字典：只影响显示，不改变提交给核心层的任何取值
CHOICE_LABELS = {
    'mean': '均值 mean（平均数，最常用）', 'median': '中位数 median（受极端值影响小）',
    'mode': '众数 mode（出现次数最多的值）', 'constant': '固定常数 constant（自己指定一个数）',
    'label': '标签编码 label（文字→编号）', 'onehot': '独热编码 onehot（每个类别一列 0/1）',
    'train': '训练集 train', 'test': '测试集 test',
    'classification': '分类', 'clustering': '聚类', 'regression': '回归',
    'gini': '基尼 gini（默认，更快）', 'entropy': '信息熵 entropy',
    'macro': '宏平均 macro（各类别一视同仁，推荐）', 'weighted': '加权平均 weighted（按类别样本量加权）',
    'micro': '微平均 micro（合并所有预测统计）', 'matrix': '数值矩阵 matrix', 'figure': '图片 figure',
    'minkowski': '闵可夫斯基 minkowski（默认）', 'euclidean': '欧氏距离 euclidean（直线距离）',
    'manhattan': '曼哈顿距离 manhattan（街区距离）',
    'rbf': '径向基 rbf（默认，适用面广）', 'linear': '线性 linear', 'poly': '多项式 poly',
    'ward': 'ward（方差最小化，默认）', 'complete': 'complete（最长距离）', 'average': 'average（平均距离）',
    'pearson': '皮尔逊 pearson（线性相关）', 'spearman': '斯皮尔曼 spearman（单调相关）',
}
METRIC_LABELS = {
    'accuracy': '准确率 accuracy（预测对的比例）', 'precision': '精确率 precision（报"是"里真是"是"的比例）',
    'recall': '召回率 recall（真是"是"被找出来的比例）', 'f1': 'F1 分数（精确率与召回率的综合）',
    'train_rows': '训练集行数', 'test_rows': '测试集行数', 'n_train': '训练集样本数', 'n_test': '测试集样本数',
    'stratified': '分层划分（保持类别比例）', 'algorithm': '使用算法', 'n_samples': '样本数',
    'n_features': '特征列数', 'n_clusters': '簇数量', 'silhouette': '轮廓系数（-1~1，越大分组越清晰）',
    'components': '降维后维度', 'explained_variance': '累计方差保留率', 'sizes': '各簇样本数',
    'classes': '类别列表', 'normalized': '是否按比例归一',
    'filled': '填充的缺失值个数', 'columns': '参与处理的列数', 'tree_depth': '决策树深度',
    'top_features': '重要特征（前 5）', 'noise': '噪声点个数', 'eps': '邻域半径 eps',
    'min_samples': '核心点最小样本数', 'random_state': '随机种子', 'bins': '分箱数',
    'column': '绘制列', 'group_by': '分组列', 'x': '横轴列', 'y': '纵轴列', 'hue': '着色列',
    'features': '参与计算的列数', 'method': '方法／距离度量', 'clusters': '图中簇数量',
}
TOOL_PLAIN = {
    'T01': '数据里有空白格子（缺失值）时先补上，否则很多模型会直接报错。',
    'T02': '把各列拉到同一量级，避免"数值大的列说了算"；K近邻、SVM、聚类前建议做。',
    'T03': '把数值压缩到 0~1 区间，适合对数值范围敏感的场景。',
    'T04': '把文字类型的列（如"男/女"）转换成数字，模型才能读懂。',
    'T05': '把数据分成两份：一份用来训练模型，一份留着"考试"检验效果。',
    'T06': '特征列太多时合并成少数几列，方便分析和画图。',
    'T07': '看新样本周围最近的 K 个邻居投票决定类别，直观但数据量大时慢。',
    'T08': '基于概率的经典分类器，训练快，小数据也能用。',
    'T09': '像流程图一样做一连串判断，规则直观可解释。',
    'T10': '多棵决策树投票表决，比单棵树更稳更准，不容易过拟合。',
    'T11': '寻找不同类别之间最宽的"分界线"，适合中小数据。',
    'T12': '经典的线性分类器，直接输出属于某类的概率。',
    'T13': '算出准确率、精确率、召回率、F1，回答"模型到底好不好"。',
    'T14': '用表格展示哪些类分对了、哪些类被误判成了什么。',
    'T15': '自动把样本分成 K 组，组内相似、组间不同，最常用的聚类方法。',
    'T16': '按密度找组，能发现任意形状的组并自动识别离群点。',
    'T17': '一层层合并或拆分样本，形成树状的分组结构。',
    'T18': '给聚类效果打分（-1~1），越接近 1 说明组内紧凑、组间分离。',
    'T19': '看一个数值列的分布形态，比如成绩集中在哪个分数段。',
    'T20': '看中位数、四分位与异常值，一眼发现离谱的数据点。',
    'T21': '看两个数值列之间有没有关系（正相关/负相关/无关）。',
    'T22': '一张图看所有数值列两两之间的相关程度，颜色越深关系越强。',
    'T23': '把聚类分组结果画成散点图，直观查看每一组。',
    'T24': '把混淆矩阵画成图，颜色越深代表该组合的样本越多。',
}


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
    """统一渲染运行结果：状态提示、指标表、图表与执行轨迹，并提供结果下载。"""
    if not result:
        return
    if result['status'] != 'success':
        st.error(result.get('message', '执行失败'))
    for warning in result.get('warnings') or []:
        st.warning(warning)
    metrics = result.get('metrics', {})
    if metrics:
        st.markdown('**指标**')
        rows = [{'指标': METRIC_LABELS.get(k, k), '数值': _fmt(v)} for k, v in metrics.items()]
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True)
        st.caption('怎么看：准确率/精确率/召回率/F1 越高越好，四个都要一起看；'
                   '聚类任务看轮廓系数，越接近 1 分组越清晰。')
        st.download_button('下载指标 CSV', frame.to_csv(index=False).encode('utf-8-sig'),
                           file_name='指标.csv', mime='text/csv', key=f'{key}_metrics_csv')
    data = result.get('data')
    if isinstance(data, pd.DataFrame) and not data.empty:
        st.markdown('**数据预览**')
        st.dataframe(data.head(10))
        st.download_button('下载数据预览 CSV', data.to_csv(index=False).encode('utf-8-sig'),
                           file_name='数据预览.csv', mime='text/csv', key=f'{key}_data_csv')
    for index, path in enumerate(result.get('figures', [])):
        render_figure(path)
        if path and Path(path).exists():
            st.download_button(f'下载图 {index + 1}', Path(path).read_bytes(),
                               file_name=Path(path).name, mime='image/png',
                               key=f'{key}_fig_{index}')
    trace = result.get('trace')
    if trace:
        st.markdown('**执行轨迹**')
        rows = [
            {'步骤': t['step'], '工具': f"{t['tool_id']} {t['name']}",
             '参数': json.dumps(t['params'], ensure_ascii=False),
             '状态': t['status'], '耗时(秒)': t['seconds'], '说明': t['message']}
            for t in trace
        ]
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True)
        st.download_button('下载执行轨迹 CSV', frame.to_csv(index=False).encode('utf-8-sig'),
                           file_name='执行轨迹.csv', mime='text/csv', key=f'{key}_trace_csv')
    run_id = result.get('run_id')
    if run_id:
        record = Path(__file__).resolve().parent / 'outputs' / 'runs' / f'{run_id}.json'
        if record.exists():
            st.download_button('下载运行记录 JSON', record.read_bytes(),
                               file_name=f'{run_id}.json', mime='application/json',
                               key=f'{key}_run_json')


boot()

st.title('基于智能体的数据挖掘自动化工具')
st.caption('自动化逻辑内建：意图解析、数据集检索、工具选配、执行与解释都在本地完成，断网可运行；'
           '勾选「用大模型解析这句话」时才会调用在线接口，失败自动回退本地规则。')
st.info('🚀 **三步上手**：① 在左侧选一个数据集 → ② 选工作模式：不熟悉数据挖掘就用「自然语言」，'
        '说一句话自动完成全部流程；熟悉后可用「手动流程」自己编排每个工具 → ③ 点执行，在下方结果区看指标与图表。'
        '手动模式下不知道怎么选工具时，点右侧「一键填入推荐流程」即可自动生成完整步骤。')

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
if st.session_state.pop('reset_dataset_label', False):
    # 删除数据集后旧的下拉值已失效，必须在 selectbox 实例化之前清掉
    st.session_state.pop('dataset_label', None)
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
    with st.expander('管理数据集'):
        uploads = [item for item in items if item['source'] == 'upload']
        st.caption(f'内置数据集 {len(items) - len(uploads)} 份（只读，不可删除），上传数据集 {len(uploads)} 份。')
        if not uploads:
            st.caption('还没有上传的数据集。上传并入库后可以在这里重命名或删除。')
        else:
            pick = st.selectbox('选择上传数据集', [label_of(item) for item in uploads], key='manage_pick')
            record = next(item for item in uploads if label_of(item) == pick)
            new_name = st.text_input('重命名为', value=record['name'],
                                     key=f"rename_{record['dataset_id']}")
            col_r, col_d = st.columns(2)
            if col_r.button('重命名'):
                try:
                    dataset_manager.rename_dataset(record['dataset_id'], new_name)
                except (KeyError, ValueError) as exc:
                    st.warning(f'重命名失败：{exc}')
                else:
                    updated = {**record, 'name': new_name.strip()}
                    st.session_state['pending_dataset_label'] = label_of(updated)
                    st.session_state['flash_message'] = f'已重命名为：{new_name.strip()}'
                    st.session_state['manual_result'] = None
                    st.session_state['agent_result'] = None
                    st.rerun()
            confirm = st.checkbox('我确认删除这份数据（连同对应 CSV 文件）',
                                  key=f"confirm_del_{record['dataset_id']}")
            if col_d.button('删除', disabled=not confirm):
                if dataset_manager.delete_dataset(record['dataset_id']):
                    st.session_state['reset_dataset_label'] = True
                    st.session_state['manual_result'] = None
                    st.session_state['agent_result'] = None
                    st.session_state['flash_message'] = f"已删除：{record['name']}"
                    st.rerun()
    st.divider()
    mode = st.radio('工作模式', ['手动流程', '自然语言'], help='新手推荐「自然语言」：说一句话自动完成；'
                                                             '「手动流程」可以自己挑选和编排每个工具。')
    st.caption(f"当前目标列：{meta['target_col']}；来源：{'内置' if meta['source'] == 'builtin' else '上传'}")

df, _ = dataset_manager.get_dataset(dataset_id)

if mode == '手动流程':
    left, right = st.columns([1, 1.2])
    with left:
        st.subheader('选择工具')
        st.caption('顺序建议：先「① 准备数据」→ 再「② 训练模型」或「③ 聚类」→ 接着「④ 评估」→ 最后「⑤ 画图」。'
                   '不知道怎么选？直接点右侧「一键填入推荐流程」。')
        category = st.selectbox('工具类别（按流程顺序排列）', list(CATEGORY_OPTIONS.keys()))
        tools = list_tools(CATEGORY_OPTIONS[category])
        tool_name = st.selectbox('具体工具', [f'{t.tool_id} {t.name}' for t in tools] if tools else ['无'],
                                 help='选中工具后，下方有白话说明与参数；选好点「加入步骤」加到右侧步骤链。')
        if tools:
            spec = next(t for t in tools if f'{t.tool_id} {t.name}' == tool_name)
            st.caption(f'**工具说明**：{spec.description}')
            if spec.tool_id in TOOL_PLAIN:
                st.caption(f'**什么时候用**：{TOOL_PLAIN[spec.tool_id]}')
            params = {}
            for param in spec.params:
                key = f'param_{spec.tool_id}_{param.name}'
                param_help = f'对应参数名 `{param.name}`（英文）· 默认值 {param.default}'
                if param.type == 'int':
                    params[param.name] = st.number_input(param.desc or param.name, min_value=int(param.min or 1),
                                                         max_value=int(param.max or 1000),
                                                         value=int(param.default or 1), key=key, help=param_help)
                elif param.type == 'float':
                    params[param.name] = st.number_input(param.desc or param.name, min_value=float(param.min or 0.0),
                                                         max_value=float(param.max or 100.0),
                                                         value=float(param.default or 0.0), key=key, help=param_help)
                elif param.type == 'bool':
                    params[param.name] = st.checkbox(param.desc or param.name, value=bool(param.default),
                                                     key=key, help=param_help)
                elif param.type == 'choice':
                    default_index = param.choices.index(param.default) if param.default in param.choices else 0
                    params[param.name] = st.selectbox(param.desc or param.name, param.choices,
                                                      index=default_index, key=key,
                                                      format_func=lambda v: CHOICE_LABELS.get(v, v),
                                                      help=param_help)
                elif param.type == 'columns':
                    target = meta['target_col']
                    numeric = [c for c in df.columns
                               if c != target and pd.api.types.is_numeric_dtype(df[c])]
                    text = [c for c in df.columns
                            if c != target and not pd.api.types.is_numeric_dtype(df[c])]
                    if getattr(param, 'kind', 'numeric') == 'text':
                        candidates, kind_hint = text, '文本列'
                    elif getattr(param, 'kind', 'numeric') == 'any':
                        candidates, kind_hint = numeric + text, '全部列'
                    else:
                        candidates, kind_hint = numeric, '数值列'
                    if not candidates:
                        st.caption(f'当前数据集没有可选的{kind_hint}（已排除目标列 {target}），留空即按默认处理。')
                    picked_cols = st.multiselect(
                        param.desc or param.name, candidates, default=None, key=key,
                        help=f'候选为{kind_hint}；留空表示按工具默认规则自动选择。')
                    params[param.name] = picked_cols or None
                else:
                    params[param.name] = st.text_input(
                        param.desc or param.name, value=str(param.default or ''), key=key, help=param_help)
            if st.button('加入步骤'):
                st.session_state['steps'].append({'tool_id': spec.tool_id, 'params': params})
                st.success(f'已加入 {spec.name}（{spec.tool_id}）')
        st.divider()
        st.subheader('流程文件')
        flow_path = st.text_input('保存路径', value='outputs/flow.json')
        if st.button('保存当前流程'):
            pipe = Pipeline(dataset_id, st.session_state['steps'])
            st.success(f'已保存到 {pipe.save(flow_path)}')
        current_flow = json.dumps(Pipeline(dataset_id, st.session_state['steps']).to_dict(),
                                  ensure_ascii=False, indent=2).encode('utf-8')
        st.download_button('下载当前流程 JSON', current_flow, file_name='flow.json',
                           mime='application/json', disabled=not st.session_state['steps'])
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
                             '这一步做什么': TOOL_PLAIN.get(spec.tool_id, ''),
                             '参数': json.dumps(step['params'], ensure_ascii=False)})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info('步骤链为空。不知道从哪开始？点下方「一键填入推荐流程」，'
                    '系统会按当前数据集自动生成"准备数据 → 训练模型 → 评估"的完整步骤；'
                    '也可以在左侧逐个挑选工具「加入步骤」。')
        col_rec, col_a, col_b, col_c = st.columns(4)
        if col_rec.button('一键填入推荐流程', help='按当前数据集的任务类型，自动生成完整推荐步骤链'):
            intent = {'task_type': meta['task_type'], 'algorithm': None, 'datasets': [],
                      'n_clusters': None, 'n_components': None, 'chart': None}
            plan = selector.build_plan(intent, meta)
            if plan['supported']:
                st.session_state['steps'] = [{'tool_id': s['tool_id'], 'params': dict(s['params'])}
                                             for s in plan['steps']]
                st.session_state['plan_reasons'] = plan['reasons']
                st.session_state['manual_result'] = None
                st.rerun()
            else:
                st.session_state['plan_reasons'] = plan['reasons']
                st.warning(plan['reasons'][0] + '。可以改用聚类或画图工具分析这份数据。')
        if col_a.button('删除最后一步', disabled=not steps) and steps:
            steps.pop()
            st.rerun()
        if steps:
            step_labels = [f'第 {index} 步：{get_spec(step["tool_id"]).name}'
                           for index, step in enumerate(steps, start=1)]
            col_pick, col_rm = st.columns([1.6, 1])
            picked_step = col_pick.selectbox('删除指定的第几步', step_labels, key='step_to_remove')
            if col_rm.button('删除选中步骤'):
                st.session_state['steps'].pop(step_labels.index(picked_step))
                st.rerun()
        if col_b.button('清空步骤', disabled=not steps):
            st.session_state['steps'] = []
            st.session_state['plan_reasons'] = None
            st.rerun()
        if col_c.button('执行流程', type='primary', disabled=not steps):
            pipe = Pipeline(dataset_id, steps)
            st.session_state['manual_result'] = pipe.run()
        reasons = st.session_state.get('plan_reasons')
        if reasons:
            with st.expander('推荐流程的理由（每一步为什么这么排）', expanded=False):
                for r in reasons:
                    st.write(f'- {r}')
        render_result(st.session_state['manual_result'], 'manual')

else:
    st.subheader('用一句话描述任务（新手推荐 🌱）')
    st.caption('不用挑工具：直接说你想做什么，智能体会自动完成「理解意图 → 找数据集 → 挑工具 → 执行 → 解释结果」。'
               '选一句示例直接执行，也可以换成自己的说法。')
    examples = [
        '对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率',
        '把鸢尾花分成 3 类，看看每一类长什么样',
        '手写数字降成两维再聚类，画出来',
        '乳腺癌数据用决策树分类，给出混淆矩阵',
        '帮我看下红酒数据里各个特征之间有没有关系',
        '用红酒数据训练一个随机森林模型，看看准确率怎么样',
    ]
    picked = st.selectbox('示例语句', ['（自定义）'] + examples,
                          help='选中即自动填入下方输入框；换成「（自定义）」可以自己写。')
    default_text = '' if picked == '（自定义）' else picked
    text = st.text_area('任务描述', value=default_text, height=90,
                        help='一句话说清：用哪个数据集、做什么（分类/聚类/画图）、想要什么结果（指标或图）。')
    force_dataset = st.checkbox('强制使用侧栏选中的数据集', value=False,
                                help='勾选后忽略你话里提到的数据集，直接用左侧选中的这份。')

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
        if result.get('dataset'):
            st.caption(f"实际使用数据集：{result['dataset']['name']}"
                       f"（{result['dataset']['dataset_id']}，目标列 {result['dataset']['target_col']}）")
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
