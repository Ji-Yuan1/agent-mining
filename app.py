"""交互界面：数据集管理、手动流程编排与自然语言自动化两条入口。"""
from __future__ import annotations

import base64
import copy
import html as html_lib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as components_html

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import advisor, compare as compare_core, dataset_manager, history as run_history
from core.agent import executor, llm, selector
from core.pipeline import Pipeline
from core.tool_registry import get_spec, list_tools


def _preview_frame(content: bytes) -> pd.DataFrame:
    """上传预览：与入库共用同一套编码探测，避免 GBK 文件「预览失败但入库成功」。"""
    return dataset_manager.read_csv_any(content)


def _require_streamlit_runtime() -> None:
    """拦截 `python app.py` 直跑：Streamlit 页面必须经 streamlit run 启动才有 Web 服务。"""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
        bare = get_script_run_ctx() is None
    except ImportError:
        return  # 版本差异取不到该入口时不拦截，交由 Streamlit 自身的提示处理
    if bare:
        print('\n[启动方式错误] 本页面是 Streamlit 应用，不能用 python app.py 直接运行。')
        print('正确方式一：streamlit run app.py --server.port 7860')
        print('正确方式二：双击项目根目录的 start.bat（自动启动并打开浏览器）')
        sys.exit(0)


_require_streamlit_runtime()


@st.cache_data(show_spinner=False)
def _load_frame(dataset_id: str, checksum: str) -> pd.DataFrame:
    """按数据集 id + 校验和缓存读取结果，切换模式时不再重复解析 CSV。"""
    df, _ = dataset_manager.get_dataset(dataset_id)
    return df


@st.cache_data(show_spinner=False)
def _cached_advice(dataset_id: str, checksum: str, name: str,
                   steps: tuple[str, ...]) -> dict:
    """缓存数据诊断与推荐；步骤链不变时切换模式直接复用，避免重复统计整份数据。"""
    meta = next((item for item in dataset_manager.list_datasets()
                 if item['dataset_id'] == dataset_id), None)
    if meta is None:
        raise KeyError(dataset_id)
    return advisor.advise(meta, list(steps))


def get_advice(meta: dict, steps: list[str] | None = None) -> dict:
    """统一的诊断/推荐入口：用元数据里的校验和与名称作为缓存键，数据集变化会自动失效。"""
    return _cached_advice(meta['dataset_id'], meta.get('checksum', ''), meta.get('name', ''),
                          tuple(steps or []))


def _ux_script(body: str) -> None:
    """在浏览器里补一点 Streamlit 做不到的键盘/滚动细节；测试环境里静默跳过。"""
    try:
        components_html(f'<script>(function(){{{body}}})();</script>', height=0)
    except Exception:
        pass


def _set_query_state(key: str, value: str) -> None:
    """把模式/数据集写进 URL 参数，刷新后可恢复；旧版本不支持的场景静默忽略。"""
    try:
        if st.query_params.get(key) != value:
            st.query_params[key] = value
    except Exception:
        pass


def _has_work_content() -> bool:
    """当前是否有会被数据集切换清空的步骤/结果/草稿。"""
    return bool(st.session_state.get('steps') or st.session_state.get('manual_result')
                or st.session_state.get('agent_result'))


def _dismiss_guide_cb() -> None:
    """收起首屏新手引导。"""
    st.session_state['guide_dismissed'] = True


def _capture_page_state() -> dict:
    """保存当前页面可撤销状态，用于重置/清空/删除步骤后的「撤销」。"""
    keys = ('steps', 'manual_result', 'agent_result', 'plan_reasons', 'nl_text')
    return {key: copy.deepcopy(st.session_state.get(key)) for key in keys}


def _push_undo(message: str, payload: dict) -> None:
    """记录一步可撤销操作；撤销入口显示在主区顶部。"""
    st.session_state['undo_action'] = {'message': message, 'payload': payload}


def _record_history(mode: str, result: dict, steps: list[dict] | None = None,
                    text: str = '', elapsed: float | None = None) -> None:
    """把本次运行摘要写入最近任务列表，供「继续上次任务」与历史恢复使用。"""
    inner = result.get('result') if isinstance(result.get('result'), dict) else {}
    dataset = result.get('dataset') or inner.get('dataset') or {}
    metrics = result.get('metrics') or inner.get('metrics') or {}
    status = result.get('status', '')
    if status == 'success':
        headline = _result_headline(metrics)
    else:
        headline = (result.get('message') or result.get('question') or status or '无结果')[:80]
    try:
        run_history.record_run({
            'mode': mode,
            'dataset_id': dataset.get('dataset_id') or '',
            'dataset_name': dataset.get('name') or '',
            'status': status,
            'headline': headline,
            'elapsed': round(elapsed, 2) if elapsed is not None else None,
            'text': text,
            'steps': copy.deepcopy(steps or []),
            'target_col': dataset.get('target_col'),
        })
    except Exception:
        pass


def _short(text: str, limit: int = 18) -> str:
    """列表/胶囊里的长句摘要：超过长度截断并补省略号。"""
    text = (text or '').strip()
    return text if len(text) <= limit else text[:limit] + '…'


def _nl_suggest_cb(sentence: str) -> None:
    """把建议问句写回输入框并触发一次自动运行（在按钮回调里改状态不触发报错）。"""
    st.session_state['nl_text'] = sentence
    st.session_state.pop('example_pill', None)
    st.session_state['pending_nl_run'] = True
    st.session_state['focus_nl_input'] = False


def _clear_nl_cb() -> None:
    """清空自然语言输入与当前结果，并让输入框重新获得焦点。"""
    st.session_state['nl_text'] = ''
    st.session_state.pop('example_pill', None)
    st.session_state.pop('pending_nl_run', None)
    st.session_state.pop('agent_result', None)
    st.session_state['focus_nl_input'] = True


def _edit_nl_cb() -> None:
    """把结果区「改一句重跑」变成聚焦输入框，保留上次内容和数据集。"""
    st.session_state['focus_nl_input'] = True


def _to_manual_cb(steps: list[dict], reasons: list[str] | None = None) -> None:
    """把自然语言解析出的步骤写入手动步骤链并切到手动模式。"""
    st.session_state['steps'] = [
        {'tool_id': s['tool_id'], 'params': dict(s.get('params') or {})} for s in steps]
    st.session_state['plan_reasons'] = list(reasons or [])
    st.session_state['pending_mode'] = '手动流程'
    st.session_state['manual_result'] = None
    st.session_state['flash_step_message'] = (
        f'已把自然语言解析出的 {len(steps)} 步流程写入步骤链，可继续调整参数。')


st.set_page_config(page_title='数据挖掘自动化工具', layout='wide', initial_sidebar_state='auto')

# 界面语言统一为中文：框架自带的英文按钮与文件大小提示用样式替换/隐藏，不影响任何功能
st.markdown("""
<style>
:root {
    --c-primary: #2563EB;
    --c-primary-dark: #1D4ED8;
    --c-primary-soft: #EFF6FF;
    --c-surface: #FFFFFF;
    --c-canvas: #F4F7FC;
    --c-border: #E3EAF4;
    --c-border-strong: #D9E4F6;
    --c-text: #0F172A;
    --c-text-2: #475569;
    --c-muted: #64748B;
    --c-success: #16A34A;
    --c-warning: #D97706;
    --c-danger: #DC2626;
    --r-card: 16px;
    --r-inner: 12px;
    --shadow-card: 0 6px 20px rgba(15, 23, 42, 0.04);
    --shadow-float: 0 6px 18px rgba(15, 23, 42, 0.05);
}
/* 统一设计系统：白卡片 + 浅灰蓝画布 + 蓝色主色，所有区域共用同一套边框、圆角与阴影 */
/* 只隐藏右上角部署/状态控件；不能隐藏整个 stToolbar，否则侧边栏收起后「展开」按钮会消失 */
#MainMenu {visibility: hidden;}
[data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {display: none;}
[data-testid="stFileUploaderDropzone"] button p {font-size: 0;}
[data-testid="stFileUploaderDropzone"] button p::after {
    content: "选择文件"; font-size: 0.9rem; font-weight: 500;}
[data-testid="stFileUploaderDropzoneInstructions"] {display: none;}
[data-testid="stFileUploaderDropzone"] {background: #F8FAFD !important;
    border: 1px dashed #C7D8F2 !important; border-radius: 12px !important;}
/* 顶栏与画布同色，避免滚动时顶部出现一条突兀的白色带 */
[data-testid="stHeader"] {background: #F4F7FC !important;}
/* 不全局覆盖 font-family：Streamlit 图标使用 Material Symbols 字体，覆盖会显示成英文连字 */

[data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #F4F7FC 0%, #F6F8FC 520px);}
[data-testid="stMain"] {background: transparent;}
[data-testid="stMainBlockContainer"] {max-width: 1120px; padding-top: 1.1rem; padding-bottom: 3rem;}

/* 统一卡片：Hero、自然语言输入区、手动两栏、上传面板都是同一套白底卡片 */
.st-key-hero, .st-key-nl_composer, .st-key-manual_tools_panel, .st-key-manual_steps_panel,
.st-key-upload_panel {background: var(--c-surface); border: 1px solid var(--c-border) !important;
    border-radius: var(--r-card) !important; box-shadow: var(--shadow-card);}
.st-key-hero, .st-key-mode_bar, .st-key-nl_composer, .st-key-manual_tools_panel,
.st-key-manual_steps_panel, .st-key-upload_panel {scroll-margin-top: 6.5rem;}
.st-key-hero {border-left: 4px solid #2563EB !important; padding: 20px 24px 18px; margin-bottom: 12px;}
.st-key-nl_composer, .st-key-manual_tools_panel, .st-key-manual_steps_panel,
.st-key-upload_panel {padding: 18px 20px !important;}
.st-key-nl_composer, .st-key-upload_panel {margin-bottom: 10px;}
.hero-badge {display: inline-block; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em;
    color: #1D4ED8; background: #EFF6FF; border: 1px solid #DBEAFE;
    padding: 2px 9px; border-radius: 999px;}
.st-key-hero h1 {font-size: clamp(1.22rem, 1.8vw, 1.68rem); line-height: 1.32; font-weight: 800;
    letter-spacing: -0.025em; color: #0F172A; padding: 0; margin: 7px 0 3px;}
.st-key-hero [data-testid="stCaptionContainer"] p {font-size: 0.88rem; color: #64748B; margin-top: 0;}

/* 模式切换条：白底吸顶工具栏，左边分段胶囊，右边当前数据集信息 */
div[data-testid="stLayoutWrapper"]:has(.st-key-mode_bar) {position: sticky; top: 4rem; z-index: 99;}
.st-key-mode_bar {width: 100%; border: 1px solid #E3EAF4 !important; border-radius: 16px !important;
    background: #FFFFFF !important; padding: 6px 12px !important;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05); margin-bottom: 12px;}
.st-key-mode_bar [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important;
    align-items: center; gap: 0.75rem;}
.st-key-mode_bar [data-testid="stColumn"]:first-child {flex: 0 0 auto !important;
    width: auto !important; min-width: auto !important;}
.st-key-mode_bar [data-testid="stColumn"]:nth-child(2) {flex: 1 1 0 !important;
    width: auto !important; min-width: 0 !important;}
.st-key-mode_bar [data-testid="stColumn"]:last-child {flex: 0 0 auto !important;
    width: auto !important; min-width: auto !important;}
/* 自然语言输入区里的列保持居中对齐；宽度交给列比例本身，避免嵌套行被误压扁 */
.st-key-nl_composer [data-testid="stHorizontalBlock"] {align-items: center; gap: 0.6rem;}
.st-key-mode_bar [data-testid="stWidgetLabel"] {display: none;}
.st-key-mode_bar [role="radiogroup"] {display: inline-flex; gap: 4px; background: #EEF3FB;
    padding: 4px; border-radius: 999px;}
.st-key-mode_bar [role="radiogroup"] > label {margin: 0 !important; padding: 6px 16px !important;
    border-radius: 999px !important; cursor: pointer; transition: all 0.18s ease;
    background: transparent; min-height: 0;}
.st-key-mode_bar [role="radiogroup"] > label > div:first-child {display: none;}
.st-key-mode_bar [role="radiogroup"] > label input {
    position: absolute; opacity: 0; pointer-events: none; width: 0; height: 0;}
.st-key-mode_bar [role="radiogroup"] > label p {
    margin: 0; font-size: 0.9rem; font-weight: 600; color: #475569; line-height: 1.4;}
.st-key-mode_bar [role="radiogroup"] > label:has(input:checked) {
    background: #2563EB; box-shadow: 0 4px 12px rgba(37, 99, 235, 0.26);}
.st-key-mode_bar [role="radiogroup"] > label:has(input:checked) p {color: #FFFFFF;}
.mode-context {display: flex; align-items: center; justify-content: flex-end; flex-wrap: wrap;
    gap: 7px; font-size: 0.82rem; color: #64748B; line-height: 1.4;}
.mode-context strong {color: #0F172A; font-weight: 700;}
.mode-context .ctx-tag {padding: 1px 8px; border-radius: 999px; background: #EFF6FF;
    border: 1px solid #DBEAFE; color: #1D4ED8; font-size: 0.74rem; font-weight: 600;}
.mode-context .ctx-meta {color: #94A3B8;}

/* 章节标题与说明文字 */
[data-testid="stMainBlockContainer"] h3 {font-size: 1.02rem; font-weight: 700; color: #0F172A;
    padding-left: 10px; border-left: 3px solid #2563EB; margin: 0 0 0.45rem; line-height: 1.35;}
[data-testid="stMainBlockContainer"] h3 a {display: none;}
[data-testid="stCaptionContainer"] p {font-size: 0.82rem; line-height: 1.65; color: #64748B;}
[data-testid="stMainBlockContainer"] hr {border-color: #E8EEF6; margin: 0.8rem 0;}

/* 折叠面板、输入框、下拉框、按钮、弹层、提示框共用同一套圆角与描边 */
[data-testid="stExpander"] {border: 1px solid #E3EAF4 !important; border-radius: 12px !important;
    background: #FFFFFF; overflow: hidden; margin-bottom: 6px;}
[data-testid="stExpander"] details {border: none !important; background: transparent !important;}
[data-testid="stExpander"] summary {padding: 9px 12px !important; font-size: 0.86rem;
    font-weight: 600; color: #334155; border-radius: 12px;}
[data-testid="stExpander"] summary:hover {background: #F8FAFD; color: #1D4ED8;}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    padding: 2px 12px 10px !important; border-top: 1px solid #F1F5F9;}
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
    border-radius: 10px !important; border: 1px solid #DCE5F2 !important;
    background: #FFFFFF !important; padding: 9px 11px !important;
    font-size: 0.9rem; color: #0F172A;}
[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
    border-color: #2563EB !important; box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    border-radius: 10px !important; border-color: #DCE5F2 !important; background: #FFFFFF !important;}
div.stButton > button, div[data-testid="stDownloadButton"] > button,
[data-testid="stPopoverButton"] {border-radius: 10px; font-weight: 600; transition: all 0.16s ease;}
[data-testid="stBaseButton-secondary"] {border: 1px solid #DCE5F2 !important;
    background: #FFFFFF !important; color: #334155 !important;}
[data-testid="stBaseButton-secondary"]:hover {
    border-color: #93C5FD !important; color: #1D4ED8 !important; background: #F8FAFD !important;}
[data-testid="stBaseButton-primary"] {
    background: #2563EB !important; border: none !important; color: #FFFFFF !important;
    box-shadow: 0 5px 14px rgba(37, 99, 235, 0.22);}
[data-testid="stBaseButton-primary"]:hover {
    background: #1D4ED8 !important; transform: translateY(-1px);
    box-shadow: 0 7px 18px rgba(37, 99, 235, 0.28);}
[data-testid="stBaseButton-pills"] {border-radius: 999px !important; border: 1px solid #D9E4F6 !important;
    background: #FFFFFF !important; color: #1E40AF !important;
    padding: 5px 13px !important; font-size: 0.83rem !important; font-weight: 500 !important;}
[data-testid="stBaseButton-pills"]:hover {border-color: #2563EB !important; background: #EFF6FF !important;}
[data-testid="stPopoverButton"] {border-radius: 999px !important; border: 1px solid #D9E4F6 !important;
    background: #FFFFFF !important; padding: 5px 12px !important; color: #334155 !important;}
.st-key-hero [data-testid="stPopoverButton"] {border-color: #CFE0FA !important;
    color: #1D4ED8 !important;}
[data-testid="stAlert"] {border-radius: 12px; border: 1px solid #E3EAF4;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.03);}

/* 结果区：指标卡、表格、图表与主区卡片保持同一套边框和阴影 */
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E3EAF4; border-radius: 14px;
    padding: 13px 15px; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);}
[data-testid="stMetricLabel"] p {font-size: 0.78rem; color: #64748B; font-weight: 600;}
[data-testid="stMetricValue"] {font-size: 1.4rem; font-weight: 800; color: #0F172A;}
[data-testid="stDataFrame"] {border: 1px solid #E3EAF4; border-radius: 12px; overflow: hidden;}
[data-testid="stImage"] img {border-radius: 12px; border: 1px solid #E3EAF4;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);}

/* 侧栏：白底 + 右侧分隔线，与主区白卡片同一表面色 */
[data-testid="stSidebar"] {background: #FFFFFF; border-right: 1px solid #E3EAF4;}
[data-testid="stSidebarUserContent"] {padding: 1rem 0.95rem 1.5rem;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    font-size: 0.78rem; font-weight: 700; color: #475569; letter-spacing: 0.02em;}
[data-testid="stSidebar"] hr {margin: 0.8rem 0; border-color: #E8EEF6;}
.st-key-sidebar_reset button {background: #FFFFFF !important; color: #475569 !important;
    border-color: #E2E8F0 !important;}
.st-key-sidebar_reset button:hover {color: #DC2626 !important; border-color: #FECACA !important;
    background: #FEF2F2 !important;}
.st-key-sidebar_upload button {background: #EFF6FF !important; color: #1D4ED8 !important;
    border-color: #BFDBFE !important;}
.st-key-sidebar_upload button:hover {background: #DBEAFE !important;}
.ds-chip {display: inline-block; padding: 3px 10px; margin: 3px 4px 3px 0; border-radius: 999px;
    background: #EFF6FF; border: 1px solid #DBEAFE; color: #1D4ED8;
    font-size: 0.76rem; font-weight: 600; line-height: 1.5; white-space: nowrap;}

/* 卡片内部的小提示条与空状态 */
.st-key-tool_info {background: #F8FAFD; border-left: 3px solid #93C5FD;
    border-radius: 0 8px 8px 0; padding: 8px 12px; margin: 2px 0 8px;}
.st-key-empty_steps {background: #F8FAFD; border: 1px dashed #C7D8F2 !important;
    border-radius: 12px !important; padding: 14px 16px !important;}

/* 窄屏：并排内容上下堆叠；Hero 与模式条保持同一行布局 */
@media (max-width: 900px) {
    [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;}
    .st-key-hero {padding: 18px 16px 16px;}
    .st-key-hero [data-testid="stHorizontalBlock"] {flex-wrap: wrap !important;
        align-items: flex-start; gap: 0.5rem;}
    .st-key-hero [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 auto !important; min-width: 0 !important; width: auto !important;}
    .st-key-hero [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
        flex: 1 1 100% !important;}
    .st-key-mode_bar {padding: 6px 9px !important;}
    .st-key-mode_bar [data-testid="stColumn"]:nth-child(2) {display: none !important;}
    .st-key-manual_steps_panel [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.85rem) !important; width: auto !important;
        min-width: calc(50% - 0.85rem) !important;}
    .st-key-nl_hint_row [data-testid="stColumn"]:first-child {flex: 1 1 auto !important;
        width: auto !important; min-width: 0 !important;}
    .st-key-nl_hint_row [data-testid="stColumn"]:last-child {flex: 0 0 112px !important;
        width: 112px !important; min-width: 112px !important;}
    .st-key-nl_result_actions [data-testid="stColumn"]:nth-child(3) {display: none !important;}
    .st-key-nl_result_actions [data-testid="stColumn"] {flex: 1 1 calc(50% - 0.85rem) !important;
        width: auto !important; min-width: calc(50% - 0.85rem) !important;}
    .st-key-dismiss_guide {display: flex; justify-content: flex-end;}
    .mode-context {justify-content: flex-start; font-size: 0.78rem;}
    .mode-context .ctx-meta {display: none;}
}

/* ===== 可访问性与细节打磨 ===== */
button:focus-visible, [role="button"]:focus-visible, a:focus-visible,
[data-testid="stBaseButton-pills"]:focus-visible, summary:focus-visible,
[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within {
    outline: 2px solid var(--c-primary) !important; outline-offset: 2px;}
[data-testid="stCaptionContainer"] p {color: #5B6B82;}
.mode-context .ctx-meta, .recent-meta {color: #64748B;}
/* 卡片内嵌套面板改用浅底色，减少盒中盒 */
.st-key-nl_composer [data-testid="stExpander"],
.st-key-manual_tools_panel [data-testid="stExpander"],
.st-key-manual_steps_panel [data-testid="stExpander"] {
    background: #F8FAFD !important; border-color: transparent !important;}
.st-key-nl_composer [data-testid="stExpander"] summary:hover,
.st-key-manual_tools_panel [data-testid="stExpander"] summary:hover {background: #EFF4FB;}
/* 首屏引导条与快捷入口 */
.guide-strip {display: flex; align-items: center; flex-wrap: wrap; gap: 8px 14px;
    background: #F8FAFD; border: 1px solid var(--c-border); border-radius: 12px;
    padding: 8px 12px; margin: 2px 0 8px; font-size: 0.82rem; color: var(--c-text-2);}
.guide-step {display: inline-flex; align-items: center; gap: 6px;}
.guide-num {display: inline-flex; width: 18px; height: 18px; border-radius: 50%;
    align-items: center; justify-content: center; background: var(--c-primary);
    color: #FFFFFF; font-size: 0.68rem; font-weight: 700; flex: 0 0 auto;}
.guide-note {color: var(--c-muted); font-size: 0.76rem;}
.hero-actions {display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end;}
.side-title {font-size: 0.72rem; font-weight: 700; color: #64748B; letter-spacing: 0.06em;
    margin: 10px 0 4px; text-transform: uppercase;}
.recent-card {display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 8px 10px; border: 1px solid var(--c-border); border-radius: 10px;
    background: #FFFFFF; margin-bottom: 6px;}
.recent-card strong {font-size: 0.84rem; color: var(--c-text);}
.recent-meta {font-size: 0.74rem; color: var(--c-muted); line-height: 1.5;}
.status-pill {display: inline-flex; align-items: center; gap: 5px; padding: 2px 9px;
    border-radius: 999px; font-size: 0.73rem; font-weight: 600; line-height: 1.6;}
.status-ok {background: #ECFDF3; color: #15803D; border: 1px solid #BBF7D0;}
.status-idle {background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0;}
.status-warn {background: #FFF7ED; color: #C2410C; border: 1px solid #FED7AA;}
.status-err {background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA;}
.mode-subhint {font-size: 0.68rem; color: var(--c-muted); line-height: 1.35; margin: 2px 0 0 2px;}
.mode-context .ctx-source {padding: 1px 7px; border-radius: 999px; background: #F1F5F9;
    color: #475569; font-size: 0.7rem; font-weight: 600; border: 1px solid #E2E8F0;}
.draft-badge {display: inline-flex; align-items: center; gap: 4px; padding: 1px 8px;
    border-radius: 999px; background: #FEF3C7; border: 1px solid #FDE68A; color: #92400E;
    font-size: 0.7rem; font-weight: 600; margin-left: 8px;}
.hint-row {display: flex; flex-wrap: wrap; gap: 6px; margin: 2px 0 8px;}
.hint-chip {display: inline-block; padding: 3px 9px; border-radius: 999px;
    background: #F8FAFD; border: 1px solid var(--c-border); color: var(--c-text-2);
    font-size: 0.74rem; line-height: 1.5;}
.parse-status {display: flex; align-items: center; gap: 6px; justify-content: flex-end;
    flex-wrap: wrap; font-size: 0.76rem; color: var(--c-muted); min-height: 32px;}
.parse-dot {display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #94A3B8;}
.parse-dot.on {background: #16A34A;}
.preview-strip {background: #F8FBFF; border: 1px dashed #BFD7FA; border-radius: 10px;
    padding: 8px 11px; margin: 6px 0 2px; font-size: 0.8rem; color: #334155; line-height: 1.6;}
.preview-strip strong {color: #1D4ED8;}
.action-row {display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0 8px;}
.action-row .stButton {margin: 0;}
.result-toolbar {display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; margin: 2px 0 7px; padding: 8px 12px; border: 1px solid var(--c-border);
    border-radius: 12px; background: #F8FAFD; font-size: 0.8rem; color: #475569;}
.result-toolbar strong {color: var(--c-text);}
.figure-toolbar {display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-top: 4px;}
.figure-toolbar .fig-cap {font-size: 0.78rem; color: var(--c-muted);}
.metric-unit {font-size: 0.72rem; color: var(--c-muted); margin-left: 4px; font-weight: 500;}
.step-card {border: 1px solid var(--c-border); border-radius: 12px; background: #FFFFFF;
    padding: 10px 12px; margin-bottom: 8px;}
.step-card.disabled {opacity: 0.65;}
.step-head {display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;}
.step-title {display: flex; align-items: center; gap: 8px; font-size: 0.88rem; font-weight: 700; color: var(--c-text);}
.step-index {display: inline-flex; align-items: center; justify-content: center; width: auto;
    height: auto; border-radius: 999px; padding: 2px 8px; white-space: nowrap;
    background: var(--c-primary-soft); color: var(--c-primary-dark);
    font-size: 0.68rem; font-weight: 700; flex: 0 0 auto;}
.step-params {font-size: 0.76rem; color: var(--c-muted); margin-top: 4px; line-height: 1.55;}
.step-status {font-size: 0.72rem; font-weight: 600; padding: 1px 8px; border-radius: 999px;}
.step-status.ok {background: #ECFDF3; color: #15803D;}
.step-status.err {background: #FEF2F2; color: #B91C1C;}
.step-status.idle {background: #F1F5F9; color: #64748B;}
.error-card {background: #FEF2F2; border: 1px solid #FECACA; border-left: 4px solid #DC2626;
    border-radius: 12px; padding: 10px 12px; margin: 6px 0;}
.error-card strong {color: #991B1B;}
.upload-hints {display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 8px;}
.tag-badge {display: inline-block; padding: 1px 7px; border-radius: 6px; font-size: 0.7rem;
    font-weight: 600; background: #EFF6FF; color: #1D4ED8; border: 1px solid #DBEAFE;}
.tag-badge.missing {background: #FFF7ED; color: #C2410C; border-color: #FED7AA;}
.tag-badge.text {background: #F0F7FF; color: #0369A1; border-color: #BAE6FD;}
.tag-badge.num {background: #ECFDF5; color: #047857; border-color: #A7F3D0;}
.empty-result-tip {background: #F8FAFD; border: 1px dashed #C7D8F2; border-radius: 12px;
    padding: 10px 12px; color: #5B6B82; font-size: 0.82rem;}
.run-elapsed {font-size: 0.76rem; color: var(--c-muted);}
.quick-search-result {padding: 5px 8px; border-bottom: 1px solid #F1F5F9; font-size: 0.8rem;}
.quick-search-result:last-child {border-bottom: none;}
.undo-strip {display: flex; align-items: center; justify-content: space-between; gap: 8px;
    background: #FFF7ED; border: 1px solid #FED7AA; border-radius: 10px; padding: 7px 10px;
    font-size: 0.8rem; color: #9A3412; margin-bottom: 8px;}
/* 轻量过渡，尊重减少动效偏好 */
.st-key-nl_composer, .st-key-manual_tools_panel, .st-key-manual_steps_panel, .st-key-upload_panel {
    animation: fadeUp 0.18s ease-out;}
@keyframes fadeUp {from {opacity: 0; transform: translateY(3px);} to {opacity: 1; transform: none;}}
/* 移动端：触控热区至少 44px，隐藏冗长提示 */
@media (max-width: 900px), (pointer: coarse) {
    [data-testid="stBaseButton-pills"] {min-height: 44px; padding: 8px 14px !important;}
    .st-key-mode_bar [role="radiogroup"] > label {min-height: 40px; padding: 8px 15px !important;}
    div.stButton > button, [data-testid="stPopoverButton"] {min-height: 40px;}
    .parse-status {justify-content: flex-start;}
    .guide-note {display: none;}
    .mode-subhint {display: none;}
    .figure-toolbar {flex-wrap: wrap;}
}
@media (max-width: 640px) {
    .st-key-mode_bar [data-testid="stColumn"]:nth-child(2) {display: none !important;}
    .st-key-hero h1 {font-size: 1.15rem;}
    .st-key-hero {padding: 14px 14px 12px;}
    .mode-context span:first-child {display: none;}
    .mode-context {gap: 4px;}
    .metric-card-grid [data-testid="stMetric"] {padding: 10px 11px;}
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {animation-duration: 0.001ms !important;
        transition-duration: 0.001ms !important; scroll-behavior: auto !important;}
    [data-testid="stBaseButton-primary"]:hover {transform: none;}
}
@media (prefers-contrast: more) {
    :root {--c-border: #94A3B8; --c-muted: #334155; --c-border-strong: #94A3B8;}
    [data-testid="stCaptionContainer"] p {color: #334155;}
}
/* ===== 100 项 UI/UX 优化补充样式 ===== */
.parse-badge {display: inline-flex; align-items: center; gap: 5px; padding: 2px 9px;
    border-radius: 999px; font-size: 0.72rem; font-weight: 700;}
.parse-badge.parse-local {background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0;}
.parse-badge.parse-llm {background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;}
.step-card-title {display: flex; align-items: center; gap: 8px; font-size: 0.9rem;
    color: var(--c-text); flex-wrap: wrap;}
.step-card-title code {font-size: 0.72rem; color: #64748B; background: #F1F5F9;
    padding: 1px 6px; border-radius: 6px;}
.step-badge {display: inline-flex; align-items: center; justify-content: center;
    padding: 1px 8px; border-radius: 999px; background: #EFF6FF; color: #1D4ED8;
    border: 1px solid #DBEAFE; font-size: 0.68rem; font-weight: 700;}
.st-key-switch_confirm {border: 1px solid #FED7AA !important; background: #FFFBEB !important;
    border-radius: 12px !important; padding: 10px 12px !important; margin-bottom: 10px;}
.cm-table {border-collapse: collapse; margin: 4px 0 8px; font-size: 0.78rem;}
.cm-table th, .cm-table td {border: 1px solid #E2E8F0; padding: 5px 10px; text-align: center;
    min-width: 46px;}
.cm-table th {background: #F8FAFD; color: #334155; font-weight: 700;}
.st-key-upload_panel .hint-chip {white-space: nowrap;}
/* 指标卡在窄屏保持两列，不全部堆成一列 */
@media (max-width: 900px) {
    .st-key-metrics_grid [data-testid="stHorizontalBlock"] {flex-wrap: wrap !important;}
    .st-key-metrics_grid [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.5rem) !important; width: auto !important;
        min-width: calc(50% - 0.5rem) !important;}
}

</style>
""", unsafe_allow_html=True)

CATEGORY_OPTIONS = {'全部工具': None, '⓪ 了解数据（特征概览）': 'profile',
                    '① 准备数据（清洗与转换）': 'preprocess',
                    '② 训练分类模型': 'classify', '③ 回归预测模型': 'regression',
                    '④ 聚类分组': 'cluster', '⑤ 评估效果': 'evaluate', '⑥ 画图看数据': 'visualize'}
TASK_LABEL = {'classification': '分类', 'clustering': '聚类', 'regression': '回归'}
# 工具输入/输出的中文展示名；未收录的值原样展示，避免隐藏新工具的信息
INPUT_CN = {'dataframe': '数据表（DataFrame）', 'model': '已训练模型'}
OUTPUT_CN = {'prediction': '预测结果列', 'metrics': '评估指标', 'matrix': '混淆矩阵数据',
             'figure': '图表文件', 'labels': '聚类标签列', 'data': '处理后的数据表',
             'text': '文字说明', 'model': '已训练模型', 'compare': '对比结果'}

# 勾选标记用内联 SVG 矢量图实现，避免符号字符在不同系统上被渲染成 emoji
CHECK_ICON_SVG = (
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#16a34a" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round" '
    'style="vertical-align:-1px" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>'
)

# UI 层中文显示字典：只影响显示，不改变提交给核心层的任何取值
CHOICE_LABELS = {
    'mean': '均值（平均数，最常用）', 'median': '中位数（不受极端值影响）',
    'mode': '众数（出现次数最多的值）', 'constant': '固定常数（自己填一个数）',
    'label': '标签编码（文字变编号）', 'onehot': '独热编码（每个类别占一列）',
    'train': '训练集', 'test': '测试集',
    'classification': '分类', 'clustering': '聚类', 'regression': '回归',
    'gini': '基尼系数（默认，算得快）', 'entropy': '信息熵',
    'macro': '宏平均（各类平等看待，推荐）', 'weighted': '加权平均（按类别样本量加权）',
    'micro': '微平均（把所有预测合起来算）', 'matrix': '数值矩阵', 'figure': '图片',
    'minkowski': '闵可夫斯基距离（默认）', 'euclidean': '欧氏距离（直线距离）',
    'manhattan': '曼哈顿距离（横竖折线距离）',
    'rbf': '径向基核（默认，适用面广）', 'linear': '线性核', 'poly': '多项式核',
    'sigmoid': 'S 形核', 'k-means++': '智能选初始中心（默认）', 'random': '随机选初始中心',
    'ward': '方差最小化合并（默认）', 'complete': '最长距离合并', 'average': '平均距离合并',
    'single': '最短距离合并',
    'pearson': '皮尔逊相关（看线性关系）', 'spearman': '斯皮尔曼相关（看大小顺序关系）',
    'T07': 'K 近邻', 'T08': '朴素贝叶斯', 'T09': '决策树',
    'T10': '随机森林（默认，最稳）', 'T11': '支持向量机', 'T12': '逻辑回归',
    'T26': '线性回归', 'T27': '随机森林回归（默认，能拟合非线性）',
}
# 结果表里出现的离散取值，统一翻成中文
VALUE_CN = {
    'true': '是', 'false': '否', 'none': '无', '': '（自动）',
    'success': '成功', 'error': '失败', 'need_clarification': '需要补充信息',
    'unsupported': '暂不支持', 'classification': '分类', 'clustering': '聚类', 'regression': '回归',
    'visualize': '可视化', 'profile': '数据概览', '数值': '数值', '文字': '文字',
    'mean': '均值', 'median': '中位数', 'mode': '众数', 'constant': '固定常数',
    'label': '标签编码', 'onehot': '独热编码', 'gini': '基尼系数', 'entropy': '信息熵',
    'macro': '宏平均', 'weighted': '加权平均', 'micro': '微平均', 'matrix': '数值矩阵', 'figure': '图片',
    'minkowski': '闵可夫斯基距离', 'euclidean': '欧氏距离', 'manhattan': '曼哈顿距离',
    'rbf': '径向基核', 'linear': '线性核', 'poly': '多项式核', 'sigmoid': 'S 形核',
    'k-means++': '智能选初始中心', 'random': '随机选初始中心',
    'ward': '方差最小化合并', 'complete': '最长距离合并', 'average': '平均距离合并', 'single': '最短距离合并',
    'pearson': '皮尔逊相关', 'spearman': '斯皮尔曼相关',
    'T07': 'K 近邻', 'T08': '朴素贝叶斯', 'T09': '决策树',
    'T10': '随机森林', 'T11': '支持向量机', 'T12': '逻辑回归',
    'T26': '线性回归', 'T27': '随机森林回归',
}
# 参数名 → 中文（按「工具.参数」区分，因为同名参数在不同工具里意思不同）
PARAM_LABELS = {
    'T01.method': '填充方式', 'T01.constant_value': '固定填充值', 'T01.columns': '参与填充的列',
    'T02.columns': '参与标准化的列',
    'T03.low': '缩放下限', 'T03.high': '缩放上限', 'T03.columns': '参与归一化的列',
    'T04.method': '编码方式', 'T04.columns': '要编码的文本列',
    'T05.test_size': '测试集占比', 'T05.random_state': '随机种子（固定后结果可复现）',
    'T05.stratify': '分层抽样（保持类别比例）',
    'T06.n_components': '保留的维度数', 'T06.columns': '参与降维的列',
    'T07.n_neighbors': '邻居个数', 'T07.metric': '距离度量',
    'T08.var_smoothing': '平滑系数（防止概率为 0）',
    'T09.max_depth': '树的最大深度', 'T09.criterion': '划分标准',
    'T10.n_estimators': '树的棵数', 'T10.max_depth': '每棵树的最大深度',
    'T11.C': '惩罚系数（越小越宽松）', 'T11.kernel': '核函数',
    'T12.C': '惩罚系数（越小越宽松）', 'T12.max_iter': '最大迭代次数',
    'T13.average': '多类别平均方式', 'T14.normalize': '是否按比例显示',
    'T15.n_clusters': '分成几组', 'T15.init': '初始中心选法', 'T15.random_state': '随机种子（固定后结果可复现）',
    'T16.eps': '邻域半径', 'T16.min_samples': '核心点最少邻居数',
    'T17.n_clusters': '分成几组', 'T17.linkage': '合并方式',
    'T18.metric': '距离度量',
    'T19.column': '要画的列', 'T19.bins': '分箱数',
    'T20.column': '要画的列', 'T20.group_by': '按哪一列分组',
    'T21.x': '横轴列', 'T21.y': '纵轴列', 'T21.hue': '按哪一列上色',
    'T22.method': '相关系数类型',
    'T23.x': '横轴列', 'T23.y': '纵轴列', 'T23.label_col': '分组标签列',
    'T24.normalize': '是否按比例显示',
    'T25.algo': '用哪个分类器', 'T25.folds': '折数（把数据分成几份轮流当测试集）',
    'T25.stratify': '分层分折（保持各折类别比例）', 'T25.random_state': '随机种子（固定后结果可复现）',
    'T26.fit_intercept': '是否拟合截距',
    'T27.n_estimators': '树的棵数', 'T27.max_depth': '每棵树的最大深度',
}
# 手动模式默认折叠的高级参数（工具编号.参数名）：日常使用保持默认即可
ADVANCED_PARAMS = {
    'T01.columns', 'T02.columns', 'T03.low', 'T03.high', 'T03.columns', 'T04.columns',
    'T05.random_state', 'T06.columns', 'T07.metric', 'T08.var_smoothing',
    'T11.C', 'T12.C', 'T12.max_iter', 'T15.init', 'T15.random_state', 'T18.metric',
    'T25.stratify', 'T25.random_state', 'T26.fit_intercept',
}
METRIC_LABELS = {
    'accuracy': '准确率（预测对的比例）', 'precision': '精确率（报"是"的里真是"是"的比例）',
    'recall': '召回率（真是"是"里被找出来的比例）', 'f1': 'F1 分数（精确率与召回率的综合）',
    'train_rows': '训练集行数', 'test_rows': '测试集行数', 'n_train': '训练集样本数', 'n_test': '测试集样本数',
    'stratified': '是否分层抽样', 'algorithm': '使用的算法', 'n_samples': '样本数',
    'n_features': '特征列数', 'n_clusters': '分组数量', 'silhouette': '轮廓系数（-1~1，越大分组越清晰）',
    'components': '降维后维度', 'explained_variance': '累计方差保留率', 'sizes': '各组样本数',
    'classes': '类别列表', 'normalized': '是否按比例显示',
    'confusion_matrix': '混淆矩阵（行=真实类别，列=预测类别）',
    'filled': '填充的缺失值个数', 'encoded': '编码的列数', 'columns': '参与处理的列数',
    'tree_depth': '决策树深度',
    'top_features': '最重要的特征（前 5）', 'noise': '噪声点个数', 'eps': '邻域半径',
    'min_samples': '核心点最少邻居数', 'random_state': '随机种子', 'bins': '分箱数',
    'column': '绘制列', 'group_by': '分组列', 'x': '横轴列', 'y': '纵轴列', 'hue': '着色列',
    'features': '参与计算的列数', 'method': '方法（距离或相关）', 'clusters': '图中分组数量',
    'n_rows': '样本行数', 'n_cols': '列数（含目标列）', 'n_numeric': '数值列数',
    'n_text': '文本列数', 'n_missing': '缺失值总数',
    'inertia': '簇内平方和（越小越紧凑）', 'label_col': '标签列',
    'metric': '轮廓系数使用的距离度量',
    'cv_folds': '交叉验证折数', 'cv_algorithm': '每折用的算法', 'cv_samples': '参与交叉验证的样本数',
    'cv_accuracy_mean': '各折准确率均值', 'cv_accuracy_std': '各折准确率标准差（越小越稳）',
    'cv_f1_mean': '各折 F1 均值', 'cv_f1_std': '各折 F1 标准差（越小越稳）',
    'cv_baseline_accuracy': '多数类基线准确率（全判最多那一类能拿到的分）',
    'cv_rows_input': '交叉验证前原始行数', 'cv_rows_dropped': '因缺失被丢弃的行数',
    'baseline_accuracy': '多数类基线准确率（全判最多那一类能拿到的分）',
    'train_accuracy': '训练集准确率（与测试集对比可看是否过拟合）',
    'average': '多分类平均方式（macro=各类等权，weighted=按样本数加权）',
    'mae': '平均绝对误差（越小越好，与目标同单位）', 'mse': '均方误差（越小越好）',
    'rmse': '均方根误差（越小越好，与目标同单位）',
    'r2': '决定系数 R²（越接近 1 越好，≤0 表示不如直接猜平均值）',
}


def cn_value(value) -> str | list:
    """把结果里的离散取值翻成中文；列表逐项翻译，数字原样返回。"""
    if isinstance(value, bool):
        return '是' if value else '否'
    if isinstance(value, list):
        return [cn_value(v) if isinstance(v, str) else v for v in value]
    if isinstance(value, str):
        return VALUE_CN.get(value.strip().lower(), value)
    return value


def cn_params(tool_id: str, params: dict) -> str:
    """把轨迹里的参数字典写成「中文参数名 值」的短句，避免界面出现英文键名。"""
    if not params:
        return '默认参数'
    parts = []
    for name, value in params.items():
        label = PARAM_LABELS.get(f'{tool_id}.{name}', name)
        shown = cn_value(value) if not isinstance(value, list) else '、'.join(str(cn_value(v)) for v in cn_value(value))
        parts.append(f'{label}：{shown}')
    return '；'.join(parts)


def fmt_default(value) -> str:
    """参数默认值在中文说明里显示：布尔转是否，其余照抄但不出现空值。"""
    if isinstance(value, bool):
        return '是' if value else '否'
    if value is None or value == '':
        return '自动'
    return str(value)
TOOL_PLAIN = {
    'T30': '先别急着建模：一屏看清每列是数值还是文字、有没有空值、取值范围多大，再决定做什么。',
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
    'T25': '只切一次数据，准确率可能靠运气；把数据轮换切成 5 份、每份都当一次测试集，看平均分和波动幅度。',
    'T26': '用一条直线（在高维里是平面）去拟合目标值，系数能直接说明每个特征加一分会让目标变多少。',
    'T27': '多棵决策树各预测一个数再取平均，能拟合弯曲的非线性关系，比线性回归更灵活。',
    'T28': '回归不能用准确率衡量：用平均绝对误差（MAE）、均方根误差（RMSE）看差多少，用 R² 看解释了多少变化。',
    'T29': '把预测值和真实值画成散点，点越贴近对角虚线说明预测越准，偏离成扇形说明误差随数值变大。',
}


def _render_param_widget(param, spec, meta: dict, df: pd.DataFrame,
                         key_prefix: str = '', current_params: dict | None = None):
    """按参数类型渲染一个控件并返回当前值；key_prefix 用于步骤卡片内联编辑避免 key 冲突。"""
    key = f'{key_prefix}param_{spec.tool_id}_{param.name}'
    current = (current_params or {}).get(param.name, param.default)
    param_help = f'默认值：{fmt_default(param.default)}；留空或保持默认即按推荐值处理。'
    if param.type == 'int':
        low = int(param.min) if param.min is not None else 1
        high = int(param.max) if param.max is not None else 1000
        default = int(current) if current is not None else low
        return st.number_input(param.desc or param.name, min_value=low, max_value=high,
                               value=min(max(default, low), high), key=key, help=param_help)
    if param.type == 'float':
        low_f = float(param.min) if param.min is not None else 0.0
        high_f = float(param.max) if param.max is not None else 100.0
        default_f = float(current) if current is not None else low_f
        return st.number_input(param.desc or param.name, min_value=low_f, max_value=high_f,
                               value=min(max(default_f, low_f), high_f), key=key, help=param_help)
    if param.type == 'bool':
        return st.checkbox(param.desc or param.name, value=bool(current), key=key, help=param_help)
    if param.type == 'choice':
        default_index = param.choices.index(current) if current in param.choices else 0
        return st.selectbox(param.desc or param.name, param.choices, index=default_index, key=key,
                            format_func=lambda v: CHOICE_LABELS.get(v, v), help=param_help)
    if param.type == 'columns':
        target = meta['target_col']
        numeric = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
        text = [c for c in df.columns if c != target and not pd.api.types.is_numeric_dtype(df[c])]
        if getattr(param, 'kind', 'numeric') == 'text':
            candidates, kind_hint = text, '文本列'
        elif getattr(param, 'kind', 'numeric') == 'any':
            candidates, kind_hint = numeric + text, '全部列'
        else:
            candidates, kind_hint = numeric, '数值列'
        if not candidates:
            st.caption(f'当前数据集没有可选的{kind_hint}（已排除目标列 {target}），留空即按默认处理。')
        picked_cols = st.multiselect(
            param.desc or param.name, candidates, default=current if isinstance(current, list) else None,
            key=key, help=f'候选为{kind_hint}；留空表示按工具默认规则自动选择。')
        return picked_cols or None
    return st.text_input(param.desc or param.name, value=str(current or ''), key=key, help=param_help)


def _needed_preprocess_steps(df: pd.DataFrame, meta: dict, steps: list[dict]) -> list[dict]:
    """检查建模前是否缺 T01/T04，返回需要补到步骤链最前面的预处理步骤。"""
    target = meta.get('target_col')
    features = [c for c in df.columns if c != target]
    if not features:
        return []
    model_ids = {'T07', 'T08', 'T09', 'T10', 'T11', 'T12', 'T15', 'T16', 'T17', 'T25', 'T26', 'T27'}
    ids = [step['tool_id'] for step in steps]
    first_model = next((i for i, tool_id in enumerate(ids) if tool_id in model_ids), len(ids))
    before_model = ids[:first_model]
    missing: list[dict] = []
    if df[features].isna().any().any() and 'T01' not in before_model:
        missing.append({'tool_id': 'T01', 'params': {'method': 'mean'}})
    has_text = any(not pd.api.types.is_numeric_dtype(df[c]) for c in features)
    if has_text and 'T04' not in before_model:
        missing.append({'tool_id': 'T04', 'params': {'method': 'label'}})
    return missing


def _recommended_plan(meta: dict) -> dict:
    """按当前数据集的任务类型生成默认推荐步骤链。"""
    intent = {'task_type': meta['task_type'], 'algorithm': None, 'datasets': [],
              'n_clusters': None, 'n_components': None, 'chart': None}
    return selector.build_plan(intent, meta)


def _run_manual_pipeline(dataset_id: str, steps: list[dict]) -> dict:
    """带步骤进度的执行：用 st.status 展示运行到哪一步，返回 Pipeline 结果。"""
    pipe = Pipeline(dataset_id, steps)
    started = time.perf_counter()
    with st.status('正在执行步骤链…', expanded=True) as run_status:
        def on_progress(stage: str, ratio: float, detail: str = '') -> None:
            pct = min(max(float(ratio), 0.0), 1.0)
            suffix = f'：{detail}' if detail else ''
            run_status.update(label=f'{stage} {pct:.0%}{suffix}')

        result = pipe.run(progress=on_progress)
        elapsed = time.perf_counter() - started
        ok = result.get('status') == 'success'
        run_status.update(label=(f'执行完成（{len(steps)} 步，{elapsed:.1f} 秒）' if ok
                                 else '执行结束（请查看下方错误提示）'),
                          state='complete' if ok else 'error', expanded=False)
    st.session_state['manual_elapsed'] = elapsed
    if ok:
        st.session_state['guide_dismissed'] = True
    _record_history('manual', result, steps=steps, elapsed=elapsed)
    return result


def boot() -> None:
    """启动时初始化注册表、内置数据集与跨页面默认状态。"""
    if 'booted' not in st.session_state:
        dataset_manager.ensure_builtin()
        st.session_state['booted'] = True
        st.session_state.setdefault('steps', [])
        st.session_state.setdefault('manual_result', None)
        st.session_state.setdefault('agent_result', None)
        st.session_state.setdefault('nl_text', '')
        st.session_state.setdefault('active_dataset_id', None)
        st.session_state.setdefault('guide_dismissed', False)
        st.session_state.setdefault('last_mode', None)
        st.session_state.setdefault('last_nl_text', '')
        st.session_state.setdefault('undo_action', None)
        st.session_state.setdefault('confirm_clear_steps', False)
        st.session_state.setdefault('editing_step', None)
        st.session_state.setdefault('focus_nl_input', False)
        st.session_state.setdefault('run_trigger', None)
    try:
        qp_mode = st.query_params.get('mode')
        if qp_mode in ('自然语言', '手动流程') and 'mode' not in st.session_state:
            st.session_state['mode'] = qp_mode
    except Exception:
        pass


def reset_page_state() -> None:
    """清空步骤链、上一次结果与工具参数，保留数据集选择。

    切换数据集时调用：上一个数据集编好的步骤链并不适用于新数据，留着会让人误以为
    新数据能直接跑；工具参数里的列名勾选也来自旧数据的列，必须丢弃，否则选项对不上。
    """
    st.session_state['steps'] = []
    st.session_state['manual_result'] = None
    st.session_state['agent_result'] = None
    st.session_state['plan_reasons'] = None
    st.session_state['confirm_clear_steps'] = False
    st.session_state['editing_step'] = None
    st.session_state['undo_action'] = None
    for key in [k for k in list(st.session_state.keys())
                if k.startswith('param_') or k.startswith('branch_') or k.startswith('edit_')
                or k in ('example_pick', 'example_pill', 'reset_example_pill', 'pending_nl_run',
                         'pending_mode', 'confirm_reset', 'compare_result', 'cmp_dataset',
                         'pending_switch_label', 'confirm_switch_dataset')]:
        st.session_state.pop(key, None)


def render_figure(path: str) -> None:
    """把图表文件渲染到界面，文件不存在时给出提示而不是静默跳过。"""
    if path and Path(path).exists():
        st.image(path)


@st.dialog('图表预览', width='large')
def _show_figure_dialog(path: str, caption: str) -> None:
    """弹窗查看大图并支持单独下载这张图。"""
    if not path or not Path(path).exists():
        st.warning('图表文件不存在或已被清理。')
        return
    st.image(path, use_container_width=True)
    if caption:
        st.caption(caption)
    st.download_button('下载这张图（PNG）', Path(path).read_bytes(), file_name=Path(path).name,
                       mime='image/png', key=f'dlg_dl_{Path(path).stem}')


def render_figure_card(path: str, caption: str, key: str) -> None:
    """渲染一张图表卡片：图 + 说明 + 放大/下载统一工具条。"""
    render_figure(path)
    cap_col, zoom_col, dl_col = st.columns([3.2, 1, 1])
    cap_col.caption(caption)
    if zoom_col.button('放大查看', key=f'{key}_zoom', use_container_width=True,
                       icon=':material/zoom_in:'):
        _show_figure_dialog(path, caption)
    if path and Path(path).exists():
        dl_col.download_button('下载原图', Path(path).read_bytes(), file_name=Path(path).name,
                               mime='image/png', key=f'{key}_fig_dl', use_container_width=True)


def _dataset_chips(df: pd.DataFrame, meta: dict) -> str:
    """侧栏数据集信息小标签：行数、列数、目标列、缺失值。"""
    target = meta.get('target_col') or '无（聚类）'
    chips = [f'{len(df)} 行', f'{len(df.columns)} 列', f'目标列：{target}',
             f'缺失值：{int(df.isna().sum().sum())}']
    return ' '.join(f'<span class="ds-chip">{html_lib.escape(str(c))}</span>' for c in chips)


def _result_headline(metrics: dict) -> str:
    """从核心指标里提炼一句结论，用于结果区顶部状态条。"""
    if 'accuracy' in metrics:
        parts = [f"准确率 {metrics['accuracy']:.2%}"]
        if isinstance(metrics.get('f1'), (int, float)):
            parts.append(f"F1 {metrics['f1']:.2%}")
        if isinstance(metrics.get('cv_accuracy_mean'), (int, float)):
            parts.append(f"交叉验证均值 {metrics['cv_accuracy_mean']:.2%}")
        return '，'.join(parts)
    if 'r2' in metrics:
        parts = [f"R² {metrics['r2']:.3f}"]
        if isinstance(metrics.get('rmse'), (int, float)):
            parts.append(f"RMSE {metrics['rmse']:.4g}")
        if isinstance(metrics.get('mae'), (int, float)):
            parts.append(f"MAE {metrics['mae']:.4g}")
        return '，'.join(parts)
    if 'silhouette' in metrics:
        parts = [f"轮廓系数 {metrics['silhouette']:.3f}"]
        if isinstance(metrics.get('n_clusters'), (int, float)):
            parts.append(f"{int(metrics['n_clusters'])} 个簇")
        return '，'.join(parts)
    if 'explained_variance' in metrics:
        return f"累计方差保留率 {metrics['explained_variance']:.1%}"
    if 'n_rows' in metrics:
        return (f"共 {int(metrics['n_rows'])} 行 × {int(metrics.get('n_cols', 0))} 列，"
                f"缺失值 {int(metrics.get('n_missing', 0))} 处")
    if 'filled' in metrics:
        return f"填充了 {int(metrics['filled'])} 个缺失值"
    return '已完成执行'


def _next_step_tip(metrics: dict) -> str:
    """按结果类型给一句下一步建议，降低“跑完之后不知道干嘛”。"""
    if 'accuracy' in metrics:
        return ('下一步：可以加一步「交叉验证 T25」看指标稳不稳，或用「混淆矩阵图 T24」看误判；'
                '也可以在上方导出结果。')
    if 'r2' in metrics:
        return '下一步：可以加「预测真实对比图 T29」或交叉验证，把误差来源看清楚；也可以在上方导出结果。'
    if 'silhouette' in metrics:
        return '下一步：可以加「聚类结果图 T23」确认分群是否合理，或调整簇数后做分支对比。'
    return '下一步：可以继续添加工具步骤、保存流程，或导出结果。'


def build_report_html(result: dict, explanation: list[str] | None = None) -> str:
    """把一次运行结果汇总成自包含 HTML 报告（图表内嵌，离线可打开或打印）。"""
    dataset = result.get('dataset') or {}
    task_cn = TASK_LABEL.get(dataset.get('task_type', ''), dataset.get('task_type', '—'))
    title = f"数据挖掘分析报告 — {dataset.get('name', '未命名数据集')}"
    warnings = result.get('warnings') or []
    metrics = result.get('metrics') or {}
    trace = result.get('trace') or []
    figures = result.get('figures') or []

    def esc(value) -> str:
        return html_lib.escape(str(value))

    parts = [
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">',
        f'<title>{esc(title)}</title>',
        '<style>body{font-family:"PingFang SC","Microsoft YaHei",sans-serif;max-width:960px;'
        'margin:32px auto;padding:0 20px;color:#1f2937;line-height:1.7}'
        'h1{font-size:24px;border-bottom:2px solid #2563eb;padding-bottom:8px}'
        'h2{font-size:18px;margin-top:28px;color:#1e3a8a}'
        'table{border-collapse:collapse;width:100%;margin:10px 0;font-size:14px}'
        'th,td{border:1px solid #d1d5db;padding:6px 10px;text-align:left;vertical-align:top}'
        'th{background:#f3f4f6}.muted{color:#6b7280;font-size:13px}'
        '.warn{background:#fef3c7;padding:8px 12px;border-radius:6px;margin:6px 0}'
        'figure{margin:16px 0}figure img{max-width:100%;border:1px solid #e5e7eb;border-radius:8px}'
        'figcaption{color:#6b7280;font-size:13px}</style></head><body>',
        f'<h1>{esc(title)}</h1>',
        f'<p class="muted">生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M")}；'
        f'状态：{esc(cn_value(result.get("status", "")))}</p>',
        '<h2>一、数据集</h2><table>',
        f'<tr><th>数据集</th><td>{esc(dataset.get("name", "—"))}</td></tr>',
        f'<tr><th>任务类型</th><td>{esc(task_cn)}</td></tr>',
        f'<tr><th>样本数</th><td>{esc(dataset.get("n_samples", "—"))}</td></tr>',
        f'<tr><th>特征列数</th><td>{esc(dataset.get("n_features", "—"))}</td></tr>',
        f'<tr><th>目标列</th><td>{esc(dataset.get("target_col") or "无（按聚类处理）")}</td></tr>',
        '</table>',
        '<h2>二、结论摘要</h2>',
    ]
    if explanation:
        parts.append('<ul>' + ''.join(f'<li>{esc(line)}</li>' for line in explanation) + '</ul>')
    parts.append(f'<p>{esc(_result_headline(metrics))}</p>')

    if trace:
        parts.append('<h2>三、执行步骤</h2><table><tr><th>步骤</th><th>工具</th><th>参数</th>'
                     '<th>状态</th><th>耗时（秒）</th><th>说明</th></tr>')
        for item in trace:
            tool_id = item.get('tool_id', '')
            parts.append(
                f'<tr><td>第 {esc(item.get("step"))} 步</td>'
                f'<td>{esc(item.get("name"))}（{esc(tool_id)}）</td>'
                f'<td>{esc(cn_params(tool_id, item.get("params") or {}))}</td>'
                f'<td>{esc(cn_value(item.get("status")))}</td><td>{esc(item.get("seconds"))}</td>'
                f'<td>{esc(item.get("message"))}</td></tr>')
        parts.append('</table>')

    if metrics:
        parts.append('<h2>四、指标</h2><table><tr><th>指标</th><th>数值</th></tr>')
        for key, value in metrics.items():
            if key == 'confusion_matrix':
                continue
            shown = (fmt_metric(key, value) if isinstance(value, (int, float)) and not isinstance(value, bool)
                     else _fmt(cn_value(value)))
            parts.append(f'<tr><td>{esc(METRIC_LABELS.get(key, key))}</td><td>{esc(shown)}</td></tr>')
        parts.append('</table>')
        if 'confusion_matrix' in metrics:
            parts.append('<p class="muted">混淆矩阵为二维数值表，请在界面「指标明细」或结果数据中查看。</p>')

    parts.append('<h2>五、注意事项与限制</h2>')
    parts.extend(f'<div class="warn">{esc(warning)}</div>' for warning in warnings)
    parts.append('<ul><li>指标来自单次训练测试划分或交叉验证，用于验证流程与理解方法，'
                 '不构成业务决策依据。</li><li>自动流程不做超参数寻优；如需比较方案，'
                 '可使用手动模式的分支对比或交叉验证。</li></ul>')

    if figures:
        parts.append('<h2>六、图表</h2>')
        for index, path in enumerate(figures, start=1):
            figure = Path(path)
            if figure.exists():
                encoded = base64.b64encode(figure.read_bytes()).decode('ascii')
                parts.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="图 {index}">'
                             f'<figcaption>图 {index}：{esc(figure.name)}</figcaption></figure>')
    parts.append('</body></html>')
    return ''.join(parts)


def _fmt(value) -> str:
    """指标统一转成字符串，避免混合类型导致表格序列化失败。"""
    if isinstance(value, bool):
        return '是' if value else '否'
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


# 结果区顶部先给一眼能看懂的几张卡，再展开明细
KEY_METRICS = [
    ('accuracy', '准确率', 'pct'), ('precision', '精确率', 'pct'),
    ('recall', '召回率', 'pct'), ('f1', 'F1 分数', 'pct'),
    ('r2', '决定系数 R²', 'num'), ('rmse', 'RMSE', 'num'), ('mae', 'MAE', 'num'),
    ('silhouette', '轮廓系数', 'num'), ('n_clusters', '簇数', 'int'),
    ('cv_accuracy_mean', '交叉验证均值', 'pct'), ('cv_accuracy_std', '交叉验证标准差', 'pct'),
    ('n_rows', '样本行数', 'int'), ('n_cols', '列数', 'int'), ('n_missing', '缺失值', 'int'),
]


METRIC_HELP = {
    'accuracy': '预测正确的比例，越高越好。',
    'precision': '预测为正的样本里真正为正的比例，越高越好。',
    'recall': '真实正样本里被找出来的比例，越高越好。',
    'f1': '精确率与召回率的调和平均，综合衡量分类效果。',
    'r2': '越接近 1 解释力度越强；≤0 表示不如直接猜平均值。',
    'rmse': '均方根误差，越小越好，单位与目标列一致。',
    'mae': '平均绝对误差，越小越好，单位与目标列一致。',
    'silhouette': '轮廓系数，-1~1，越接近 1 说明分组越清晰。',
    'n_clusters': '聚类得到的簇数量。',
    'cv_accuracy_mean': '交叉验证各折准确率的均值，越高越好。',
    'cv_accuracy_std': '交叉验证各折准确率的标准差，越小越稳定。',
    'n_rows': '数据集的样本行数。', 'n_cols': '数据集列数（含目标列）。',
    'n_missing': '数据集中缺失值的总个数。',
}


def render_metric_cards(metrics: dict) -> None:
    """把核心指标做成指标卡网格；每张卡带口径 tooltip，窄屏两列排布。"""
    shown = [(label, metrics[key], fmt, METRIC_HELP.get(key, ''))
             for key, label, fmt in KEY_METRICS
             if key in metrics and isinstance(metrics[key], (int, float))]
    if not shown:
        return
    with st.container(key='metrics_grid'):
        for start in range(0, len(shown), 4):
            row = shown[start:start + 4]
            columns = st.columns(len(row))
            for column, (label, value, fmt, tip) in zip(columns, row):
                if fmt == 'pct':
                    column.metric(label, f'{value:.2%}', help=tip or None)
                elif fmt == 'int':
                    column.metric(label, f'{int(value)}', help=tip or None)
                else:
                    column.metric(label, f'{value:g}' if abs(value) < 1e-3 else f'{value:.4g}',
                                  help=tip or None)


def _metric_guide(metrics: dict) -> str:
    """按指标内容给一句"怎么看"，避免回归/概览任务也显示分类指标的解释。"""
    if 'accuracy' in metrics:
        return ('怎么看：准确率/精确率/召回率/F1 越高越好，四个都要一起看；'
                '聚类任务看轮廓系数，越接近 1 分组越清晰。')
    if 'r2' in metrics:
        return ('怎么看：R² 越接近 1 说明解释力度越强（≤0 表示不如直接猜平均值）；'
                'RMSE 与 MAE 越小越好，且与目标值同单位。')
    if 'silhouette' in metrics:
        return '怎么看：轮廓系数在 -1~1 之间，越接近 1 说明簇内越紧凑、簇间越分得开。'
    if 'n_rows' in metrics:
        return ('怎么看：概览只描述数据本身（列类型、缺失、取值范围），不下结论；'
                '看完再决定补缺失、编码、标准化，或直接建模。')
    return '怎么看：指标含义见上方中文名称，数值对比着看更有意义。'


def _heatmap_table_html(cm: pd.DataFrame) -> str:
    """把混淆矩阵渲染成带深浅底色的 HTML 表格，避免依赖额外绘图库。"""
    if cm.empty:
        return ''
    max_value = max(int(cm.values.max()), 1)
    head = ''.join(f'<th>{html_lib.escape(str(col))}</th>' for col in ['真实 \\ 预测'] + list(cm.columns))
    rows = []
    for idx, row in cm.iterrows():
        cells = []
        for value in row.values:
            value = int(value)
            alpha = 0.08 + 0.62 * (value / max_value if max_value else 0)
            colour = '#ffffff' if alpha > 0.45 else '#0f172a'
            cells.append(f'<td style="background:rgba(37,99,235,{alpha:.2f});color:{colour}">{value}</td>')
        rows.append(f'<tr><th>{html_lib.escape(str(idx))}</th>' + ''.join(cells) + '</tr>')
    return ('<table class="cm-table"><thead><tr>' + head + '</tr></thead><tbody>'
            + ''.join(rows) + '</tbody></table>')


def render_result(result: dict, key: str, explanation: list[str] | None = None,
                  show_banner: bool = True) -> None:
    """渲染运行结果：顶部状态条给结论，指标与图优先，技术明细折叠，导出集中到「导出结果」。"""
    if not result:
        return
    status = result.get('status')
    metrics = result.get('metrics', {})
    figures = result.get('figures', [])
    trace = result.get('trace')
    trace_frame = None
    if trace:
        trace_frame = pd.DataFrame([
            {'步骤': f'第 {t["step"]} 步', '工具': t['name'], '编号': t['tool_id'],
             '参数': cn_params(t['tool_id'], t['params']),
             '状态': cn_value(t['status']), '耗时（秒）': t['seconds'], '说明': t['message']}
            for t in trace
        ])

    if status != 'success':
        st.error(f"执行失败：{result.get('message', '未知错误')}", icon=':material/error:')
        message = result.get('message', '')
        if any(key in message for key in ('非数值', '文字', '缺失', '空值', 'NaN', '类别编码')):
            st.info('下一步：可以在步骤链最前面加入「缺失值填充 T01」与「类别编码 T04」，'
                    '或点上方「自动补齐预处理并重新执行」。')
        elif any(key in message for key in ('顺序', '缺少', '没有分类模型', '没有回归模型', '没有聚类')):
            st.info('下一步：按「预处理 → 训练测试划分 → 模型 → 评估 → 画图」的顺序检查步骤链。')
        else:
            st.info('下一步：检查参数里的列名是否存在，或切换数据集后重试；也可以改用自然语言模式一键生成流程。')
        for warning in result.get('warnings') or []:
            st.warning(warning)
        if trace_frame is not None:
            with st.expander(f'执行轨迹（运行到第 {len(trace)} 步）', expanded=False):
                st.dataframe(trace_frame, hide_index=True)
        return

    if show_banner:
        st.success(f"**执行完成**：{_result_headline(metrics)}", icon=':material/task_alt:')
    for warning in result.get('warnings') or []:
        st.warning(warning)
    # 结果区固定头部：结论 + 报告下载；详细导出仍收在下方，减少长页面来回找
    report_html = build_report_html(result, explanation)
    dataset = result.get('dataset') or {}
    trace_seconds = sum(float(t.get('seconds') or 0) for t in (trace or []))
    toolbar_col, report_col = st.columns([4, 1.45], vertical_alignment='center')
    toolbar_col.markdown(
        f'<div class="result-toolbar"><span><strong>结果摘要</strong> · '
        f'{html_lib.escape(str(dataset.get("name", "当前数据集")))} · '
        f'{len(trace or [])} 步 · 状态：成功</span>'
        f'<span class="run-elapsed">步骤耗时 {trace_seconds:.2f} 秒</span></div>',
        unsafe_allow_html=True)
    report_col.download_button('下载完整分析报告（HTML）', report_html.encode('utf-8'),
                               file_name='分析报告.html', mime='text/html',
                               key=f'{key}_report_html', use_container_width=True)
    if metrics:
        render_metric_cards(metrics)
        st.caption(_metric_guide(metrics))
        if key == 'manual':
            st.caption(_next_step_tip(metrics))

    if figures:
        st.markdown(f'**图表（{len(figures)} 张）**')
        for start in range(0, len(figures), 2):
            columns = st.columns(2)
            for offset, path in enumerate(figures[start:start + 2]):
                with columns[offset]:
                    index = start + offset
                    render_figure_card(path, f'图 {index + 1}：{Path(path).name}',
                                       f'{key}_fig_{index}')
    else:
        st.markdown('**图表**')
        st.info('本次步骤链里没有画图工具，所以没有图可看。想看分布/关系/预测偏差，'
                '可以在步骤链里加「⑥ 画图看数据」中的工具（回归推荐 T29 预测真实对比图，'
                '分类推荐 T24 混淆矩阵图）。')

    data = result.get('data')
    # 指标明细与指标卡口径统一：百分比类指标统一显示为百分比，其余按原格式
    rows = [{'指标': METRIC_LABELS.get(k, k),
             '数值': fmt_metric(k, v) if isinstance(v, (int, float)) and not isinstance(v, bool)
                     else _fmt(cn_value(v))}
            for k, v in metrics.items()]
    metrics_frame = pd.DataFrame(rows)
    _top_features = metrics.get('top_features')
    if isinstance(_top_features, list) and _top_features:
        with st.expander('特征重要性 Top（树模型给出，越大越关键）', expanded=False):
            _imp_rows = []
            for _item in _top_features:
                _text = str(_item)
                if ':' in _text:
                    _name, _value = _text.rsplit(':', 1)
                    try:
                        _imp_rows.append({'特征': _name, '重要性': float(_value)})
                    except ValueError:
                        continue
            if _imp_rows:
                _imp = pd.DataFrame(_imp_rows).sort_values('重要性', ascending=False)
                st.bar_chart(_imp.set_index('特征'))
                st.dataframe(_imp, hide_index=True)
            else:
                st.caption('当前步骤没有返回可解析的特征重要性。')
    _y_true, _pred = result.get('y_true'), result.get('pred')
    if isinstance(_y_true, pd.Series) and isinstance(_pred, pd.Series) \
            and len(_y_true) == len(_pred) and len(_y_true) > 0:
        with st.expander('混淆矩阵热力图（行 = 真实类别，列 = 预测类别）', expanded=False):
            _cm = pd.crosstab(_y_true.astype(str), _pred.astype(str))
            st.markdown(_heatmap_table_html(_cm), unsafe_allow_html=True)
            st.caption('对角线是预测正确的数量，颜色越深表示样本越多；非对角线看最容易混淆的类别。')

    if metrics:
        with st.expander(f'指标明细（{len(metrics)} 项）', expanded=False):
            st.dataframe(metrics_frame, hide_index=True)
    if isinstance(data, pd.DataFrame) and not data.empty:
        with st.expander(f'结果数据预览（前 10 行，共 {len(data)} 行 × {len(data.columns)} 列）',
                         expanded=False):
            st.caption('宽表可横向滚动；下载完整结果数据见下方「导出结果」。')
            st.dataframe(data.head(10), use_container_width=True)
    if trace_frame is not None:
        with st.expander(f'执行轨迹（{len(trace)} 步）', expanded=False):
            st.dataframe(trace_frame, hide_index=True, use_container_width=True)

    run_id = result.get('run_id')
    record = Path(__file__).resolve().parent / 'outputs' / 'runs' / f'{run_id}.json' if run_id else None
    with st.expander('导出结果（指标表 / 数据 / 图表 / 轨迹 / 运行记录）', expanded=False,
                     icon=':material/download:'):
        st.caption('完整 HTML 分析报告已固定在结果顶部；这里提供其他数据文件的单独下载。')
        if metrics:
            st.download_button('下载指标表（CSV）', metrics_frame.to_csv(index=False).encode('utf-8-sig'),
                               file_name='指标.csv', mime='text/csv', key=f'{key}_metrics_csv')
        if isinstance(data, pd.DataFrame) and not data.empty:
            st.download_button(f'下载完整结果数据（CSV，共 {len(data)} 行）',
                               data.to_csv(index=False).encode('utf-8-sig'),
                               file_name='结果数据.csv', mime='text/csv', key=f'{key}_data_csv')
        for index, path in enumerate(figures):
            if path and Path(path).exists():
                st.download_button(f'下载第 {index + 1} 张图（PNG）', Path(path).read_bytes(),
                                   file_name=Path(path).name, mime='image/png',
                                   key=f'{key}_fig_{index}')
        if trace_frame is not None:
            st.download_button('下载执行轨迹（CSV）', trace_frame.to_csv(index=False).encode('utf-8-sig'),
                               file_name='执行轨迹.csv', mime='text/csv', key=f'{key}_trace_csv')
        if record is not None and record.exists():
            st.download_button('下载运行记录（JSON）', record.read_bytes(),
                               file_name=f'{run_id}.json', mime='application/json',
                               key=f'{key}_run_json')
        if not metrics and not (isinstance(data, pd.DataFrame) and not data.empty) and not figures:
            st.caption('除分析报告外，本次没有其他可导出的结果文件。')


# 需要按百分比显示的指标（差值也按百分点算）
PCT_METRICS = {'accuracy', 'precision', 'recall', 'f1', 'cv_accuracy_mean', 'cv_accuracy_std',
               'cv_f1_mean', 'cv_f1_std', 'explained_variance'}


def fmt_metric(key: str, value) -> str:
    """对比表里的数值：百分比指标按 % 显示，计数原样显示。"""
    if value is None:
        return '—'
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if key in PCT_METRICS:
        return f'{value:.2%}'
    if float(value).is_integer():
        return f'{int(value)}'
    return f'{value:.4f}'


def fmt_delta(key: str, delta) -> str:
    """差值（方案 B − 方案 A）：百分比按百分点显示，正负号保留。"""
    if delta is None:
        return '—'
    if key in PCT_METRICS:
        return f'{delta:+.2%}'
    if abs(delta) < 1e-9:
        return '0'
    return f'{delta:+.4f}'


def render_compare(result: dict) -> None:
    """并排渲染两条分支：状态、指标差异表、各自的图与轨迹。"""
    first, second = result['a'], result['b']
    left, right = st.columns(2)
    for column, branch, label in ((left, first, '方案 A'), (right, second, '方案 B')):
        with column:
            chain = ' → '.join(get_spec(s['tool_id']).name for s in branch['steps']) or '空步骤链'
            st.markdown(f'**{label}**：{chain}')
            if branch['status'] == 'success':
                st.success(f'执行成功（{len(branch["steps"])} 步）')
            else:
                st.error(branch['message'] or '执行失败')
            if branch['warnings']:
                for warning in branch['warnings']:
                    st.caption(f'· {warning}')

    if result['rows']:
        st.markdown('**指标差异（差值 = 方案 B − 方案 A）**')
        table = pd.DataFrame([{
            '指标': METRIC_LABELS.get(row['key'], row['key']),
            '方案 A': fmt_metric(row['key'], row['a']),
            '方案 B': fmt_metric(row['key'], row['b']),
            '差值（B−A）': fmt_delta(row['key'], row['delta']),
        } for row in result['rows']])
        st.dataframe(table, hide_index=True)
        _deltas = [row['delta'] for row in result['rows'] if row.get('delta') not in (None, 0)]
        if _deltas:
            _b_high = sum(1 for d in _deltas if d > 0)
            _a_high = sum(1 for d in _deltas if d < 0)
            if _b_high > _a_high:
                st.caption(f'差值概览：**方案 B 更高**的指标 {_b_high} 项，方案 A 更高 {_a_high} 项；'
                           '注意「误差类指标越小越好，得分类指标越大越好」。')
            elif _a_high > _b_high:
                st.caption(f'差值概览：**方案 A 更高**的指标 {_a_high} 项，方案 B 更高 {_b_high} 项；'
                           '注意「误差类指标越小越好，得分类指标越大越好」。')
            else:
                st.caption(f'差值概览：方案 A 与方案 B 各有 {_a_high} 项更高；'
                           '注意「误差类指标越小越好，得分类指标越大越好」。')
        if not result['both_ok']:
            st.caption('有一方执行失败，失败侧的数字显示为 —，差值无法计算时同样显示 —。')

    fig_left, fig_right = st.columns(2)
    for column, branch, label in ((fig_left, first, 'A'), (fig_right, second, 'B')):
        with column:
            st.markdown(f'**方案 {label} 的图**')
            if branch['figures']:
                for index, path in enumerate(branch['figures'][:2]):
                    render_figure_card(path, Path(path).name, f'cmp_{label}_{index}')
            else:
                st.caption('这条链没有画图步骤，所以没有图。')

    with st.expander('两条链的执行轨迹'):
        for label, branch in (('A', first), ('B', second)):
            st.markdown(f'**方案 {label}**')
            if branch['trace']:
                st.dataframe(pd.DataFrame([{
                    '步骤': f"第 {t['step']} 步", '工具': t['name'], '编号': t['tool_id'],
                    '参数': cn_params(t['tool_id'], t['params']),
                    '状态': cn_value(t['status']), '说明': t['message'],
                } for t in branch['trace']]), hide_index=True)
            else:
                st.caption(branch['message'] or '没有执行轨迹')


def render_advice(advice: dict, key: str, compact: bool = False) -> None:
    """渲染数据集建议面板。

    compact=True 用于手动流程：只留一句话结论、带勾的推荐流程、下一步该做哪一步与两条注意，
    因为手动模式最需要回答的是"我现在该选哪个工具"。
    """
    st.write(advice['summary'])
    if compact:
        marks = []
        for item in advice['flow_items']:
            marks.append(f"{CHECK_ICON_SVG} {item['name']}" if item['done'] else item['name'])
        st.markdown('**推荐流程（' + CHECK_ICON_SVG + ' 表示已加入步骤链）**：' + ' → '.join(marks),
                    unsafe_allow_html=True)
        step = advice['next_step']
        if step:
            st.info(f"**下一步建议**：{step['name']}（{step['tool_id']}）—— {step['why']}",
                    icon=':material/arrow_forward:')
        else:
            st.success('推荐流程已全部加入步骤链，可以点「执行流程」看结果了。')
        for tip in advice['tips'][:2]:
            st.caption(f'· {tip}')
        return

    col_yes, col_no = st.columns(2)
    with col_yes:
        st.markdown('**可以做**')
        for item in advice['can_do']:
            st.write(f'- {item}')
    with col_no:
        st.markdown('**不建议做**')
        for item in advice['cant_do']:
            st.write(f'- {item}')
    st.markdown(f'**推荐流程**：{advice["flow"]}')
    if advice['tips']:
        st.markdown('**注意事项**')
        for tip in advice['tips']:
            st.write(f'- {tip}')
    st.markdown('**可以这么说（点右侧按钮自动填入下方输入框）**')
    for index, sentence in enumerate(advice['sentences']):
        col_text, col_use = st.columns([5, 1])
        col_text.write(f'{index + 1}. {sentence}')
        if col_use.button('用这句', key=f'{key}_advice_fill_{index}'):
            st.session_state['nl_text'] = sentence
            st.rerun()


def _upload_template_bytes() -> bytes:
    """上传面板的示例 CSV：字段简单，下载后可直接改数据练习上传。"""
    return ('年龄,月收入,城市,是否购买\n20,3000,北京,否\n30,5000,上海,是\n'
            '40,8000,深圳,是\n25,4200,北京,否\n35,6500,上海,是\n').encode('utf-8')


def _preview_badges(preview: pd.DataFrame, target_col: str) -> str:
    """上传预览的列类型与缺失徽标，帮助用户在入库前确认识别正确。"""
    badges = []
    for col in list(preview.columns)[:10]:
        series = preview[col]
        missing = int(series.isna().sum())
        if pd.api.types.is_numeric_dtype(series):
            cls, kind = 'num', '数值'
        else:
            cls, kind = 'text', '文本'
        label = f'{col} · {kind}'
        if missing:
            label += f' · 缺失 {missing}'
            cls = 'missing'
        if col == target_col:
            label += ' · 目标'
        badges.append(f'<span class="tag-badge {cls}">{html_lib.escape(label)}</span>')
    if len(preview.columns) > 10:
        badges.append(f'<span class="tag-badge">另有 {len(preview.columns) - 10} 列</span>')
    return '<div class="upload-hints">' + ''.join(badges) + '</div>'


def render_upload_panel() -> None:
    """主区上传面板：宽屏预览 CSV 前 5 行、推荐目标列与任务类型，确认后入库并自动切换。"""
    with st.container(border=True, key='upload_panel'):
        head_left, head_right = st.columns([5, 1])
        head_left.subheader('上传 CSV 数据集')
        if head_right.button('关闭', key='close_upload_panel', use_container_width=True):
            st.session_state.pop('show_upload_panel', None)
            st.rerun()
        hint_col, tpl_col = st.columns([4, 1.4], vertical_alignment='center')
        hint_col.markdown(
            '<div class="upload-hints">'
            '<span class="hint-chip">CSV 文件</span>'
            '<span class="hint-chip">UTF-8 / GBK 自动识别</span>'
            '<span class="hint-chip">首行需表头</span>'
            '<span class="hint-chip">至少 1 列特征 + 1 列目标</span>'
            '<span class="hint-chip">同内容自动去重</span></div>',
            unsafe_allow_html=True)
        tpl_col.download_button('下载示例 CSV 模板', _upload_template_bytes(),
                                file_name='上传示例模板.csv', mime='text/csv',
                                key='upload_template_dl', use_container_width=True)
        upload = st.file_uploader('选择 CSV 文件', type=['csv'], key='csv_upload')
        if upload is None:
            st.caption('选择 CSV 后先预览前 5 行、确认目标列与任务类型，再点「入库」；入库后自动切换到新数据集。')
            return
        content = upload.getvalue()
        if not content:
            st.warning('文件内容为空：请检查是否选到了 0 字节文件，或重新导出 CSV 后再上传。')
            return
        try:
            preview = _preview_frame(content)
        except Exception as exc:
            st.warning(f'预览失败：{exc}')
            st.caption('请检查：文件是否为 CSV、是否至少有表头一行、编码是否为 UTF-8 或 GBK。')
            return
        if preview.empty or preview.shape[1] < 2:
            st.warning('至少需要 1 列特征与 1 列目标（共 2 列）才能入库；请检查分隔符与表头。')
            return
        cols = list(preview.columns)
        recommended = cols[-1] if cols else ''
        left, right = st.columns([1.4, 1])
        with left:
            st.dataframe(preview.head(5), hide_index=True, use_container_width=True)
            st.caption(f'数据预览：前 5 行，共 {len(preview)} 行 × {len(preview.columns)} 列。')
            st.markdown(_preview_badges(preview, recommended), unsafe_allow_html=True)
        with right:
            no_target = '（不设目标列，按聚类处理）'
            target_pick = st.selectbox(
                f'目标列（推荐：{recommended}）', [no_target] + cols, index=len(cols),
                key='upload_target',
                help=f'分类/回归要指定目标列（默认推荐最后一列「{recommended}」）；纯聚类数据选第一项。')
            target = '' if target_pick == no_target else target_pick
            inferred = dataset_manager.infer_task_type(preview, target) if target else 'clustering'
            task_cn = TASK_LABEL.get(inferred, inferred)
            if target:
                st.caption(f'推荐目标列：`{recommended}`（最后一列，可改）；按当前选择推断任务：**{task_cn}**。')
            else:
                st.caption(f'不设目标列：导入后按 **{task_cn}** 处理，可做标准化、编码、聚类与画图。')
            override_labels = ['自动推断', '分类', '回归', '聚类']
            override_map = {'自动推断': None, '分类': 'classification',
                            '回归': 'regression', '聚类': 'clustering'}
            override_label = st.selectbox(
                '任务类型（可手动覆盖推断）', override_labels, index=0, key='upload_task_type',
                help='推断不准时可直接指定；不设目标列时固定按聚类处理。')
            override = override_map[override_label]
            name = st.text_input('数据集名称', value=Path(upload.name).stem, key='upload_name')
            st.caption('入库后会自动切换到这份数据；同内容 CSV 不会重复入库。')
            if st.button('入库', type='primary', key='do_upload', use_container_width=True):
                try:
                    record = dataset_manager.save_dataset(
                        content, upload.name, name, target,
                        task_type='clustering' if target == '' else override)
                except ValueError as exc:
                    # 同一份数据重复入库时，直接切到库里已有的那条，避免用户以为没成功
                    found = re.search(r'(u_[0-9a-f]+)', str(exc))
                    existing = next((item for item in dataset_manager.list_datasets()
                                     if found and item['dataset_id'] == found.group(1)), None)
                    if existing:
                        st.session_state['pending_dataset_label'] = label_of(existing)
                        st.session_state['flash_message'] = (
                            f"库中已有同内容数据「{dataset_manager.display_name(existing)}」，"
                            f"已切换到该数据集")
                        st.session_state.pop('show_upload_panel', None)
                        st.rerun()
                    else:
                        st.warning(f'未能入库：{exc}')
                        st.caption('请检查列名是否重复、CSV 是否能正常打开；也可先下载示例模板对照格式。')
                else:
                    st.session_state['pending_dataset_label'] = label_of(record)
                    st.session_state['flash_message'] = (
                        f"已入库并切换到：{dataset_manager.display_name(record)}"
                        f"（{TASK_LABEL.get(record['task_type'], record['task_type'])}）")
                    st.session_state.pop('show_upload_panel', None)
                    st.rerun()


boot()

# 数据集先加载，Hero 的「继续上次任务」、最近任务恢复与下拉选项都依赖同一份映射
items = sorted(dataset_manager.list_datasets(),
               key=lambda item: 0 if item['source'] == 'builtin' else 1)
if not items:
    st.error('没有可用数据集，请检查 data 目录或重新初始化。')
    st.stop()


def label_of(record: dict) -> str:
    """数据集下拉项的显示文本：前缀标出来源分组，入库后自动切换时复用同一格式。"""
    source = '内置' if record['source'] == 'builtin' else '上传'
    return (f"[{source}] {dataset_manager.display_name(record)}"
            f"（{TASK_LABEL.get(record['task_type'], record['task_type'])}，"
            f"{record['n_samples']} 行 × {record['n_features']} 特征）")


labels = {label_of(item): item for item in items}
history_items = run_history.load_history()


def _history_label(entry: dict) -> str | None:
    """历史任务对应数据集的当前下拉文本；数据集已被删除时返回 None。"""
    rec = next((it for it in items if it['dataset_id'] == entry.get('dataset_id')), None)
    return label_of(rec) if rec else None


def _restore_history_cb(entry: dict) -> None:
    """恢复最近任务：切回原数据集，重填步骤链或自然语言，并尽量切回原模式。"""
    target = _history_label(entry)
    if not target:
        st.session_state['flash_message'] = '这条历史任务使用的数据集已不存在，无法恢复。'
        return
    st.session_state['pending_dataset_label'] = target
    st.session_state['pending_restore'] = entry
    if entry.get('mode') in ('自然语言', '手动流程'):
        st.session_state['pending_mode'] = entry['mode']


# 顶部 Hero：品牌标签 + 标题 + 副标题 + 使用说明/最近任务弹层，保持首屏紧凑
with st.container(key='hero'):
    brand_col, help_col, recent_col = st.columns([5, 1, 1], vertical_alignment='center')
    with brand_col:
        st.markdown('<div class="hero-badge">AGENT WORKBENCH · 本地可运行 · 断网可用</div>',
                    unsafe_allow_html=True)
        st.title('基于智能体的数据挖掘自动化工具')
        st.caption('从意图解析、数据集检索到工具执行与解释，本地一站式完成；可选大模型增强。')
    with help_col:
        with st.popover('使用说明', use_container_width=True):
            st.markdown('**三步上手**')
            st.write('1. 左侧选数据集，或点「上传 CSV 数据集」先预览并入库。')
            st.write('2. 顶部选模式：新手用「自然语言」，熟悉后用「手动流程」编排工具。')
            st.write('3. 点「运行」或「执行流程」，在下方看结论、指标、图表并导出结果。')
            st.write('4. 切换到另一数据集时，当前步骤链与结果会清空，并给出确认提示。')
            st.divider()
            st.markdown('**常见问题**')
            st.caption('• 没有网络也能用：本地规则链路不联网；仅勾选大模型时访问在线接口。')
            st.caption('• 想保留当前流程：先在「流程文件」里下载或保存 JSON。')
            st.caption('• 出错怎么办：看红色提示里的原因与下一步建议，或点「撤销」恢复上一步。')
    with recent_col:
        with st.popover('最近任务', use_container_width=True):
            if not history_items:
                st.caption('还没有运行记录。成功或失败的分析任务会保存在 outputs/history.json，最多 15 条。')
            else:
                st.caption('最多展示最近 3 条，点击即可恢复数据集、步骤链或文字草稿。')
                for _idx, _entry in enumerate(history_items[:3]):
                    _mode_cn = _entry.get('mode', '')
                    _status_cn = '成功' if _entry.get('status') == 'success' else '失败'
                    _time = (_entry.get('timestamp') or _entry.get('time') or '')[5:16].replace('T', ' ')
                    _avail = _history_label(_entry) is not None
                    st.markdown(
                        f'<div class="recent-card"><div>'
                        f'<strong>{html_lib.escape(_short(_entry.get("dataset_name", "未知数据集"), 16))}</strong>'
                        f'<span class="status-pill {"status-ok" if _entry.get("status") == "success" else "status-err"}">'
                        f'{_status_cn}</span>'
                        f'<div class="recent-meta">{html_lib.escape(_mode_cn)} · {html_lib.escape(_time)}</div>'
                        f'<div class="recent-meta">{html_lib.escape(_short(_entry.get("text", ""), 28))}</div>'
                        f'</div></div>',
                        unsafe_allow_html=True)
                    st.button('恢复这个任务', key=f'recent_restore_{_idx}', use_container_width=True,
                              disabled=not _avail,
                              on_click=_restore_history_cb, args=(_entry,))
                    if not _avail:
                        st.caption('原数据集已删除，无法恢复。')

    if not st.session_state.get('guide_dismissed'):
        guide_col, dismiss_col = st.columns([9, 1], vertical_alignment='center')
        guide_col.markdown(
            '<div class="guide-strip">'
            '<span class="guide-step"><span class="guide-num">1</span>左侧选数据集或上传 CSV</span>'
            '<span class="guide-step"><span class="guide-num">2</span>顶部选自然语言 / 手动流程</span>'
            '<span class="guide-step"><span class="guide-num">3</span>说一句话或编排步骤后运行</span>'
            '<span class="guide-note">首次运行成功后自动收起</span></div>',
            unsafe_allow_html=True)
        dismiss_col.button('收起', key='dismiss_guide', use_container_width=False,
                           on_click=_dismiss_guide_cb)

    if history_items:
        _last = history_items[0]
        if _history_label(_last) is not None:
            _last_status = '成功' if _last.get('status') == 'success' else '失败'
            st.button(
                f"继续上次任务：{_short(_last.get('dataset_name', '未知数据集'), 14)}"
                f" · {_last.get('mode', '')} · {_last_status}",
                key='continue_last_task', use_container_width=True, icon=':material/history:',
                on_click=_restore_history_cb, args=(_last,),
                help='恢复上一次运行的数据集、步骤链或自然语言文字，不会自动重新运行。')

# URL 里的 ds 参数只在会话首次打开时回填，之后以用户选择为准
try:
    _qp_ds = st.query_params.get('ds')
    if _qp_ds and 'dataset_label' not in st.session_state:
        _match = next((lbl for lbl, it in labels.items() if it['dataset_id'] == _qp_ds), None)
        if _match:
            st.session_state['dataset_label'] = _match
except Exception:
    pass

# 入库后的自动切换与提示：必须在 selectbox 实例化之前写入 widget 状态，
# 否则 Streamlit 会抛 "cannot be set after the widget is instantiated"
pending_label = st.session_state.pop('pending_dataset_label', None)
if st.session_state.pop('reset_dataset_label', False):
    # 删除数据集后旧的下拉值已失效，必须在 selectbox 实例化之前清掉
    st.session_state.pop('dataset_label', None)
if pending_label and pending_label in labels:
    st.session_state['dataset_label'] = pending_label
flash_message = st.session_state.pop('flash_message', None)

# 上传面板放在主区，预览表格才有足够宽度；侧栏只保留入口按钮
if st.session_state.get('show_upload_panel'):
    render_upload_panel()


def _dataset_pick_changed() -> None:
    """下拉切换数据集时，如已有流程/结果先回弹原选项并请求确认，避免误清空。"""
    new_label = st.session_state.get('dataset_label')
    new_item = labels.get(new_label)
    old_id = st.session_state.get('active_dataset_id')
    if new_item and old_id and new_item['dataset_id'] != old_id and _has_work_content():
        prev_label = st.session_state.get('_active_dataset_label')
        if prev_label in labels:
            st.session_state['dataset_label'] = prev_label
        st.session_state['pending_switch_label'] = new_label
        st.session_state['confirm_switch_dataset'] = True
    else:
        st.session_state.pop('confirm_switch_dataset', None)
        st.session_state.pop('pending_switch_label', None)


st.sidebar.markdown('<div class="side-title">数据</div>', unsafe_allow_html=True)
chosen_label = st.sidebar.selectbox(
    '数据集', list(labels.keys()), key='dataset_label', on_change=_dataset_pick_changed,
    help='下拉项按「[内置]/[上传] · 名称 · 任务类型 · 行列数」展示；完整名称见侧栏当前数据集说明。')
meta = labels[chosen_label]
dataset_id = meta['dataset_id']

# 换了数据集就把上一个数据集留下的步骤链、结果与列名勾选清掉，避免串味
switched_dataset = False
if st.session_state.get('active_dataset_id') != dataset_id:
    switched_dataset = st.session_state.get('active_dataset_id') is not None
    st.session_state['active_dataset_id'] = dataset_id
    st.session_state['_active_dataset_label'] = chosen_label
    if switched_dataset:
        reset_page_state()
        # 入库/重命名已经带了更具体的提示，就不要用通用「已切换」把它盖掉
        if not flash_message:
            flash_message = (f"已切换到「{dataset_manager.display_name(meta)}」："
                             f"上一个数据集的步骤链与结果已清空。")
    st.session_state.pop('confirm_switch_dataset', None)
    st.session_state.pop('pending_switch_label', None)
_set_query_state('ds', dataset_id)

df = _load_frame(dataset_id, meta.get('checksum', ''))

# 从历史任务恢复：在这里（radio/textarea 实例化之前）写回状态
_pending_restore = st.session_state.pop('pending_restore', None)
if _pending_restore:
    _entry = _pending_restore
    if _entry.get('mode') in ('自然语言', '手动流程'):
        st.session_state['mode'] = _entry['mode']
    _text = _entry.get('text', '')
    st.session_state['nl_text'] = _text
    st.session_state['last_nl_text'] = _text
    _steps = _entry.get('steps') or []
    st.session_state['steps'] = [{'tool_id': s['tool_id'], 'params': dict(s.get('params', {}))}
                                 for s in _steps if isinstance(s, dict) and s.get('tool_id')]
    st.session_state['manual_result'] = None
    st.session_state['agent_result'] = None
    st.session_state['plan_reasons'] = None
    st.session_state['editing_step'] = None
    _kind = '步骤链' if _entry.get('mode') == '手动流程' else '文字草稿'
    flash_message = (f"已恢复上次任务：{_short(_entry.get('dataset_name', ''), 14)} · "
                     f"{_entry.get('mode', '')}（{_kind}），点运行即可重新执行。")

with st.sidebar:
    if flash_message:
        st.toast(flash_message)
    st.markdown(
        f'<div class="recent-meta">当前数据集：'
        f'<strong>{html_lib.escape(dataset_manager.display_name(meta))}</strong></div>',
        unsafe_allow_html=True)
    _query = st.text_input('快速查找（Ctrl/Cmd+K）', key='quick_search',
                           placeholder='搜工具 / 数据集 / 历史任务').strip()
    if _query:
        _q = _query.lower()
        _tool_hits = [t for t in list_tools() if _q in f'{t.tool_id} {t.name} {t.description}'.lower()][:4]
        _dataset_hits = [it for it in items
                         if _q in f"{it['name']} {it['dataset_id']} {it['task_type']}".lower()][:3]
        _history_hits = [hit for hit in history_items
                         if _q in f"{hit.get('dataset_name', '')} {hit.get('text', '')}".lower()][:3]
        if _tool_hits:
            st.caption('工具（到「手动流程」按编号搜索）')
            st.markdown('\n'.join(f'- `{t.tool_id}` {t.name}' for t in _tool_hits))
        if _dataset_hits:
            st.caption('数据集（在左侧下拉切换）')
            st.markdown('\n'.join(f"- {_short(it['name'], 22)} · {TASK_LABEL.get(it['task_type'], it['task_type'])}"
                                  for it in _dataset_hits))
        if _history_hits:
            st.caption('历史任务（在顶部「最近任务」恢复）')
            st.markdown('\n'.join(f"- {_short(hit.get('dataset_name', ''), 16)} · "
                                  f"{_short(hit.get('text', ''), 24)}" for hit in _history_hits))
        if not (_tool_hits or _dataset_hits or _history_hits):
            st.caption('没有找到匹配项，换个关键词试试（如「分类」「缺失」「T05」）。')

    st.markdown('<div class="side-title">操作</div>', unsafe_allow_html=True)
    if st.button('上传 CSV 数据集', key='sidebar_upload', use_container_width=True,
                 icon=':material/upload_file:',
                 help='打开主区上传面板：预览前 5 行、确认目标列与任务类型后入库。'):
        st.session_state['show_upload_panel'] = not st.session_state.get('show_upload_panel', False)
        st.rerun()
    st.markdown('<div class="side-title">管理</div>', unsafe_allow_html=True)
    with st.expander('管理数据集'):
        uploads = [item for item in items if item['source'] == 'upload']
        st.caption(f'内置数据集 {len(items) - len(uploads)} 份（只读，不可删除），上传数据集 {len(uploads)} 份。')
        if not uploads:
            st.caption('还没有上传的数据集。上传并入库后可以在这里重命名或删除。')
        else:
            pick = st.selectbox('选择上传数据集', [label_of(item) for item in uploads], key='manage_pick')
            record = next(item for item in uploads if label_of(item) == pick)
            new_name = st.text_input('重命名为', value=dataset_manager.display_name(record),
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
            if record['dataset_id'] == dataset_id:
                st.warning('这份数据正在使用中：删除后会自动切到下拉列表里的第一份数据，并清空当前流程与结果。')
            _hist_uses = sum(1 for hit in history_items if hit.get('dataset_id') == record['dataset_id'])
            if _hist_uses:
                st.caption(f'历史记录里有 {_hist_uses} 条引用这份数据，删除后这些记录将无法恢复。')
            confirm = st.checkbox('我确认删除这份数据（连同对应 CSV 文件）',
                                  key=f"confirm_del_{record['dataset_id']}")
            if col_d.button('删除', disabled=not confirm):
                if dataset_manager.delete_dataset(record['dataset_id']):
                    st.session_state['reset_dataset_label'] = True
                    st.session_state['manual_result'] = None
                    st.session_state['agent_result'] = None
                    st.session_state['flash_message'] = f"已删除：{dataset_manager.display_name(record)}"
                    st.rerun()
    st.caption('当前数据集概况')
    st.markdown(_dataset_chips(df, meta), unsafe_allow_html=True)
    st.markdown('<div class="side-title">维护</div>', unsafe_allow_html=True)
    # 重置放在侧栏最底部，降低误触；有流程/结果时二次确认，并保留一次撤销窗口
    if st.session_state.get('confirm_reset'):
        st.warning('确认清空当前步骤链与结果？数据集选择会保留。')
        col_yes, col_no = st.columns(2)
        if col_yes.button('确认重置', key='confirm_reset_yes', use_container_width=True):
            _payload = _capture_page_state()
            reset_page_state()
            _push_undo('已清空当前步骤链与结果', _payload)
            st.session_state['flash_message'] = '已重置：步骤链与结果已清空，可以重新开始。'
            st.rerun()
        if col_no.button('取消', key='confirm_reset_no', use_container_width=True):
            st.session_state.pop('confirm_reset', None)
            st.rerun()
    elif st.button('重置当前流程', key='sidebar_reset', use_container_width=True,
                   icon=':material/restart_alt:',
                   help='清空步骤链、工具参数与上一次结果，回到干净状态；数据集选择保留。'):
        if _has_work_content():
            st.session_state['confirm_reset'] = True
        else:
            reset_page_state()
            st.session_state['flash_message'] = '已重置：步骤链与结果已清空，可以重新开始。'
        st.rerun()

# 主区顶部显眼位置切模式；按钮请求切换时先写回 widget 状态，再实例化 radio
pending_mode = st.session_state.pop('pending_mode', None)
if pending_mode:
    st.session_state['mode'] = pending_mode
_prev_mode = st.session_state.get('last_mode')
with st.container(border=True, key='mode_bar'):
    mode_col, info_col, switch_col = st.columns([1.15, 2.1, 0.75], vertical_alignment='center')
    with mode_col:
        mode = st.radio('工作模式', ['自然语言', '手动流程'], horizontal=True, key='mode',
                        help='新手推荐「自然语言」：说一句话自动完成；'
                             '「手动流程」可以自己挑选和编排每个工具。')
        st.markdown('<div class="mode-subhint">自然语言 = 一句话自动完成；手动流程 = 自己挑工具、调参数。</div>',
                    unsafe_allow_html=True)
    with info_col:
        _task_cn = TASK_LABEL.get(meta['task_type'], meta['task_type'])
        _source_cn = '内置' if meta['source'] == 'builtin' else '上传'
        if (st.session_state.get('manual_result') or {}).get('status') == 'success' or \
                (st.session_state.get('agent_result') or {}).get('status') == 'success':
            _status_cls, _status_text = 'status-ok', '最近成功'
        elif (st.session_state.get('manual_result') or {}).get('status') == 'error' or \
                (st.session_state.get('agent_result') or {}).get('status') == 'error':
            _status_cls, _status_text = 'status-err', '最近失败'
        elif st.session_state.get('steps'):
            _status_cls, _status_text = 'status-idle', f"已编排 {len(st.session_state['steps'])} 步"
        elif st.session_state.get('nl_text', '').strip():
            _status_cls, _status_text = 'status-idle', '草稿待运行'
        else:
            _status_cls, _status_text = 'status-idle', '未运行'
        st.markdown(
            f'<div class="mode-context"><span>当前数据集</span>'
            f'<strong>{html_lib.escape(_short(dataset_manager.display_name(meta), 20))}</strong>'
            f'<span class="ctx-tag">{_source_cn}</span>'
            f'<span class="ctx-tag">{_task_cn}</span>'
            f'<span class="status-pill {_status_cls}">{_status_text}</span></div>',
            unsafe_allow_html=True)
    with switch_col:
        with st.popover('切换', icon=':material/swap_horiz:', use_container_width=True):
            st.caption('快速切换数据集；不做任务也能找回最近记录。')
            quick_choice = st.selectbox('选择数据集', list(labels.keys()), key='quick_dataset_pick')
            if st.button('切换数据集', key='quick_switch_btn', use_container_width=True):
                if quick_choice != chosen_label:
                    if _has_work_content():
                        st.session_state['pending_switch_label'] = quick_choice
                        st.session_state['confirm_switch_dataset'] = True
                    else:
                        st.session_state['pending_dataset_label'] = quick_choice
                    st.rerun()
                st.caption('已经是当前数据集。')

_mode_switched = bool(_prev_mode and _prev_mode != mode)
if _mode_switched and _has_work_content():
    st.toast(f'已切换到「{mode}」：步骤链与上次结果已保留。')
st.session_state['last_mode'] = mode
_set_query_state('mode', mode)

# 切换数据集前的二次确认条：确认后才真正清空流程与结果
if st.session_state.get('confirm_switch_dataset'):
    _target_lbl = st.session_state.get('pending_switch_label')
    _target_meta = labels.get(_target_lbl)
    if _target_meta:
        with st.container(key='switch_confirm'):
            st.warning(
                f"切换到「{dataset_manager.display_name(_target_meta)}」会清空当前步骤链、结果与文字草稿。"
                "需要保留的话，先取消并在「流程文件」里下载 JSON。")
            _c_yes, _c_no = st.columns(2)
            if _c_yes.button('确认切换', key='confirm_switch_yes', use_container_width=True, type='primary'):
                st.session_state['pending_dataset_label'] = _target_lbl
                st.session_state['flash_message'] = (
                    f"已切换到「{dataset_manager.display_name(_target_meta)}」："
                    "上一个数据集的步骤链与结果已清空。")
                st.session_state.pop('confirm_switch_dataset', None)
                st.session_state.pop('pending_switch_label', None)
                st.rerun()
            if _c_no.button('取消切换', key='confirm_switch_no', use_container_width=True):
                st.session_state.pop('confirm_switch_dataset', None)
                st.session_state.pop('pending_switch_label', None)
                st.rerun()
    else:
        st.session_state.pop('confirm_switch_dataset', None)

# 删除/清空步骤后的撤销窗口：只保留最近一次操作
_undo = st.session_state.get('undo_action')
if _undo:
    _u_cols = st.columns([5, 1, 1], vertical_alignment='center')
    _u_cols[0].markdown(f'<div class="undo-strip">{html_lib.escape(_undo["message"])}</div>',
                        unsafe_allow_html=True)
    if _u_cols[1].button('撤销', key='undo_btn', use_container_width=True):
        for _k, _v in _undo['payload'].items():
            st.session_state[_k] = _v
        st.session_state['undo_action'] = None
        st.session_state['confirm_clear_steps'] = False
        st.session_state['confirm_reset'] = None
        st.session_state['editing_step'] = None
        st.session_state['flash_message'] = '已撤销上一步操作。'
        st.rerun()
    if _u_cols[2].button('忽略', key='undo_dismiss', use_container_width=True):
        st.session_state['undo_action'] = None
        st.rerun()

# 模式切换（自然语言 ↔ 手动流程）时保留滚动位置，减少跳回顶部的割裂感
_ux_script(
    "try{var d=window.parent.document;var s=d.querySelector('section[data-testid=\"stMain\"]');"
    "if(s){if(!s.__amScrollBound){s.__amScrollBound=true;"
    "s.addEventListener('scroll',function(){try{sessionStorage.setItem('am_scroll',String(s.scrollTop));}catch(e){}},{passive:true});}"
    f"if({'true' if _mode_switched else 'false'}){{setTimeout(function(){{"
    "var v=sessionStorage.getItem('am_scroll');if(v!==null){s.scrollTop=Number(v)||0;}},280);}}}}"
    "}catch(e){}")

if mode == '手动流程':
    manual_advice = get_advice(meta, [s['tool_id'] for s in st.session_state['steps']])
    task_cn = TASK_LABEL.get(meta['task_type'], meta['task_type'])
    flow_line = ' → '.join(item['name'] for item in manual_advice.get('flow_items', [])) or manual_advice.get('flow', '')
    st.caption(f"**数据诊断**：{task_cn}数据；推荐流程：{flow_line}。")
    with st.expander('完整数据诊断（本地规则，不联网）', expanded=False,
                     icon=':material/insights:'):
        render_advice(manual_advice, 'manual', compact=True)
    # 左栏挑工具、填参数、管流程文件；右栏看步骤链、执行并展示结果
    left, right = st.columns([1, 1.2])
    with left:
        with st.container(key='manual_tools_panel'):
            st.subheader('选择工具')
            next_step = manual_advice.get('next_step')
            if next_step:
                if st.button(f"＋ 推荐下一步：{next_step['name']}（{next_step['tool_id']}）",
                             key='add_next_step', use_container_width=True, help=next_step['why']):
                    plan = _recommended_plan(meta)
                    matched = next((s for s in plan.get('steps', []) if s['tool_id'] == next_step['tool_id']), None)
                    if matched:
                        next_params = dict(matched['params'])
                    else:
                        next_params = {p.name: p.default for p in get_spec(next_step['tool_id']).params
                                       if p.default is not None}
                    st.session_state['steps'].append({'tool_id': next_step['tool_id'], 'params': next_params})
                    st.session_state['flash_step_message'] = (
                        f"已加入推荐下一步：{get_spec(next_step['tool_id']).name}（{next_step['tool_id']}）")
                    st.rerun()
                st.caption(next_step['why'])
            st.caption('顺序建议：先「① 准备数据」→ 再「② 分类」/「③ 回归」/「④ 聚类」→ 接着「⑤ 评估」→ 最后「⑥ 画图」。'
                       '不知道怎么选？直接点右侧「一键填入推荐流程」。')
            _tool_q = st.text_input('搜索工具（编号或名称）', key='manual_tool_search',
                                    placeholder='例如：缺失、标准化、T05').strip()
            category = st.selectbox('工具类别（按流程顺序排列）', list(CATEGORY_OPTIONS.keys()))
            if _tool_q:
                _q_low = _tool_q.lower()
                tools = [t for t in list_tools()
                         if _q_low in f'{t.tool_id} {t.name} {t.description}'.lower()]
                st.caption(f'当前在全部分类中搜索「{_tool_q}」，找到 {len(tools)} 个工具；清空搜索恢复按分类筛选。')
            else:
                tools = list_tools(CATEGORY_OPTIONS[category])
            tool_labels = {f'{t.tool_id} {t.name}': t for t in tools}
            tool_pick = st.selectbox('具体工具', list(tool_labels.keys()) if tools else ['无'],
                                     help='显示「编号 + 名称」；选中后下方有白话说明与参数，选好点「加入步骤」。')
            if tools:
                spec = tool_labels[tool_pick]
                with st.container(key='tool_info'):
                    st.caption(f'**工具编号**：{spec.tool_id}（写实验报告时按编号对照）')
                    st.caption(f'**工具说明**：{spec.description}')
                    if spec.tool_id in TOOL_PLAIN:
                        st.caption(f'**什么时候用**：{TOOL_PLAIN[spec.tool_id]}')
                    _cat_label = next((k for k, v in CATEGORY_OPTIONS.items() if v == spec.category), '')
                    _outs = '、'.join(OUTPUT_CN.get(x, x) for x in spec.outputs) or '无额外输出'
                    st.caption(f'**输入**：{INPUT_CN.get(spec.inputs, spec.inputs)} ｜ '
                               f'**输出**：{_outs} ｜ **建议位置**：{_cat_label or "按需加入"}')
                params = {}
                advanced_params = []
                for param in spec.params:
                    if f'{spec.tool_id}.{param.name}' in ADVANCED_PARAMS:
                        advanced_params.append(param)
                    else:
                        params[param.name] = _render_param_widget(param, spec, meta, df)
                if advanced_params:
                    with st.expander('高级参数（一般保持默认即可）', expanded=False):
                        for param in advanced_params:
                            params[param.name] = _render_param_widget(param, spec, meta, df)
                if st.button('加入步骤'):
                    st.session_state['steps'].append({'tool_id': spec.tool_id, 'params': params})
                    st.success(f'已加入 {spec.name}（{spec.tool_id}）')
            st.divider()
            with st.expander('流程文件（保存 / 下载 / 加载）', expanded=False,
                             icon=':material/folder_open:'):
                st.caption('把当前步骤链保存为 JSON 方便复现实验；也可以加载之前保存的流程继续修改。')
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
                    try:
                        data = json.loads(flow_file.getvalue().decode('utf-8'))
                        loaded_steps = data.get('steps', [])
                        if not isinstance(loaded_steps, list):
                            raise ValueError('JSON 里的 steps 不是列表')
                        st.session_state['steps'] = loaded_steps
                        st.session_state['plan_reasons'] = None
                        st.session_state['manual_result'] = None
                        st.success('已加载流程')
                    except Exception as exc:
                        st.warning(f'加载失败：{exc}。请确认选择的是本工具导出的 flow.json。')

    with right:
        with st.container(key='manual_steps_panel'):
            flash_step = st.session_state.pop('flash_step_message', None)
            if flash_step:
                st.success(flash_step)

            st.subheader('步骤链')
            steps = st.session_state['steps']

            def remove_step(index: int) -> None:
                """按当前列表下标精确删除，并记录删掉的是哪一步，便于核对。"""
                removed = st.session_state['steps'].pop(index)
                st.session_state['flash_step_message'] = (
                    f'已删除第 {index + 1} 步：{get_spec(removed["tool_id"]).name}（{removed["tool_id"]}）')

            def _push_steps_undo(message: str) -> None:
                """记录步骤链操作前的状态，供顶部「撤销」恢复。"""
                _push_undo(message, _capture_page_state())

            if steps:
                st.caption('每张卡片是一步：可上移 / 下移 / 原地编辑参数 / 删除；改动后都可在顶部撤销。')
                for index, step in enumerate(list(steps)):
                    spec = get_spec(step['tool_id'])
                    with st.container(border=True, key=f'step_card_{index}'):
                        card_head, card_badge = st.columns([5, 1], vertical_alignment='center')
                        card_head.markdown(
                            f'<div class="step-card-title"><span class="step-index">第 {index + 1} 步</span>'
                            f'<strong>{html_lib.escape(spec.name)}</strong>'
                            f'<code>{spec.tool_id}</code></div>', unsafe_allow_html=True)
                        card_badge.markdown(
                            f'<div style="text-align:right"><span class="step-badge">{spec.priority}</span></div>',
                            unsafe_allow_html=True)
                        st.caption(TOOL_PLAIN.get(spec.tool_id, spec.description))
                        st.caption(f'**参数**：{cn_params(spec.tool_id, step["params"])}')
                        act_up, act_down, act_edit, act_del = st.columns(4)
                        if act_up.button('上移', key=f'move_up_{index}', disabled=index == 0,
                                         use_container_width=True):
                            _push_steps_undo(f'已上移第 {index + 1} 步')
                            steps[index - 1], steps[index] = steps[index], steps[index - 1]
                            st.session_state['editing_step'] = None
                            st.rerun()
                        if act_down.button('下移', key=f'move_down_{index}', disabled=index == len(steps) - 1,
                                           use_container_width=True):
                            _push_steps_undo(f'已下移第 {index + 1} 步')
                            steps[index + 1], steps[index] = steps[index], steps[index + 1]
                            st.session_state['editing_step'] = None
                            st.rerun()
                        if act_edit.button('编辑' if st.session_state.get('editing_step') != index else '收起编辑',
                                           key=f'edit_step_{index}', use_container_width=True):
                            for _edit_key in [k for k in list(st.session_state.keys())
                                              if k.startswith(f'edit_{index}_')]:
                                st.session_state.pop(_edit_key, None)
                            st.session_state['editing_step'] = (
                                None if st.session_state.get('editing_step') == index else index)
                            st.rerun()
                        if act_del.button(f'删第 {index + 1} 步', key=f'del_step_{index}',
                                          help=f'删除第 {index + 1} 步：{spec.name}（{spec.tool_id}）',
                                          use_container_width=True):
                            _push_steps_undo(f'已删除第 {index + 1} 步：{spec.name}（{spec.tool_id}）')
                            remove_step(index)
                            st.session_state['editing_step'] = None
                            st.rerun()
                        if st.session_state.get('editing_step') == index:
                            with st.container(key=f'edit_step_box_{index}'):
                                st.caption('原地修改参数：保存后只替换这一步，其它步骤保持不变。')
                                edit_params = {}
                                for param in spec.params:
                                    edit_params[param.name] = _render_param_widget(
                                        param, spec, meta, df, key_prefix=f'edit_{index}_',
                                        current_params=step.get('params', {}))
                                save_col, cancel_col = st.columns(2)
                                if save_col.button('保存修改', key=f'save_edit_{index}', type='primary',
                                                   use_container_width=True):
                                    _push_steps_undo(f'已更新第 {index + 1} 步参数')
                                    st.session_state['steps'][index] = {
                                        'tool_id': step['tool_id'], 'params': edit_params}
                                    st.session_state['editing_step'] = None
                                    st.session_state['flash_step_message'] = (
                                        f'已更新第 {index + 1} 步：{spec.name}（{spec.tool_id}）的参数')
                                    st.rerun()
                                if cancel_col.button('取消修改', key=f'cancel_edit_{index}',
                                                     use_container_width=True):
                                    st.session_state['editing_step'] = None
                                    st.rerun()
            else:
                with st.container(border=True, key='empty_steps'):
                    st.markdown('**还没有步骤**')
                    st.caption('可以一键生成推荐流程并直接执行；也可以让智能体用一句话自动完成，'
                               '或在左侧挑选工具逐步加入。')
                    col_auto, col_nl = st.columns(2)
                    if col_auto.button('一键生成推荐流程并执行', type='primary', key='auto_plan_run',
                                       use_container_width=True):
                        plan = _recommended_plan(meta)
                        if plan['supported']:
                            st.session_state['steps'] = [
                                {'tool_id': s['tool_id'], 'params': dict(s['params'])} for s in plan['steps']]
                            st.session_state['plan_reasons'] = plan['reasons']
                            st.session_state['manual_result'] = _run_manual_pipeline(
                                dataset_id, st.session_state['steps'])
                            st.rerun()
                        else:
                            st.session_state['plan_reasons'] = plan['reasons']
                            st.warning(plan['reasons'][0] + '。可以改用聚类或画图工具分析这份数据。')
                    if col_nl.button('改用一句话自动完成', key='empty_to_nl', use_container_width=True):
                        st.session_state['pending_mode'] = '自然语言'
                        st.rerun()
            if meta['task_type'] == 'classification':
                has_cv = any(step['tool_id'] == 'T25' for step in st.session_state['steps'])
                cv_help = ('步骤链里已经有交叉验证了，无需重复添加；'
                           '它与「训练测试划分 + 混淆矩阵」是两种做法，放在后面并列对照即可。'
                           if has_cv else
                           '把数据轮换切成 5 折、每折轮流当测试集，输出均值±标准差；'
                           '它与「训练测试划分 + 混淆矩阵」是两种做法，放在后面并列对照即可。')
                if st.button('＋ 加一步交叉验证（看指标稳不稳）', disabled=has_cv, help=cv_help):
                    # 按钮点击后到 rerun 之间仍可能被连点，追加前再判一次，保证最多一条
                    if not any(step['tool_id'] == 'T25' for step in st.session_state['steps']):
                        _push_steps_undo('已加入交叉验证步骤')
                        st.session_state['steps'].append(
                            {'tool_id': 'T25', 'params': {'algo': 'T10', 'folds': 5,
                                                          'stratify': True, 'random_state': 42}})
                    st.rerun()
            if steps:
                _precheck_missing = _needed_preprocess_steps(df, meta, st.session_state['steps'])
                if _precheck_missing:
                    _pre_names = ' + '.join(
                        f"{get_spec(s['tool_id']).name}（{s['tool_id']}）" for s in _precheck_missing)
                    st.caption(f'执行前预检：当前数据还缺 {_pre_names}；直接执行可能报错，'
                               '失败后也可点「自动补齐预处理并重新执行」。')
                col_rec, col_clear, col_run = st.columns([1.6, 1, 1])
                if col_rec.button('一键填入推荐流程', help='按当前数据集的任务类型，重新生成完整推荐步骤链'):
                    plan = _recommended_plan(meta)
                    if plan['supported']:
                        _push_steps_undo('已填入推荐流程')
                        st.session_state['steps'] = [
                            {'tool_id': s['tool_id'], 'params': dict(s['params'])} for s in plan['steps']]
                        st.session_state['plan_reasons'] = plan['reasons']
                        st.session_state['manual_result'] = None
                        st.session_state['editing_step'] = None
                        st.rerun()
                    else:
                        st.session_state['plan_reasons'] = plan['reasons']
                        st.warning(plan['reasons'][0] + '。可以改用聚类或画图工具分析这份数据。')
                if col_clear.button('清空步骤'):
                    if st.session_state.get('confirm_clear_steps'):
                        _push_steps_undo('已清空全部步骤')
                        st.session_state['steps'] = []
                        st.session_state['plan_reasons'] = None
                        st.session_state['confirm_clear_steps'] = False
                        st.session_state['editing_step'] = None
                        st.rerun()
                    else:
                        st.session_state['confirm_clear_steps'] = True
                        st.rerun()
                if col_run.button('执行流程', type='primary'):
                    # 执行过程由 _run_manual_pipeline 内的 st.status 显示进度与耗时；
                    # 不阻止缺预处理的执行，确保失败后能给出「自动补齐」的修复路径
                    st.session_state['manual_result'] = _run_manual_pipeline(dataset_id, steps)
                if st.session_state.get('confirm_clear_steps'):
                    st.warning('确认清空全部步骤？清空后可在上方撤销窗口恢复。')
                    cc_yes, cc_no = st.columns(2)
                    if cc_yes.button('确认清空', key='confirm_clear_yes', use_container_width=True):
                        _push_steps_undo('已清空全部步骤')
                        st.session_state['steps'] = []
                        st.session_state['plan_reasons'] = None
                        st.session_state['confirm_clear_steps'] = False
                        st.session_state['editing_step'] = None
                        st.rerun()
                    if cc_no.button('取消清空', key='confirm_clear_no', use_container_width=True):
                        st.session_state['confirm_clear_steps'] = False
                        st.rerun()
            reasons = st.session_state.get('plan_reasons')
            if reasons:
                with st.expander('推荐流程的理由（每一步为什么这么排）', expanded=False):
                    for r in reasons:
                        st.write(f'- {r}')
            manual_result = st.session_state.get('manual_result')
            if manual_result and manual_result.get('status') != 'success':
                error_text = manual_result.get('message', '')
                missing_steps = _needed_preprocess_steps(df, meta, st.session_state['steps'])
                if missing_steps and any(k in error_text for k in ('非数值', '文字', '缺失', '空值', 'NaN', '类别编码')):
                    names = ' + '.join(f"{get_spec(s['tool_id']).name}（{s['tool_id']}）" for s in missing_steps)
                    st.warning(f'这份数据还缺预处理：{names}。可以一键补到步骤链最前面并重新执行。')
                    if st.button('自动补齐预处理并重新执行', type='primary', key='auto_fix_preprocess'):
                        _push_undo('已在最前面补齐预处理步骤', _capture_page_state())
                        st.session_state['steps'] = missing_steps + st.session_state['steps']
                        st.session_state['manual_result'] = _run_manual_pipeline(
                            dataset_id, st.session_state['steps'])
                        st.rerun()
    render_result(manual_result, 'manual')
    st.divider()

    def _snapshot(chain: list[dict]) -> list[dict]:
        """复制一份步骤链存成分支，避免后续改动把已存的方案一起改掉。"""
        return [{'tool_id': step['tool_id'], 'params': dict(step['params'])} for step in chain]

    stored = st.session_state.get('compare_result')
    with st.expander('分支对比：同一份数据上比两条流程', expanded=bool(stored),
                     icon=':material/compare_arrows:'):
        st.caption('把两条步骤链分别存成方案 A / B，再点「对比 A 与 B」，两边指标与图会并排给出，'
                   '并算出「方案 B − 方案 A」的差值。典型用法：A 先标准化，B 不标准化，直接看标准化值多少分。')
        col_save_a, col_save_b = st.columns(2)
        if col_save_a.button('把当前步骤链存为方案 A', disabled=not st.session_state['steps'], key='save_branch_a'):
            st.session_state['branch_a'] = _snapshot(st.session_state['steps'])
            st.session_state['flash_step_message'] = '已把当前步骤链存为方案 A'
            st.rerun()
        if col_save_b.button('把当前步骤链存为方案 B', disabled=not st.session_state['steps'], key='save_branch_b'):
            st.session_state['branch_b'] = _snapshot(st.session_state['steps'])
            st.session_state['flash_step_message'] = '已把当前步骤链存为方案 B'
            st.rerun()

        for label, state_key in (('A', 'branch_a'), ('B', 'branch_b')):
            chain = st.session_state.get(state_key)
            text = (' → '.join(get_spec(s['tool_id']).name for s in chain)) if chain else '未保存'
            st.caption(f'方案 {label}（{len(chain) if chain else 0} 步）：{text}')

        branch_a = st.session_state.get('branch_a')
        branch_b = st.session_state.get('branch_b')
        if st.button('对比 A 与 B', type='primary',
                     disabled=not (branch_a and branch_b)):
            st.session_state['compare_result'] = compare_core.compare(dataset_id, branch_a, branch_b)
            st.session_state['cmp_dataset'] = dataset_id
            st.rerun()

        result_cmp = st.session_state.get('compare_result')
        if result_cmp:
            if st.session_state.get('cmp_dataset') != dataset_id:
                st.warning('下面这份对比来自之前选中的数据集；换了数据集请重新点「对比 A 与 B」。')
            render_compare(result_cmp)

else:
    # 自然语言模式：一句话交给执行器完成「解析意图 → 找数据集 → 选工具 → 执行 → 解释」
    with st.container(key='nl_composer'):
        st.subheader('用一句话描述任务（新手推荐）')
        st.caption('直接说你想要什么结果（分类、回归、聚类或画图），智能体会自动完成「理解意图 → 找数据集 → 挑工具 → 执行 → 解释」；'
                   '点下面的示例可一键运行。')
        picked_advice = get_advice(meta)

        examples: list[tuple[str, str]] = []
        seen_sentences: set[str] = set()
        for index, sentence in enumerate((picked_advice.get('sentences') or [])[:2], start=1):
            # 胶囊上直接露出真实问句摘要，同时保留「当前数据推荐」前缀方便测试与用户识别
            examples.append((f'当前数据推荐 {index} · {_short(sentence, 12)}', sentence))
            seen_sentences.add(sentence)
        for label, sentence in (('鸢尾花聚类', '把鸢尾花分成 3 类，看看每一类长什么样'),
                                ('手写数字降维聚类', '手写数字降成两维再聚类，画出来')):
            if sentence not in seen_sentences:
                examples.append((label, sentence))
        example_map = {label: sentence for label, sentence in examples}
        if st.session_state.pop('reset_example_pill', False):
            st.session_state.pop('example_pill', None)
        picked_example = st.pills('示例（点一下自动填入并执行）', list(example_map.keys()),
                                  selection_mode='single', key='example_pill',
                                  help='点选后会自动把整句填入下方「任务描述」并立即运行。')
        if picked_example:
            st.session_state['nl_text'] = example_map[picked_example]
            st.session_state['pending_nl_run'] = True
            st.session_state['focus_nl_input'] = False
            st.session_state['reset_example_pill'] = True
            st.rerun()

        with st.expander('数据诊断：这份数据能做什么（本地规则）', expanded=False,
                         icon=':material/insights:'):
            st.caption('这里分析的是左侧「数据集」下拉里选中的那份；下面这句话里点名其他数据集时，按句子里的来。')
            render_advice(picked_advice, 'nl')

        text = st.text_area(
            '任务描述', key='nl_text', height=100,
            placeholder='例如：对这份数据做分类，看看准确率、精确率和召回率',
            help='一句话说清：用哪个数据集、做什么（分类/回归/聚类/画图）、想要什么结果（指标或图）。')
        with st.container(key='nl_hint_row'):
            _hint_col, _clear_col = st.columns([5, 1], vertical_alignment='center')
            _draft_label = f'草稿 · {len(text.strip())} 字' if text.strip() else '等待输入'
            _hint_col.markdown(
                f'<div class="hint-row"><span class="draft-badge">{_draft_label}</span>'
                '<span>结构：数据集 + 任务 + 想要的结果；支持 Ctrl/Cmd + Enter 直接运行。</span></div>',
                unsafe_allow_html=True)
            _clear_col.button('清空并重写', key='clear_nl_btn', use_container_width=True,
                              on_click=_clear_nl_cb, help='清空输入框与当前结果，并把光标放回输入框。')
        if text.strip():
            _preview = executor.preview_plan(text, dataset_id)
            if _preview.get('supported'):
                _preview_names = html_lib.escape(_preview.get('step_names', ''))
                _preview_task = html_lib.escape(_preview.get('task_cn', ''))
                _preview_sec = _preview.get('estimated_seconds')
                st.markdown(
                    f'<div class="preview-strip"><strong>执行预演（本地规则，不联网、不执行）</strong>：'
                    f'{_preview_names}'
                    f'<span class="recent-meta">识别任务：{_preview_task} · 预计约 {_preview_sec} 秒；'
                    f'实际执行时可勾选大模型重新解析。</span></div>', unsafe_allow_html=True)
            else:
                st.caption(f"执行预演：{_preview.get('reason', '当前说法无法直接映射到工具链，')}"
                           '可以换个更具体的说法，或改用「手动流程」。')

        llm_ready = llm.available()
        col_run, col_settings = st.columns([1, 4])
        run_clicked = col_run.button('运行', type='primary', use_container_width=True)
        with col_settings:
            with st.popover('解析设置', icon=':material/tune:'):
                force_dataset = st.checkbox('强制使用左侧选中的数据集', value=False, key='force_dataset',
                                            help='勾选后忽略你话里提到的数据集，直接用左侧选中的这份。')
                use_llm = st.checkbox('用大模型解析这句话', value=llm_ready, key='use_llm_toggle',
                                      disabled=not llm_ready,
                                      help='需要在项目根目录的配置文件里填好接口密钥、接口地址与模型名。'
                                           '不勾选、没配或调用失败时自动改用本地规则，断网也能跑。')
                if llm_ready:
                    cfg = llm.config()
                    thinking = llm.thinking_mode()
                    if thinking in ('low', 'high', 'max'):
                        thinking_text = f"，思考力度：{thinking}（low 最快）"
                    elif thinking:
                        thinking_text = f"，思考模式：{'开启' if thinking == 'enabled' else '关闭'}"
                    else:
                        thinking_text = ''
                    st.caption(f"大模型解析已就绪（模型：{cfg['model']}{thinking_text}，"
                               f"解析/解释超时 {cfg['timeout']:.0f} 秒；"
                               f"流程规划要把工具目录交给模型挑选，超时 {llm.plan_timeout():.0f} 秒）")
                else:
                    st.caption('未检测到大模型接口密钥，当前只用本地规则解析；配置好后重新打开页面即可启用。')
        _parse_llm = bool(llm_ready and use_llm)
        st.markdown(
            f'<div class="parse-status">'
            f'<span class="parse-badge {"parse-llm" if _parse_llm else "parse-local"}">'
            f'解析方式：{"大模型优先（失败自动回退本地规则）" if _parse_llm else "本地规则（不联网）"}</span>'
            f'<span class="hint-chip">当前数据集：{html_lib.escape(_short(dataset_manager.display_name(meta), 18))}</span>'
            f'</div>', unsafe_allow_html=True)
        _focus_now = st.session_state.pop('focus_nl_input', False)
        _ux_script(
            "try{var d=window.parent.document;"
            "var ta=d.querySelector('div[data-testid=\"stTextArea\"] textarea');"
            + ("if(ta){ta.focus();try{ta.setSelectionRange(ta.value.length,ta.value.length);}catch(e){}}"
               if _focus_now else "")
            + "if(ta&&!ta.__amKey){ta.__amKey=true;ta.addEventListener('keydown',function(e){"
            "if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();"
            "var bs=d.querySelectorAll('button');for(var i=0;i<bs.length;i++){var b=bs[i];"
            "if((b.innerText||'').trim()==='运行'&&(b.getAttribute('kind')==='primary'"
            "||b.getAttribute('data-testid')==='stBaseButton-primary')){b.click();break;}}}});}"
            "}catch(e){}")
    auto_run = st.session_state.pop('pending_nl_run', False)
    if run_clicked or auto_run:
        if not text.strip():
            st.warning('请先输入任务描述，或点上面的示例。')
        else:
            st.session_state['last_nl_text'] = text
            started = time.perf_counter()
            with st.status('正在执行自然语言任务…', expanded=True) as _nl_status:
                progress_bar = st.progress(0.0, text='准备执行…')
                stage_detail = st.empty()

                def on_progress(stage: str, ratio: float, detail: str = '') -> None:
                    """进度回调：把当前阶段、进度比例和细节同步到状态条与进度条。"""
                    ratio = min(max(float(ratio), 0.0), 1.0)
                    progress_bar.progress(ratio, text=f'{stage}（{ratio:.0%}）')
                    _nl_status.update(label=f'{stage}（{ratio:.0%}）')
                    if detail:
                        stage_detail.caption(detail)

                try:
                    result_now = executor.run_task(
                        text, dataset_id if force_dataset else None, use_llm=use_llm,
                        progress=on_progress)
                    elapsed_now = time.perf_counter() - started
                    st.session_state['agent_result'] = result_now
                    st.session_state['agent_elapsed'] = elapsed_now
                    _record_history(
                        '自然语言', result_now,
                        steps=(result_now.get('plan') or {}).get('steps') or [],
                        text=text, elapsed=elapsed_now)
                    _ok_now = bool(result_now.get('result'))
                    if _ok_now:
                        st.session_state['guide_dismissed'] = True
                    _nl_status.update(
                        label=(f'执行完成（总耗时 {elapsed_now:.1f} 秒）' if _ok_now
                               else '执行结束（请查看下方说明）'),
                        state='complete' if _ok_now else 'error', expanded=False)
                except Exception as exc:
                    elapsed_now = time.perf_counter() - started
                    st.session_state['agent_result'] = {
                        'status': 'error', 'message': f'执行异常：{exc}', 'dataset': {},
                        'result': None, 'explanation': []}
                    st.session_state['agent_elapsed'] = elapsed_now
                    _nl_status.update(label=f'执行异常（{elapsed_now:.1f} 秒）', state='error', expanded=False)
                finally:
                    progress_bar.empty()
                    stage_detail.empty()

    result = st.session_state.get('agent_result')
    if result:
        elapsed = st.session_state.get('agent_elapsed')
        cost = f'，总耗时 {elapsed:.1f} 秒' if elapsed else ''
        if use_llm and result.get('llm_error'):
            st.warning('大模型环节已自动回退本地规则——' + result['llm_error'])
        if result.get('llm_repairs'):
            st.info('已自动修补大模型编排里的问题（流程仍由大模型编排）——'
                    + result['llm_repairs'])
        if result['status'] == 'need_clarification':
            st.warning(result.get('question', '需要补充信息'), icon=':material/help:')
            st.caption('可以点上方示例，或把任务描述写得更具体（用哪个数据集、做分类/回归/聚类/画图、想看什么指标）。')
        elif result['status'] == 'unsupported':
            st.info(result.get('question', '当前不支持该任务'), icon=':material/info:')
            st.caption('可以换一种任务说法，或改用顶部「手动流程」自己挑选工具。')
        elif result.get('result'):
            st.success(f"**执行完成**：{_result_headline(result['result'].get('metrics', {}))}",
                       icon=':material/task_alt:')
            _res_steps = (result.get('plan') or {}).get('steps') or []
            _res_reasons = (result.get('plan') or {}).get('reasons') or []
            with st.container(key='nl_result_actions'):
                _res_toolbar = st.columns([1, 1.4, 3])
                _res_toolbar[0].button('改一句重跑', key='nl_edit_again', use_container_width=True,
                                       on_click=_edit_nl_cb,
                                       help='保留当前文字与数据集，光标自动回到输入框，改完再运行。')
                if _res_steps:
                    _res_toolbar[1].button('转成手动流程继续调整', key='nl_to_manual',
                                           use_container_width=True,
                                           on_click=_to_manual_cb, args=(_res_steps, _res_reasons),
                                           help='把这次自然语言解析出的步骤链写入「手动流程」，可继续改参数或增删步骤。')
            st.markdown('**结果解释**')
            explainer_cn = ('大模型（基于真实指标撰写，失败自动回退模板）'
                            if result.get('explainer') == 'llm' else '本地模板（基于真实指标与阈值）')
            st.caption('解释来源：' + explainer_cn)
            for line in result.get('explanation', []):
                st.write(f'- {line}')
            _task_for_tip = result['result'].get('task_type') or meta.get('task_type', '')
            _next_tips = {
                'classification': '如果指标不理想，可到「手动流程」加入特征标准化或特征选择后对比；'
                                  '也可加一步交叉验证看模型稳不稳。',
                'regression': '可以检查残差图与异常值；对目标偏态明显的数据，尝试先做对数变换再对比。',
                'clustering': '可以调整聚类个数或标准化方式，用轮廓系数与可视化对照哪组更合理。',
                            }
            st.caption('**下一步建议**：' + _next_tips.get(
                _task_for_tip, '可以在「解析设置」里勾选大模型重新解析，或把结果转成手动流程继续调整。'))
            render_result(result['result'], 'agent', explanation=result.get('explanation'),
                          show_banner=False)
            _suggestions = [s for s in (picked_advice.get('sentences') or [])
                            if s.strip() and s.strip() != text.strip()][:2]
            if _suggestions:
                st.caption('**建议改写（点一下直接重跑）**')
                for _si, _sentence in enumerate(_suggestions):
                    st.button(f'试这句：{_short(_sentence, 26)}', key=f'nl_suggest_btn_{_si}',
                              use_container_width=True, on_click=_nl_suggest_cb, args=(_sentence,),
                              help=_sentence)
        elif result['status'] == 'error':
            st.error(result.get('message') or '执行失败', icon=':material/error:')
            st.caption('可以检查任务描述后重试，或改用顶部「手动流程」逐步执行。')
        else:
            st.error(result.get('message') or '执行失败', icon=':material/error:')
            st.caption('可以检查任务描述后重试，或改用顶部「手动流程」逐步执行。')
        if result.get('llm_error'):
            st.caption('离线兜底：本次结果由本地规则链路生成，不依赖网络或大模型接口。')

        with st.expander('智能体决策过程（解析、候选数据集、选配步骤与理由）', expanded=False,
                         icon=':material/psychology:'):
            st.caption('解析来源：' + ('大模型（在线接口）' if result.get('parser') == 'llm'
                                      else '本地规则（内置词典与句式规则）') + cost)
            st.markdown('**解析结果**')
            st.write(result.get('describe', ''))
            if result.get('dataset'):
                st.caption(f"实际使用数据集：{result['dataset']['name']}"
                           f"（{result['dataset']['dataset_id']}，目标列 {result['dataset']['target_col']}）")
            if result.get('candidates'):
                st.markdown('**数据集候选与得分**')
                cand_rows = [{'数据集': c['name'], '编号': c['dataset_id'],
                              '任务类型': TASK_LABEL.get(c['task_type'], c['task_type']),
                              '得分': c['score'],
                              '命中理由': '；'.join(c['reasons']) or '无'}
                             for c in result['candidates']]
                st.dataframe(pd.DataFrame(cand_rows), hide_index=True)
            if result.get('plan'):
                st.markdown('**选配步骤**')
                st.write(result['plan_desc'])
                planner_cn = ('大模型（在工具目录内编排）' if result.get('planner') == 'llm'
                              else '本地规则模板')
                st.caption('流程规划来源：' + planner_cn)
                st.dataframe(pd.DataFrame([{'理由': r} for r in result['plan']['reasons']]),
                             hide_index=True)
            if result.get('run_id'):
                st.caption(f'运行记录：outputs/runs/{result["run_id"]}.json')

    st.divider()
    st.caption('提示：本地规则链路不联网，断网可直接演示；勾选大模型解析时才调用在线接口，'
               '接口不可用会自动回退规则，不影响结果可复现。')

# 全局快捷键：Ctrl/Cmd + K 聚焦侧栏「快速查找」，充当轻量命令面板
_ux_script(
    "try{var d=window.parent.document;if(!d.__amCmdK){d.__amCmdK=true;"
    "d.addEventListener('keydown',function(e){"
    "if((e.ctrlKey||e.metaKey)&&(e.key==='k'||e.key==='K')){"
    "var inp=d.querySelector('section[data-testid=\"stSidebar\"] input');"
    "if(inp){e.preventDefault();inp.focus();if(inp.select){inp.select();}}}});}}catch(e){}")
