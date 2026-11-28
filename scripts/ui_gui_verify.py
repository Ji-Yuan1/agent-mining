"""界面自动操作辅助函数：供 browser-use 单元格 import，模拟人工点击 Streamlit 控件。"""
from __future__ import annotations

import json
import time

import aha_browser_use as bu

SEL = '[data-testid="stSelectbox"]'


def ready() -> None:
    bu.wait_for_element(SEL, visible=True, timeout=25)
    time.sleep(0.6)


def sel_items() -> list[dict]:
    js = ("(() => {const out=[];document.querySelectorAll('%s').forEach((b,i)=>{"
          "const l=b.querySelector('[data-testid=\"stWidgetLabel\"]');const inp=b.querySelector('input');"
          "const r=b.getBoundingClientRect();out.push({i,label:l?l.textContent.trim():'',value:inp?inp.value:'',"
          "x:(r.left+r.width/2)/window.innerWidth*1000,y:(r.top+r.height/2)/window.innerHeight*1000});});"
          "return JSON.stringify(out);})()") % SEL
    return json.loads(bu.js(js))


def button_pos(text: str) -> dict | None:
    js = ("(() => {const b=[...document.querySelectorAll('button')].find(e=>e.textContent.trim()===%s);"
          "if(!b)return 'none';b.scrollIntoView({block:'center'});const r=b.getBoundingClientRect();"
          "return JSON.stringify({x:(r.left+r.width/2)/window.innerWidth*1000,"
          "y:(r.top+r.height/2)/window.innerHeight*1000});})()") % json.dumps(text)
    raw = bu.js(js)
    return None if raw == 'none' else json.loads(raw)


def click_button(text: str) -> str:
    pos = button_pos(text)
    if not pos:
        return 'not found: ' + text
    bu.click_xy(pos['x'], pos['y'])
    time.sleep(1.8)
    return 'ok'


def alerts() -> list[str]:
    js = ("(() => JSON.stringify([...document.querySelectorAll('[data-testid=\"stAlert\"]')]"
          ".map(e=>e.textContent.trim())))()")
    return json.loads(bu.js(js))


def pos_of(label: str) -> dict | None:
    """把指定标签的控件滚动到视口中央，再返回其点击坐标。"""
    js = ("(() => {const boxes=[...document.querySelectorAll(%s)];"
          "const b=boxes.find(x=>{const l=x.querySelector('[data-testid=\"stWidgetLabel\"]');"
          "return l && l.textContent.trim()===%s;});if(!b)return 'none';"
          "b.scrollIntoView({block:'center'});const r=b.getBoundingClientRect();"
          "return JSON.stringify({x:(r.left+r.width/2)/window.innerWidth*1000,"
          "y:(r.top+r.height/2)/window.innerHeight*1000});})()") % (json.dumps(SEL), json.dumps(label))
    raw = bu.js(js)
    return None if raw == 'none' else json.loads(raw)


def pick_tool(prefix: str) -> str:
    item = pos_of('工具')
    if not item:
        return 'tool selectbox missing'
    bu.click_xy(item['x'], item['y'])
    bu.wait_for_element('[role="listbox"]', visible=True, timeout=8)
    js = ("(() => {const lb=document.querySelector('[role=\"listbox\"]');"
          "const o=[...lb.querySelectorAll('[role=\"option\"]')].find(e=>e.textContent.trim().startsWith(%s));"
          "if(!o)return 'none';o.scrollIntoView({block:'nearest'});const r=o.getBoundingClientRect();"
          "return JSON.stringify({x:(r.left+r.width/2)/window.innerWidth*1000,"
          "y:(r.top+r.height/2)/window.innerHeight*1000,txt:o.textContent.trim()});})()") % json.dumps(prefix)
    raw = bu.js(js)
    if raw == 'none':
        return 'no option ' + prefix
    pos = json.loads(raw)
    bu.click_xy(pos['x'], pos['y'])
    for _ in range(12):
        time.sleep(0.6)
        try:
            value = next(x['value'] for x in sel_items() if x['label'] == '工具')
        except Exception:
            continue
        if value.startswith(prefix):
            return value
    return 'value not applied'


def pick_option(label: str, value: str) -> str:
    """按控件标签展开任意下拉（工具类别、参数选项），并精确选中目标项。"""
    item = pos_of(label)
    if not item:
        return 'selectbox missing: ' + label
    bu.click_xy(item['x'], item['y'])
    bu.wait_for_element('[role="listbox"]', visible=True, timeout=8)
    js = ("(() => {const lb=document.querySelector('[role=\"listbox\"]');"
          "const o=[...lb.querySelectorAll('[role=\"option\"]')].find(e=>e.textContent.trim()===%s);"
          "if(!o)return 'none';o.scrollIntoView({block:'nearest'});const r=o.getBoundingClientRect();"
          "return JSON.stringify({x:(r.left+r.width/2)/window.innerWidth*1000,"
          "y:(r.top+r.height/2)/window.innerHeight*1000});})()") % json.dumps(value)
    raw = bu.js(js)
    if raw == 'none':
        return 'no option ' + value
    pos = json.loads(raw)
    bu.click_xy(pos['x'], pos['y'])
    time.sleep(2)
    try:
        return next(x['value'] for x in sel_items() if x['label'] == label)
    except Exception:
        return 'unknown'


def set_number(value) -> str:
    bu.type(bu.css('[data-testid="stNumberInput"] input', match='first'), str(value), submit=True)
    time.sleep(1.6)
    return bu.js("(() => document.querySelector('[data-testid=\"stNumberInput\"] input').value)()")


def add_step() -> list[str]:
    click_button('加入步骤')
    return alerts()


def chain_rows() -> str:
    """读取步骤链表格（glide-data-grid 用 canvas 渲染，尝试从无障碍节点取文本）。"""
    return bu.js("(() => {const d=document.querySelector('[data-testid=\"stDataFrame\"]');"
                 "return d ? d.innerText : 'no table';})()")
