"""界面冒烟测试：确保页面能无异常渲染。"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / 'app.py'


def test_app_renders_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert '数据挖掘自动化工具' in at.title[0].value
