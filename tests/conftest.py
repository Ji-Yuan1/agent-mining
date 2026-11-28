"""测试公共设置：把项目根加入 import 路径，并隔离外部模型配置。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True, scope='session')
def _no_external_llm():
    """测试全程不读 .env 里的模型配置，保证离线、可复现、不消耗额度。"""
    keys = [key for key in os.environ if key.startswith('LLM_') or key == 'OPENAI_API_KEY']
    saved = {key: os.environ.pop(key) for key in keys}
    yield
    os.environ.update(saved)
