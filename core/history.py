"""运行历史：把最近的界面任务摘要写入本地 JSON，供「继续上次任务」与最近运行查看。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = ROOT / 'outputs' / 'history.json'
MAX_ENTRIES = 15


def load_history() -> list[dict]:
    """读取最近运行列表；文件不存在或损坏时返回空列表，不阻塞页面。"""
    if not HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return []
    return [item for item in data if isinstance(item, dict)][:MAX_ENTRIES]


def record_run(entry: dict) -> list[dict]:
    """追加一条运行摘要并落盘，最多保留最近 15 条。"""
    history = load_history()
    item = dict(entry)
    item.setdefault('timestamp', datetime.now().isoformat(timespec='seconds'))
    item.setdefault('id', f"{item['timestamp']}_{len(history)}")
    history.insert(0, item)
    history = history[:MAX_ENTRIES]
    try:
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_PATH.write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                encoding='utf-8')
    except OSError:
        pass
    return history