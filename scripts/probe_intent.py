"""口语化表达的意图识别探测：看哪些说法会被判成未识别。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.agent import intent

CASES = [
    '帮我看看这些会员为啥流失',
    '这数据里谁最容易跑掉',
    '预测一下会不会流失',
    '给这个数据画个图看看',
    '把会员分成几类',
    '跑个决策树看看效果',
    '这个数据集做个分类',
    '看看每个变量的分布',
    '帮我统计一下相关性',
]


def main() -> None:
    """逐句打印口语化表达被判定出的任务类型。"""
    for text in CASES:
        parsed = intent.parse(text)
        print(f"{parsed['task_type']:<14s}| {text}")


if __name__ == '__main__':
    main()
