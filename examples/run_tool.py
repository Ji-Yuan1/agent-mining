"""单工具调用示例：脱离界面直接调用工具，验证工具可独立使用。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import dataset_manager
from core.tool_registry import invoke, list_tools


def main() -> None:
    """依次调用划分、标准化、贝叶斯与指标工具，并演示一次非法参数报错。"""
    dataset_manager.ensure_builtin()
    df, meta = dataset_manager.get_dataset('iris')
    ctx = {'data': df, 'target': meta['target_col']}

    print('可用工具：', len(list_tools()))
    out = invoke('T05', ctx, {'test_size': 0.3, 'random_state': 42})
    print('划分：', out['status'], out['message'])
    ctx.update(out['state'])

    # 先划分再标准化：缩放参数只在训练集上拟合，避免测试集信息泄漏
    out = invoke('T02', ctx, {'columns': None})
    print('标准化：', out['status'], out['message'])
    ctx.update(out['state'])

    out = invoke('T08', ctx, {'var_smoothing': 1e-9})
    print('分类：', out['status'], out['message'])
    ctx.update(out['state'])

    out = invoke('T13', ctx, {'average': 'macro'})
    print('指标：', out['metrics'])

    bad = invoke('T05', ctx, {'test_size': 1.5})
    print('参数越界示例：', bad['status'], bad['message'])


if __name__ == '__main__':
    main()
