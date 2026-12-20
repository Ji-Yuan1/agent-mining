"""冒烟检查：导入数据、跑一次分类流程与一次自然语言任务。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import dataset_manager
from core.pipeline import Pipeline
from core.tool_registry import list_tools
from core.agent import executor


def main() -> None:
    """依次检查内置数据、工具数量、手动分类流程与自然语言任务。"""
    added = dataset_manager.ensure_builtin()
    print('内置数据集新增:', added)
    items = dataset_manager.list_datasets()
    print('数据集数量:', len(items))
    for item in items:
        print(' -', item['dataset_id'], item['name'], item['task_type'], item['n_samples'], item['n_features'])

    print('工具数量:', len(list_tools()))
    print('工具:', [(s.tool_id, s.name) for s in list_tools()])

    pipe = Pipeline('iris').add_step('T02').add_step('T05').add_step('T08').add_step('T13').add_step('T14')
    out = pipe.run()
    print('流程状态:', out['status'], out['message'] if out['status'] == 'error' else '')
    print('指标:', out['metrics'])
    print('图表:', out['figures'])

    task = '对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率'
    res = executor.run_task(task)
    print('任务状态:', res['status'])
    print('解析:', res.get('describe'))
    print('计划:', res.get('plan_desc'))
    for line in res.get('explanation', []):
        print(' 解释>', line)


if __name__ == '__main__':
    main()
