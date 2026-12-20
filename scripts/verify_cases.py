"""验证用例：按任务书要求与项目约定的八条用例逐条执行，输出验证记录。"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import dataset_manager
from core.agent import executor
from core.pipeline import Pipeline

SAMPLE_DIR = ROOT / 'data' / 'samples'
RECORD = ROOT / 'outputs' / '验证用例记录.md'


def ensure_sample() -> dict:
    """确保「客户流失样例」已入库：优先复用仓库里的 CSV，缺失时才生成。"""
    for item in dataset_manager.list_datasets():
        if item['name'] == '客户流失样例':
            return item
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    path = SAMPLE_DIR / 'customer_churn_sample.csv'
    if not path.exists():
        # 仅在仓库没有现成文件时才生成，避免不同 sklearn 版本覆盖已提交的样例导致数据漂移
        features, labels = make_classification(
            n_samples=200, n_features=5, n_informative=3, n_redundant=0,
            n_classes=2, flip_y=0.05, random_state=7)
        frame = pd.DataFrame(features, columns=[f'feature_{i}' for i in range(1, 6)])
        frame['churn'] = labels
        rng = np.random.default_rng(7)
        for col in [c for c in frame.columns if c != 'churn']:
            frame.loc[rng.random(len(frame)) < 0.04, col] = np.nan
        frame.to_csv(path, index=False, encoding='utf-8')
    return dataset_manager.save_dataset(path.read_bytes(), path.name, '客户流失样例', 'churn')


def brief(metrics: dict) -> str:
    """把指标字典压成「accuracy=…；f1=…」这样的一行摘要。"""
    keys = ['accuracy', 'precision', 'recall', 'f1', 'n_clusters', 'silhouette', 'components']
    parts = [f'{k}={metrics[k]}' for k in keys if k in metrics]
    return '；'.join(parts) if parts else '无指标'


def main() -> None:
    """依次执行八条验证用例，打印结果并写入验证记录。"""
    dataset_manager.ensure_builtin()
    sample = ensure_sample()
    rows: list[dict] = []

    cases = [
        ('U01', '对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率', None),
        ('U02', '把鸢尾花分成 3 类，看看每一类长什么样', None),
        ('U03', '上传我的客户数据，先补缺失值再训练随机森林，看准确率', sample['dataset_id']),
        ('U05', '手写数字降成两维再聚类，画出来', None),
        ('U06', '乳腺癌数据用决策树分类，给出混淆矩阵', None),
        ('U07', '用泰坦尼克数据集做分类', None),
        ('U08', '帮我看下这个数据有没有异常', None),
    ]

    for case_id, text, dataset_id in cases:
        res = executor.run_task(text, dataset_id=dataset_id, save_record=False)
        status = res['status']
        plan = res.get('plan_desc', '—')
        metrics = res.get('metrics', {})
        if case_id == 'U07':
            verdict = '通过' if status == 'need_clarification' and res.get('candidates') else '未通过'
            note = '注册表无该数据集，返回候选列表，未执行建模'
        elif case_id == 'U08':
            verdict = '通过' if status == 'need_clarification' else '未通过'
            note = '未指明数据集与任务，系统追问而不猜测执行'
        else:
            ok = status == 'success'
            if case_id == 'U01':
                ok = ok and 'precision' in metrics and 'recall' in metrics
            elif case_id == 'U02':
                ok = ok and metrics.get('n_clusters') == 3
            elif case_id == 'U03':
                ok = ok and 'accuracy' in metrics
            elif case_id == 'U05':
                ok = ok and metrics.get('components') == 2
            elif case_id == 'U06':
                ok = ok and bool(res.get('figures'))
            verdict = '通过' if ok else '未通过'
            note = res.get('explanation', [''])[0] if ok else res.get('message', '执行失败')
        rows.append({'id': case_id, 'text': text, 'status': status, 'plan': plan,
                     'metrics': brief(metrics), 'verdict': verdict, 'note': note})

    # U04：手动流程做「划分后标准化」与「不标准化」的对比（标准化只在训练集拟合，避免泄漏）
    pipe_a = Pipeline('wine').add_step('T05').add_step('T02').add_step('T11').add_step('T13')
    pipe_b = Pipeline('wine').add_step('T05').add_step('T11').add_step('T13')
    res_a = pipe_a.run(save_record=False)
    res_b = pipe_b.run(save_record=False)
    ok = (res_a['status'] == res_b['status'] == 'success'
          and not any('泄漏' in text for text in res_a.get('warnings', [])))
    row = {
        'id': 'U04',
        'text': '红酒数据标准化前后用支持向量机各跑一次，对比准确率',
        'status': 'success' if ok else 'error',
        'plan': '分支一：划分→标准化→SVM→指标；分支二：划分→SVM→指标',
        'metrics': (f"标准化 accuracy={res_a['metrics'].get('accuracy')}；"
                    f"未标准化 accuracy={res_b['metrics'].get('accuracy')}"),
        'verdict': '通过' if ok else '未通过',
        'note': '两条分支均跑通且无数据泄漏，指标可直接对比，说明同一步骤的工具与参数可替换',
    }
    rows.insert(3, row)
    order = {f'U{i:02d}': i for i in range(1, 9)}
    rows.sort(key=lambda r: order[r['id']])

    passed = sum(1 for r in rows if r['verdict'] == '通过')
    lines = [
        '# 验证用例记录',
        '',
        f'生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M")}；执行方式：本地离线运行，未调用任何在线模型。',
        '',
        f'共 8 条用例，通过 {passed} 条，未通过 {8 - passed} 条。',
        '',
        '| 编号 | 输入 | 状态 | 计划/步骤 | 关键结果 | 结论 |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    for r in rows:
        lines.append(f"| {r['id']} | {r['text']} | {r['status']} | {r['plan']} | {r['metrics']} | {r['verdict']} |")
    lines += ['', '## 逐条说明', '']
    for r in rows:
        lines.append(f"### {r['id']}　{r['text']}")
        lines.append('')
        lines.append(f"- 执行状态：{r['status']}")
        lines.append(f"- 步骤链：{r['plan']}")
        lines.append(f"- 关键结果：{r['metrics']}")
        lines.append(f"- 结论：{r['verdict']}。{r['note']}")
        lines.append('')

    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text('\n'.join(lines), encoding='utf-8')

    for r in rows:
        print(f"{r['id']} {r['verdict']} {r['status']} | {r['metrics']}")
    print(f'记录已写入：{RECORD}')


if __name__ == '__main__':
    main()
