"""在临时数据库里把 演示数据集/ 的新五份 CSV 真实导入并走一遍流程，验证"导入即可用"。

正式注册表与 data/uploads 不会被触碰：脚本把 dataset_manager 的 DB_PATH 与 UPLOAD_DIR
临时指到系统临时目录，结束后删除。全程离线（use_llm=False）。

运行：python scripts/verify_new_demo_datasets.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import core.dataset_manager as dm  # noqa: E402
from core import advisor  # noqa: E402
from core.agent import executor  # noqa: E402

OUT_DIR = ROOT / '演示数据集'
CASES = [
    ('医院门诊候诊时长.csv', '候诊时长(分钟)', '预测医院门诊候诊时长'),
    ('信用卡交易欺诈.csv', '是否欺诈', '用信用卡交易欺诈数据做分类并给出准确率'),
    ('手机套餐用户分层.csv', '', '用手机套餐用户分层数据做聚类，分成 4 类'),
    ('餐厅顾客满意度.csv', '满意度等级', '用餐厅顾客满意度数据做分类，给出准确率和混淆矩阵'),
    ('员工离职预测.csv', '是否离职', '用员工离职预测数据做分类，看看准确率'),
]


def main() -> None:
    """在临时目录建独立注册表，逐份导入五份演示 CSV 并跑建议与自然语言任务。"""
    tmp = Path(tempfile.mkdtemp(prefix='dm_verify_'))
    dm.DB_PATH = tmp / 'registry.db'
    dm.UPLOAD_DIR = tmp / 'uploads'
    dm.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for filename, target, sentence in CASES:
            path = OUT_DIR / filename
            print('=' * 78)
            print(f'【{filename}】目标列：{target or "不使用目标列"}')
            record = dm.save_dataset(path.read_bytes(), filename, name=path.stem, target_col=target)
            print(f'  入库：{record["dataset_id"]}  {record["n_samples"]} 行 × '
                  f'{record["n_features"]} 特征  任务类型 {record["task_type"]}')

            _, meta = dm.get_dataset(record['dataset_id'])
            adv = advisor.advise(meta)
            print(f'  建议·结论：{adv["summary"]}')
            print(f'  建议·可以做：{adv["can_do"]}')
            print(f'  建议·不建议：{adv["cant_do"] or "无"}')
            if adv.get('next_step'):
                step = adv['next_step']
                print(f'  建议·下一步：{step["name"]}（{step["tool_id"]}）—— {step["why"]}')

            result = executor.run_task(sentence, use_llm=False)
            status = result.get('status')
            trace = result.get('trace') or []
            steps = [f"{s.get('tool_id')}:{s.get('status')}" for s in trace]
            print(f'  执行「{sentence}」→ {status}；步骤 {steps or "无"}')
            note = result.get('question') or result.get('explain') or ''
            if note:
                print(f'    说明：{str(note).replace(chr(10), " ")[:160]}')
            metrics = result.get('metrics') or {}
            picked = {k: v for k, v in metrics.items()
                      if k in ('accuracy', 'f1', 'silhouette', 'n_clusters', 'cv_accuracy_mean')}
            if picked:
                print(f'    指标：{picked}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
