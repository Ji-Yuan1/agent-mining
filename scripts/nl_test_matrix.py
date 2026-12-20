"""自然语言测试矩阵：按数据集 × 功能各给一句话，离线跑规则解析并记录实际结果。

用途：答辩演示脚本 + 实验报告附录。只走本地规则（use_llm=False），不消耗大模型额度；
大模型链路的验证见 scripts/verify_llm.py 与 README「自动化链路与可选大模型」。

用法：python scripts/nl_test_matrix.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import dataset_manager  # noqa: E402
from core.agent import executor  # noqa: E402
from core.tool_registry import list_tools  # noqa: E402

sys.path.insert(0, str(ROOT / 'scripts'))
from demo_datasets import ensure_all_demo_datasets  # noqa: E402

RECORD = ROOT / 'outputs' / '自然语言测试用例.md'

# (分组, 一句话, 期望覆盖的功能, 期望状态)
CASES = [
    # 鸢尾花：分类六件套 + 聚类 + 可视化 + 降维 + 评估 + 画像
    ('鸢尾花 iris', '对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率', '分类·朴素贝叶斯 + 指标 + 混淆矩阵', 'success'),
    ('鸢尾花 iris', '鸢尾花数据用决策树分类', '分类·决策树', 'success'),
    ('鸢尾花 iris', '鸢尾花数据用随机森林分类，看准确率', '分类·随机森林', 'success'),
    ('鸢尾花 iris', '鸢尾花数据用KNN分类', '分类·KNN（会自动前置标准化）', 'success'),
    ('鸢尾花 iris', '鸢尾花数据用SVM分类', '分类·SVM（会自动前置标准化）', 'success'),
    ('鸢尾花 iris', '鸢尾花数据用逻辑回归分类', '分类·逻辑回归', 'success'),
    ('鸢尾花 iris', '用鸢尾花数据做 5 折交叉验证，看看准确率稳不稳', '评估·5 折交叉验证', 'success'),
    ('鸢尾花 iris', '把鸢尾花分成 3 类，看看每一类长什么样', '聚类·K 均值 + 轮廓系数 + 聚类图', 'success'),
    ('鸢尾花 iris', '鸢尾花用密度聚类分群', '聚类·DBSCAN', 'success'),
    ('鸢尾花 iris', '鸢尾花做层次聚类分成 2 类', '聚类·层次聚类（必须真分成 2 簇）', 'success'),
    ('鸢尾花 iris', '鸢尾花降成两维再聚类，画出来', '降维 PCA + 聚类 + 图', 'success'),
    ('鸢尾花 iris', '鸢尾花数据画个散点图', '可视化·散点图', 'success'),
    ('鸢尾花 iris', '鸢尾花数据画个箱线图', '可视化·箱线图', 'success'),
    ('鸢尾花 iris', '鸢尾花数据看看分布', '可视化·直方图', 'success'),
    ('鸢尾花 iris', '对鸢尾花数据集做数据概览', '数据概览·逐列画像', 'success'),

    # 红酒：高维、特征间关系
    ('红酒 wine', '红酒数据用随机森林分类，看准确率怎么样', '分类·随机森林（13 维）', 'success'),
    ('红酒 wine', '帮我看下红酒数据里各个特征之间有没有关系', '可视化·相关性热力图', 'success'),
    ('红酒 wine', '红酒数据先标准化再用支持向量机分类', '预处理·标准化 + 分类·SVM', 'success'),
    ('红酒 wine', '红酒数据降维到 2 维再聚类', '降维 + 聚类', 'success'),
    ('红酒 wine', '红酒数据画个直方图', '可视化·直方图', 'success'),

    # 手写数字：高维大批量
    ('手写数字 digits', '手写数字降成两维再聚类，画出来', 'PCA 降维 + 聚类（64 维→2 维）', 'success'),
    ('手写数字 digits', '手写数字用SVM分类，给出混淆矩阵', '分类·SVM + 混淆矩阵', 'success'),
    ('手写数字 digits', '把 手写数字 分成 10 类', '聚类·10 簇', 'success'),

    # 乳腺癌：二分类经典
    ('乳腺癌 breast_cancer', '乳腺癌数据用决策树分类，给出混淆矩阵', '分类·决策树 + 混淆矩阵', 'success'),
    ('乳腺癌 breast_cancer', '乳腺癌用逻辑回归分类，看准确率', '分类·逻辑回归', 'success'),
    ('乳腺癌 breast_cancer', '乳腺癌数据先归一化再聚类分成 2 类', '归一化 + 聚类', 'success'),
    ('乳腺癌 breast_cancer', '乳腺癌数据画个热力图', '可视化·相关性热力图', 'success'),

    # 糖尿病：连续目标（回归数据集）
    ('糖尿病 diabetes', '糖尿病数据聚类分成 3 类', '回归数据集上做聚类', 'success'),
    ('糖尿病 diabetes', '用糖尿病数据做线性回归，给出 RMSE', '回归·线性回归 + 指标 + 对比图', 'success'),
    ('糖尿病 diabetes', '糖尿病数据画个箱线图', '可视化·箱线图', 'success'),
    ('糖尿病 diabetes', '糖尿病数据看下相关性', '可视化·热力图', 'success'),

    # 加州房价：回归数据集
    ('加州房价 california_housing', '预测加州房价，给出 RMSE 和 R²', '回归·随机森林回归（2 万行）', 'success'),
    ('加州房价 california_housing', '对加州房价数据做分类，给出准确率', '负向：连续目标不做分类，给替代建议', 'unsupported'),
    ('加州房价 california_housing', '加州房价数据画个散点图', '可视化·散点图（2 万行也能量）', 'success'),

    # 上传数据集：健身会员流失演示（句子要写出数据集名，否则系统会追问选哪份）
    ('健身会员流失演示', '健身会员流失演示数据里哪些人容易流失', '分类·自动补缺失 + 编码 + 贝叶斯', 'success'),
    ('健身会员流失演示', '用健身会员流失演示数据跑随机森林，看看会员会不会流失', '分类·随机森林', 'success'),
    ('健身会员流失演示', '把健身会员流失演示分成 3 类', '聚类·K 均值', 'success'),
    ('健身会员流失演示', '健身会员流失演示画个年龄和月费的散点图', '可视化·按语句指定两列', 'success'),

    # 上传数据集：客户流失样例（含缺失值）
    ('客户流失样例', '客户流失样例数据先补缺失值再训练随机森林，看准确率', '缺失填充 + 分类·随机森林', 'success'),
    ('客户流失样例', '客户流失样例用KNN分类', '分类·KNN', 'success'),
    ('客户流失样例', '客户流失样例画个箱线图', '可视化·箱线图', 'success'),

    # 边界用例：数据集不在注册表 / 一句话里没有任何可识别线索
    ('边界用例', '用泰坦尼克数据集做分类', '负向：库中无此数据集，应追问并给候选', 'need_clarification'),
    ('边界用例', '帮我看看这个数据有没有异常', '负向：既无数据集也未指明任务，应追问', 'need_clarification'),
]


def brief(metrics: dict) -> str:
    """抽取关键指标压成一行，写进测试记录表。"""
    keys = ('accuracy', 'precision', 'recall', 'f1', 'n_clusters', 'silhouette', 'components',
            'filled', 'r2', 'rmse', 'cv_accuracy_mean', 'n_rows')
    parts = [f'{k}={metrics[k]}' for k in keys if k in metrics]
    return '；'.join(parts) if parts else '—'


# 语义断言：只比状态会漏掉「说 2 类却聚成 3 类」这类结果对了但语义错了的问题
SEMANTIC_CHECKS = {
    '对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率':
        lambda res, ids: {'accuracy', 'precision', 'recall'} <= set(res.get('metrics', {})),
    '鸢尾花数据用KNN分类': lambda res, ids: 'T02' in ids,
    '鸢尾花数据用SVM分类': lambda res, ids: 'T02' in ids,
    '用鸢尾花数据做 5 折交叉验证，看看准确率稳不稳':
        lambda res, ids: ids == ['T25'] and res.get('metrics', {}).get('cv_folds') == 5,
    '鸢尾花做层次聚类分成 2 类':
        lambda res, ids: res.get('metrics', {}).get('n_clusters') == 2 and 'T17' in ids,
    '把 手写数字 分成 10 类': lambda res, ids: res.get('metrics', {}).get('n_clusters') == 10,
    '乳腺癌数据先归一化再聚类分成 2 类':
        lambda res, ids: 'T03' in ids and 'T02' not in ids and res.get('metrics', {}).get('n_clusters') == 2,
    '预测加州房价，给出 RMSE 和 R²':
        lambda res, ids: {'r2', 'rmse'} <= set(res.get('metrics', {})) and 'T29' in ids,
}


def main() -> None:
    """跑完全部用例（含语义断言），打印逐条结果并写入 Markdown 记录。"""
    dataset_manager.ensure_builtin()
    # 上传类数据集不随仓库入库（registry.db 被 .gitignore 排除），跑之前先按固定中文名登记
    ensure_all_demo_datasets()
    rows = []
    for group, text, cover, expect in CASES:
        res = executor.run_task(text, save_record=False)
        status = res['status']
        steps = [s['tool_id'] for s in res.get('plan', {}).get('steps', [])] if res.get('plan') else []
        dataset = res.get('dataset', {}).get('dataset_id', '—')
        check = SEMANTIC_CHECKS.get(text)
        ok = status == expect and (check is None or bool(check(res, steps)))
        rows.append({
            'group': group, 'text': text, 'cover': cover, 'status': status,
            'dataset': dataset, 'steps': '→'.join(steps) or '—',
            'metrics': brief(res.get('metrics', {})),
            'note': res.get('question', '') if status != 'success' else (res.get('explanation') or [''])[0],
            'verdict': '通过' if ok else '未通过',
        })
        print(f"{'PASS' if ok else 'FAIL'}  {group:16s} {status:18s} {'→'.join(steps) or '—'}")

    passed = sum(1 for r in rows if r['verdict'] == '通过')
    data_groups = sorted({r['group'] for r in rows if r['group'] != '边界用例'})
    lines = [
        '# 自然语言测试用例',
        '',
        f'生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M")}；执行方式：本地规则解析（不联网、不调用大模型）。',
        '',
        f'共 {len(rows)} 条，通过 {passed} 条。覆盖 {len(data_groups)} 个数据集与边界用例，'
        f'{len(list_tools())} 个工具中的画像/预处理/分类/回归/聚类/评估/可视化全部七类；'
        '关键用例带语义断言（簇数、步骤顺序、指标存在性），不只比对状态。',
        '',
        '## 一、逐条结果',
        '',
        '| 数据集 | 一句话输入 | 覆盖功能 | 解析状态 | 选配步骤 | 关键结果 | 结论 |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    for r in rows:
        lines.append(f"| {r['group']} | {r['text']} | {r['cover']} | {r['status']} | "
                     f"{r['steps']} | {r['metrics']} | {r['verdict']} |")

    lines += ['', '## 二、答辩演示建议', '',
              '1. 开场用「鸢尾花 + 朴素贝叶斯」——任务书原句，指标稳定（准确率 91.11%），最稳。',
              '2. 再演示「分成 3 类」体现聚类与无监督能力（轮廓系数 0.4599）。',
              '3. 用「手写数字降成两维再聚类」体现高维降维 + 出图，视觉冲击最强。',
              '4. 用「加州房价做分类」演示系统的边界意识：明确拒绝并建议改聚类，比硬跑出错更加分。',
              '5. 用上传数据集（健身会员流失演示）演示"任意 CSV 进来也能一句话跑完"。',
              '6. 需要展示大模型时，单独演示一句并说明"失败自动回退"，不要全程挂大模型。', '',
              '## 三、注意事项', '',
              '- 句子务必写出数据集名（内置别名或上传时起的名字）。不写就会追问「请指明数据集」；'
              '替代办法是在左侧选中数据集并勾「强制使用侧栏中的数据集」。',
              f'- 同义替换可能落到追问（词典是白名单匹配），演示时用上面这 {len(CASES)} 句最稳。',
              '- 明说「分类」但目标列是连续数值（加州房价、糖尿病）时会被拦下并给替代建议——这是有意设计；'
              '对连续目标只说通用「预测」（如「糖尿病数据预测血糖」）则按回归执行。',
              '- 「预测以后走势」这类时序需求不在范围内，系统会明确说明，不要当功能演示。',
              '- 上传数据集的名字建议控制在 4–8 个汉字且不含标点，太长或带符号会让名称匹配变难。']
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text('\n'.join(lines), encoding='utf-8')
    print(f'\n通过 {passed}/{len(rows)}，记录已写入 {RECORD}')


if __name__ == '__main__':
    main()
