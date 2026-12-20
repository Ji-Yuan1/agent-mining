"""生成「健身房会员续费」演示数据集。

可复现：固定随机种子，重复执行得到逐字节相同的 CSV。
字段设计故意包含两类原始数据常见问题：
- 文本列（性别、会籍类型）→ 需要先做「类别编码 T04」才能训练模型
- 缺失值（到店次数、私教课数）→ 需要先做「缺失值填充 T01」
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SEED = 20261128
ROWS = 300
OUT = Path(__file__).resolve().parent.parent / '演示数据集' / '健身房会员续费.csv'


def main() -> None:
    """按固定随机种子生成续费数据，写入 CSV 并打印正负样本数。"""
    rng = np.random.default_rng(SEED)

    age = rng.integers(18, 61, ROWS)
    plan = rng.choice(['年卡', '季卡', '月卡'], ROWS, p=[0.38, 0.34, 0.28])
    price = np.where(plan == '年卡', rng.integers(2400, 3601, ROWS), 0).astype(float)
    price = np.where(plan == '季卡', rng.integers(600, 1201, ROWS), price)
    price = np.where(plan == '月卡', rng.integers(99, 251, ROWS), price)
    months = np.where(plan == '年卡', rng.integers(6, 61, ROWS), 0)
    months = np.where(plan == '季卡', rng.integers(3, 31, ROWS), months)
    months = np.where(plan == '月卡', rng.integers(1, 13, ROWS), months)
    visits = np.clip(rng.normal(9.5, 4.8, ROWS), 0, 26).round(1)
    ptt = rng.poisson(3.2, ROWS).clip(0, 24)
    gender = rng.choice(['男', '女'], ROWS, p=[0.55, 0.45])

    # 续费概率：到店次数、会籍时长、私教课、卡种共同影响，年龄影响很弱
    z = (-4.8 + 0.34 * visits + 0.09 * months + 0.20 * ptt
         + np.where(plan == '年卡', 1.0, np.where(plan == '季卡', 0.2, -0.9))
         - 0.02 * (age - 35))
    prob = 1 / (1 + np.exp(-z))
    renew = np.where(rng.random(ROWS) < prob, '是', '否')

    # 人为制造 16 处到店次数缺失、6 处私教课缺失，模拟真实录入漏洞
    visits = visits.astype(object)
    ptt = ptt.astype(object)
    for idx in rng.choice(ROWS, 16, replace=False):
        visits[idx] = ''
    for idx in rng.choice(ROWS, 6, replace=False):
        ptt[idx] = ''

    header = ['年龄', '性别', '会籍类型', '月费(元)', '入会月数', '月均到店次数', '私教课购买数', '是否续费']
    rows = []
    for i in range(ROWS):
        rows.append([int(age[i]), str(gender[i]), str(plan[i]), int(price[i]), int(months[i]),
                     visits[i], ptt[i], str(renew[i])])

    with OUT.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    positive = sum(1 for r in rows if r[-1] == '是')
    print(f'已生成 {OUT.name}：{ROWS} 行 × {len(header)} 列，续费 {positive} 人 / 未续费 {ROWS - positive} 人')


if __name__ == '__main__':
    main()
