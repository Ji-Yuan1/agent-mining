"""生成四份演示数据集，供用户在界面里自行导入。

每份数据都带一个明确的设计意图，固定随机种子，重复运行结果一致：
1. 门店销售流水 —— 回归目标（连续销售额），可做聚类与画图，不能做分类
2. 学生成绩是否通过 —— 二分类，含 4 类文本列与缺失值，覆盖最常规的演示
3. 电商订单退货 —— 二分类但类别不平衡（约 12% 退货），用来讲准确率的陷阱
4. 用户行为分群 —— 没有目标列（聚类），三簇结构明显，轮廓系数好看

运行：python scripts/make_demo_datasets.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / '演示数据集'


def write(name: str, header: list[str], rows: list[list]) -> None:
    """把表头与数据行写成 UTF-8-BOM 的 CSV，并打印行列规模。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f'{name}：{len(rows)} 行 × {len(header)} 列')


def store_sales() -> None:
    """门店销售流水：销售额由客流、客单价、天气与促销共同决定（回归）。"""
    rng = np.random.default_rng(20261201)
    n = 300
    month = rng.integers(1, 13, n)
    weekday = rng.integers(1, 8, n)
    weather = rng.choice(['晴', '阴', '雨', '雪'], n, p=[0.45, 0.3, 0.2, 0.05])
    promo = rng.choice(['是', '否'], n, p=[0.25, 0.75])
    visitors = rng.integers(80, 620, n)
    price = np.round(rng.normal(105, 22, n).clip(45, 210), 1)

    weather_k = np.select([weather == '晴', weather == '阴', weather == '雨', weather == '雪'],
                          [1.05, 0.95, 0.80, 0.60])
    promo_k = np.where(promo == '是', 1.18, 1.0)
    sales = np.round(visitors * price * weather_k * promo_k + rng.normal(0, 900, n), 1).clip(0)

    header = ['月份', '星期几', '天气', '是否促销', '客流人数', '客单价(元)', '销售额(元)']
    rows = [[int(month[i]), int(weekday[i]), str(weather[i]), str(promo[i]),
             int(visitors[i]), float(price[i]), float(sales[i])] for i in range(n)]
    write('门店销售流水.csv', header, rows)


def student_pass() -> None:
    """学生成绩是否通过：含文本列与缺失值的二分类数据。"""
    rng = np.random.default_rng(20261202)
    n = 240
    gender = rng.choice(['男', '女'], n, p=[0.58, 0.42])
    major = rng.choice(['计算机', '机械', '外语', '经管'], n, p=[0.3, 0.25, 0.2, 0.25])
    study = np.round(rng.normal(10, 4.5, n).clip(1, 28), 1)
    attend = np.round(rng.normal(0.86, 0.1, n).clip(0.5, 1.0), 2)
    homework = np.round(rng.normal(0.8, 0.15, n).clip(0.2, 1.0), 2)
    midterm = np.round(rng.normal(70, 14, n).clip(25, 100), 1)

    z = (-18.0 + 12.0 * attend + 4.0 * homework + 0.055 * midterm + 0.09 * study)
    prob = 1 / (1 + np.exp(-z))
    passed = np.where(rng.random(n) < prob, '是', '否')

    homework = homework.astype(object)
    midterm = midterm.astype(object)
    for idx in rng.choice(n, 12, replace=False):
        homework[idx] = ''
    for idx in rng.choice(n, 8, replace=False):
        midterm[idx] = ''

    header = ['性别', '专业', '每周学习时长(小时)', '出勤率', '作业完成率', '期中成绩', '是否通过']
    rows = [[str(gender[i]), str(major[i]), float(study[i]), float(attend[i]),
             homework[i], midterm[i], str(passed[i])] for i in range(n)]
    write('学生成绩是否通过.csv', header, rows)


def order_return() -> None:
    """电商订单退货：约一成退货的不平衡二分类数据。"""
    rng = np.random.default_rng(20261203)
    n = 400
    amount = np.round(rng.lognormal(4.7, 0.55, n).clip(19, 5000), 1)
    items = rng.integers(1, 7, n)
    member = rng.choice(['是', '否'], n, p=[0.32, 0.68])
    pay = rng.choice(['支付宝', '微信', '银行卡'], n, p=[0.45, 0.4, 0.15])
    days = np.round(rng.normal(3.6, 1.6, n).clip(1, 12), 1)
    history = rng.poisson(0.7, n).clip(0, 6)

    z = (-2.6 + 1.4 * history + 0.5 * (days - 3.5)
         + np.where(member == '是', -0.8, 0.5)
         + 0.009 * (amount - 120) + 0.35 * (items - 2))
    prob = 1 / (1 + np.exp(-z))
    returned = np.where(rng.random(n) < prob, '是', '否')

    header = ['订单金额(元)', '商品件数', '是否会员', '支付方式', '收货时长(天)', '历史退货次数', '是否退货']
    rows = [[float(amount[i]), int(items[i]), str(member[i]), str(pay[i]),
             float(days[i]), int(history[i]), str(returned[i])] for i in range(n)]
    write('电商订单退货.csv', header, rows)


def user_cluster() -> None:
    """用户行为分群：无目标列的三簇聚类数据。"""
    rng = np.random.default_rng(20261204)
    n = 300
    group = rng.choice([0, 1, 2], n, p=[0.3, 0.4, 0.3])
    # 三簇原型：0 高活跃高客单、1 低频低客单、2 中等稳定
    age = np.select([group == 0, group == 1, group == 2],
                    [rng.normal(32, 6, n), rng.normal(24, 7, n), rng.normal(41, 8, n)]).round(0)
    age = age.clip(18, 65)
    active = np.select([group == 0, group == 1, group == 2],
                       [rng.normal(24, 3, n), rng.normal(6, 3, n), rng.normal(15, 4, n)]).round(1).clip(0, 31)
    views = np.select([group == 0, group == 1, group == 2],
                      [rng.normal(180, 40, n), rng.normal(35, 15, n), rng.normal(95, 25, n)]).round(0).clip(0)
    orders = np.select([group == 0, group == 1, group == 2],
                       [rng.normal(11, 3, n), rng.normal(1.2, 0.8, n), rng.normal(5, 2, n)]).round(1).clip(0)
    spend = np.select([group == 0, group == 1, group == 2],
                      [rng.normal(420, 90, n), rng.normal(85, 30, n), rng.normal(210, 55, n)]).round(0).clip(10)
    category = np.select(
        [group == 0, group == 1, group == 2],
        [rng.choice(['数码', '家居'], n, p=[0.7, 0.3]).astype(object),
         rng.choice(['服饰', '食品'], n, p=[0.6, 0.4]).astype(object),
         rng.choice(['数码', '服饰', '家居'], n, p=[0.4, 0.4, 0.2]).astype(object)],
        default=np.array('数码', dtype=object))

    header = ['年龄', '月活跃天数', '月均浏览商品数', '月均下单数', '平均客单价(元)', '偏好品类']
    rows = [[int(age[i]), float(active[i]), int(views[i]), float(orders[i]),
             int(spend[i]), str(category[i])] for i in range(n)]
    write('用户行为分群.csv', header, rows)


if __name__ == '__main__':
    store_sales()
    student_pass()
    order_return()
    user_cluster()
    print(f'输出目录：{OUT_DIR}')
