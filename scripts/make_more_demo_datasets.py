"""生成第二批五份演示数据集，供用户在界面里自行导入（不自动入库）。

与第一批（门店销售流水、学生成绩是否通过、电商订单退货、用户行为分群）不重复，
每份都带一个明确的教学意图，固定随机种子，重复运行结果一致：

1. 医院门诊候诊时长 —— 回归目标（连续分钟数），用来讲"连续目标不能做分类"，需换成聚类或只做预处理
2. 信用卡交易欺诈   —— 极度不平衡二分类（欺诈约 2.5%），用来讲准确率的陷阱：97% 的准确率可能一条欺诈都没抓到
3. 手机套餐用户分层 —— 没有目标列（聚类），四簇结构明显，量纲差异小
4. 餐厅顾客满意度   —— 三分类且类别有序（低/中/高），含缺失值与文本列，量纲差异小
5. 员工离职预测     —— 二分类、轻度不平衡，月薪与晋升次数跨度约 3000 倍，会触发标准化提示

运行：python scripts/make_more_demo_datasets.py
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


def clinic_wait() -> None:
    """回归：目标是候诊分钟数（连续），不适合分类。"""
    rng = np.random.default_rng(20261211)
    n = 280
    dept = rng.choice(['内科', '外科', '儿科', '眼科', '口腔科'], n, p=[0.30, 0.22, 0.20, 0.14, 0.14])
    appt = rng.choice(['线上预约', '现场挂号'], n, p=[0.62, 0.38])
    first_visit = rng.choice(['是', '否'], n, p=[0.35, 0.65])
    doctor = rng.choice(['普通号', '专家号'], n, p=[0.70, 0.30])
    age = rng.normal(42, 17, n).clip(1, 88).round(0)

    queue = rng.poisson(6.0, n)
    wait = (6
            + 6.8 * queue
            + np.where(doctor == '专家号', 18, 0)
            + np.where(appt == '现场挂号', 11, 0)
            + np.where(first_visit == '是', 5, 0)
            + np.where(dept == '儿科', 4, 0)
            + rng.normal(0, 8, n))
    wait = wait.clip(2, 260).round(1)

    header = ['科室', '年龄', '预约方式', '是否初诊', '医生职称', '前面排号人数', '候诊时长(分钟)']
    rows = [[str(dept[i]), int(age[i]), str(appt[i]), str(first_visit[i]),
             str(doctor[i]), int(queue[i]), float(wait[i])] for i in range(n)]
    write('医院门诊候诊时长.csv', header, rows)


def card_fraud() -> None:
    """极度不平衡二分类：欺诈约占 2.5%，准确率会被负类淹没。"""
    rng = np.random.default_rng(20261212)
    n = 1000
    amount = np.round(rng.lognormal(4.2, 0.9, n).clip(3, 20000), 1)
    hour = rng.integers(0, 24, n)
    merchant = rng.choice(['超市', '餐饮', '线上购物', '加油站', '跨境购物'], n,
                          p=[0.30, 0.25, 0.25, 0.10, 0.10])
    remote = rng.choice(['是', '否'], n, p=[0.08, 0.92])
    gap_hour = np.round(rng.lognormal(2.6, 0.9, n).clip(0.2, 720), 1)
    cnt30 = rng.poisson(18, n).clip(0, 90)
    years = np.round(rng.uniform(0.2, 15, n), 1)

    night = (hour < 5).astype(float)
    z = (-3.75
         + 1.7 * night
         + 1.35 * (remote == '是')
         + 0.95 * (merchant == '跨境购物')
         + 0.045 * (cnt30 - 18)
         + 0.00011 * (amount - 150)
         - 0.16 * years)
    prob = 1 / (1 + np.exp(-z))
    fraud = np.where(rng.random(n) < prob, '是', '否')

    header = ['交易金额(元)', '交易时段', '商户类别', '是否异地交易', '距上次交易(小时)',
              '近30天交易笔数', '持卡年限(年)', '是否欺诈']
    rows = [[float(amount[i]), int(hour[i]), str(merchant[i]), str(remote[i]),
             float(gap_hour[i]), int(cnt30[i]), float(years[i]), str(fraud[i])]
            for i in range(n)]
    write('信用卡交易欺诈.csv', header, rows)


def mobile_tier() -> None:
    """聚类：没有目标列，四类套餐用户结构清晰。"""
    rng = np.random.default_rng(20261213)
    n = 320
    group = rng.choice([0, 1, 2, 3], n, p=[0.28, 0.30, 0.22, 0.20])
    specs = {
        0: dict(data=(48, 9), voice=(330, 70), sms=(18, 6), months=(52, 12), fee=(158, 22), broadband=0.70),
        1: dict(data=(3.2, 1.4), voice=(55, 25), sms=(4, 3), months=(17, 9), fee=(36, 8), broadband=0.10),
        2: dict(data=(8.5, 3.0), voice=(470, 90), sms=(62, 18), months=(74, 20), fee=(88, 15), broadband=0.35),
        3: dict(data=(23, 6), voice=(185, 45), sms=(12, 5), months=(61, 16), fee=(129, 18), broadband=0.95),
    }

    def pick(key: str, lo=None) -> np.ndarray:
        """从某字段的正态分布里按组采样，可设置截断下界。"""
        out = np.zeros(n)
        for g, spec in specs.items():
            mu, sd = spec[key]
            mask = group == g
            out[mask] = rng.normal(mu, sd, mask.sum())
        return out if lo is None else out.clip(lo)

    data = pick('data', 0).round(1)
    voice = pick('voice', 0).round(0)
    sms = pick('sms', 0).round(0)
    months = pick('months', 1).round(0)
    fee = pick('fee', 5).round(0)
    broadband = np.array([str('是') if rng.random() < specs[g]['broadband'] else str('否') for g in group],
                         dtype=object)

    header = ['月均流量(GB)', '月均通话(分钟)', '月均短信(条)', '在网时长(月)', '月均消费(元)', '是否办理宽带']
    rows = [[float(data[i]), int(voice[i]), int(sms[i]), int(months[i]), int(fee[i]), str(broadband[i])]
            for i in range(n)]
    write('手机套餐用户分层.csv', header, rows)


def restaurant_satisfaction() -> None:
    """三分类且有序：低/中/高，含两项缺失、一项文本列。"""
    rng = np.random.default_rng(20261214)
    n = 360
    wait = np.round(rng.normal(18, 7, n).clip(2, 60), 0)
    taste = np.round(rng.normal(4.1, 0.6, n).clip(1, 5), 1)
    service = np.round(rng.normal(4.0, 0.7, n).clip(1, 5), 1)
    env = np.round(rng.normal(3.9, 0.7, n).clip(1, 5), 1)
    spend = np.round(rng.normal(78, 26, n).clip(28, 220), 0)
    weekend = rng.choice(['是', '否'], n, p=[0.40, 0.60])

    score = (0.34 * taste + 0.32 * service + 0.20 * env
             - 0.022 * wait + 0.0011 * (spend - 78) + 0.06 * (weekend == '是')
             + rng.normal(0, 0.16, n))
    lo, hi = np.quantile(score, [0.27, 0.74])
    level = np.where(score <= lo, '低', np.where(score <= hi, '中', '高'))

    wait_o = wait.astype(object)
    spend_o = spend.astype(object)
    for idx in rng.choice(n, 14, replace=False):
        wait_o[idx] = ''
    for idx in rng.choice(n, 9, replace=False):
        spend_o[idx] = ''

    header = ['等待时间(分钟)', '菜品评分', '服务评分', '环境评分', '人均消费(元)', '是否周末', '满意度等级']
    rows = [[wait_o[i], float(taste[i]), float(service[i]), float(env[i]),
             spend_o[i], str(weekend[i]), str(level[i])] for i in range(n)]
    write('餐厅顾客满意度.csv', header, rows)


def staff_attrition() -> None:
    """二分类、轻度不平衡，月薪与晋升次数跨度约 3000 倍。"""
    rng = np.random.default_rng(20261215)
    n = 420
    age = rng.normal(34, 8, n).clip(21, 60).round(0)
    tenure = np.round(rng.normal(5.5, 3.8, n).clip(0.3, 25), 1)
    salary = np.round(rng.lognormal(8.8, 0.34, n).clip(3500, 45000), 0)
    dept = rng.choice(['技术', '销售', '运营', '财务', '人事'], n, p=[0.34, 0.28, 0.20, 0.10, 0.08])
    overtime = rng.choice(['是', '否'], n, p=[0.38, 0.62])
    sat = np.round(rng.normal(3.3, 0.9, n).clip(1, 5), 1)
    promo = rng.choice([0, 1, 2, 3], n, p=[0.50, 0.30, 0.15, 0.05])

    z = (-1.55
         + 0.85 * (overtime == '是')
         - 0.95 * (sat - 3.3)
         - 0.55 * promo
         - 0.00013 * (salary - 6600)
         - 0.045 * (tenure - 5.5)
         + 0.35 * (dept == '销售'))
    prob = 1 / (1 + np.exp(-z))
    leave = np.where(rng.random(n) < prob, '是', '否')

    header = ['年龄', '工龄(年)', '月薪(元)', '部门', '是否加班', '满意度评分', '近一年晋升次数', '是否离职']
    rows = [[int(age[i]), float(tenure[i]), int(salary[i]), str(dept[i]), str(overtime[i]),
             float(sat[i]), int(promo[i]), str(leave[i])] for i in range(n)]
    write('员工离职预测.csv', header, rows)


if __name__ == '__main__':
    clinic_wait()
    card_fraud()
    mobile_tier()
    restaurant_satisfaction()
    staff_attrition()
    print(f'输出目录：{OUT_DIR}')
