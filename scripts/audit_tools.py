"""工具正确性审计：把每个工具的结果与独立实现（sklearn / pandas 直接算）逐项比对。

与 verify_cases.py 的区别：verify_cases 只检查流程能跑通、指标在预期区间；
本脚本检查「算出来的值对不对」——同一输入下，工具输出应与独立实现完全一致。

用法：python scripts/audit_tools.py（离线，不触网）
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.axes as maxes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, silhouette_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import dataset_manager  # noqa: E402
from core.agent import executor, intent as intent_parser  # noqa: E402
from core.tool_registry import get_spec, invoke, list_tools  # noqa: E402

ROWS: list[dict] = []
ARGS: list[tuple] = []  # 记录绘图函数收到的真实数据


def add(tool: str, item: str, ok: bool, detail: str = '') -> None:
    """追加一条审计结果并立即打印 PASS/FAIL。"""
    ROWS.append({'tool': tool, 'item': item, 'ok': bool(ok), 'detail': detail})
    print(f'{"PASS" if ok else "FAIL"}  {tool:4s} {item}  {detail}')


def guard(tool: str, item: str, fn) -> None:
    """执行一项检查，异常记为不通过而不是中断整个审计。"""
    try:
        ok, detail = fn()
    except Exception as exc:  # 审计脚本要跑完全部项目，单项异常不能中断
        ok, detail = False, f'异常 {type(exc).__name__}: {exc}'
    add(tool, item, ok, detail)


# ---------- 拦截绘图调用，拿到工具实际传给 matplotlib 的数据 ----------
_hist, _scatter, _imshow, _boxplot = (maxes.Axes.hist, maxes.Axes.scatter,
                                      maxes.Axes.imshow, maxes.Axes.boxplot)


def _hist_spy(self, x, *args, **kwargs):
    """拦截 Axes.hist，记下工具实际传入的直方图数据与分箱数。"""
    ARGS.append(('hist', np.asarray(x, dtype=float), kwargs.get('bins'))); return _hist(self, x, *args, **kwargs)


def _scatter_spy(self, x, y, *args, **kwargs):
    """拦截 Axes.scatter，记下工具实际传入的横纵坐标。"""
    ARGS.append(('scatter', np.asarray(x, dtype=float), np.asarray(y, dtype=float))); return _scatter(self, x, y, *args, **kwargs)


def _imshow_spy(self, x, *args, **kwargs):
    """拦截 Axes.imshow，记下工具实际传入的图像矩阵。"""
    ARGS.append(('imshow', np.asarray(x, dtype=float))); return _imshow(self, x, *args, **kwargs)


def _box_spy(self, x, *args, **kwargs):
    """拦截 Axes.boxplot，记下工具实际传入的各组箱线数据。"""
    ARGS.append(('boxplot', [np.asarray(v, dtype=float) for v in x])); return _boxplot(self, x, *args, **kwargs)


maxes.Axes.hist, maxes.Axes.scatter = _hist_spy, _scatter_spy
maxes.Axes.imshow, maxes.Axes.boxplot = _imshow_spy, _box_spy


def figure_nonblank(path) -> tuple[bool, str]:
    """确认图表文件真实存在且不是空白图。"""
    p = Path(str(path))
    if not p.exists():
        return False, '文件不存在'
    img = plt.imread(p)
    return img.size > 0 and float(np.std(img)) > 0.01, f'{p.stat().st_size // 1024} KB, std={float(np.std(img)):.3f}'


def step(ctx: dict, tool_id: str, params: dict | None = None) -> dict:
    """按 pipeline 的传递规则执行一步工具，返回输出。"""
    global ARGS
    ARGS = []
    out = invoke(tool_id, ctx, params)
    if out['status'] == 'error':
        raise RuntimeError(f'{tool_id} 执行失败：{out["message"]}')
    spec = get_spec(tool_id)
    if spec.category == 'preprocess' and out['data'] is not None:
        ctx['data'] = out['data']
    elif spec.category == 'cluster':
        ctx['data'] = out['state'].get('data', ctx['data'])
    ctx.update(out['state'])
    return out


def iris() -> pd.DataFrame:
    """取一份鸢尾花数据副本，供各项审计复用。"""
    df, _ = dataset_manager.get_dataset('iris')
    return df.copy()


def close(a, b, tol: float = 1e-6) -> bool:
    """判断两个数组或数值在容差内是否相等（默认 1e-6）。"""
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                            rtol=tol, atol=tol))


# ---------------- T01 缺失值填充 ----------------
def t01() -> None:
    """核对 T01：均值、中位数、常数、众数填充是否与 pandas 手算一致。"""
    base = iris()
    df = base.copy()
    df.loc[:9, 'sepal_length_cm'] = np.nan
    df.loc[:4, 'petal_width_cm'] = np.nan
    mean_ref = base.loc[10:, 'sepal_length_cm'].mean()
    median_ref = base.loc[5:, 'petal_width_cm'].median()

    def check_mean():
        out = invoke('T01', {'data': df, 'target': 'target'}, {'method': 'mean'})
        filled = out['data']['sepal_length_cm'][:10].unique()
        return (out['metrics']['filled'] == 15
                and close(filled, [mean_ref, mean_ref], 1e-9),
                f'填充值 {filled[0]:.6f} vs 剩余样本均值 {mean_ref:.6f}，填 15 个')

    def check_median():
        out = invoke('T01', {'data': df, 'target': 'target'}, {'method': 'median'})
        value = out['data']['petal_width_cm'][:5].iloc[0]
        return close(value, median_ref, 1e-9), f'填充值 {value:.6f} vs 中位数 {median_ref:.6f}'

    def check_constant():
        out = invoke('T01', {'data': df, 'target': 'target'},
                     {'method': 'constant', 'constant_value': -1.0, 'columns': ['sepal_length_cm']})
        filled = bool(out['data']['sepal_length_cm'][:10].eq(-1.0).all())
        return filled, '指定列的空值全部变为 -1'

    def check_text_mode():
        d = base.copy()
        d['style'] = ['long', 'mid', 'short'] * 50
        d.loc[:3, 'style'] = np.nan
        out = invoke('T01', {'data': d, 'target': 'target'}, {'method': 'mode', 'columns': ['style']})
        mode_ref = d['style'].mode(dropna=True).iloc[0]
        return out['data']['style'][:4].eq(mode_ref).all(), f'众数 {mode_ref}'

    guard('T01', '均值填充等于剩余样本均值', check_mean)
    guard('T01', '中位数填充等于剩余样本中位数', check_median)
    guard('T01', '常数填充取指定值', check_constant)
    guard('T01', '文本列按众数填充', check_text_mode)


# ---------------- T02/T03 标准化与归一化 ----------------
def t02_t03() -> None:
    """核对 T02/T03：标准化与归一化的统计量及与 sklearn 的一致性。"""
    df = iris()
    cols = [c for c in df.columns if c != 'target']

    def check_std():
        out = invoke('T02', {'data': df, 'target': 'target'}, {})
        mean_max = float(out['data'][cols].mean().abs().max())
        std_max = float((out['data'][cols].std(ddof=0) - 1).abs().max())
        ref = StandardScaler().fit_transform(df[cols])
        same = np.allclose(out['data'][cols].to_numpy(), ref, atol=1e-9)
        return (mean_max < 1e-9 and std_max < 1e-9 and same,
                f'均值偏差 {mean_max:.1e}，标准差偏差 {std_max:.1e}，与 StandardScaler 逐元素一致={same}')

    def check_minmax():
        out = invoke('T03', {'data': df, 'target': 'target'}, {'low': 0, 'high': 1})
        lo = float(out['data'][cols].min().min())
        hi = float(out['data'][cols].max().max())
        ref = MinMaxScaler().fit_transform(df[cols])
        return (close(lo, 0) and close(hi, 1) and np.allclose(out['data'][cols].to_numpy(), ref, atol=1e-9),
                f'实际区间 [{lo:.6f}, {hi:.6f}]，与 MinMaxScaler 一致')

    def check_bad_range():
        out = invoke('T03', {'data': df}, {'low': 5, 'high': 1})
        return out['status'] == 'error' and '下界' in out['message'], out['message']

    guard('T02', '零均值单位方差且与 StandardScaler 一致', check_std)
    guard('T03', '缩放到 [0,1] 且与 MinMaxScaler 一致', check_minmax)
    guard('T03', '非法区间被拒绝', check_bad_range)


# ---------------- T04 类别编码 ----------------
def t04() -> None:
    """核对 T04：标签编码、独热编码与目标列保护。"""
    df = iris()
    df['grade'] = ['甲', '乙', '丙'] * 50

    def check_label():
        out = invoke('T04', {'data': df, 'target': 'target'}, {'method': 'label', 'columns': ['grade']})
        ref = LabelEncoder().fit_transform(df['grade'].astype(str))
        same = np.array_equal(out['data']['grade'].to_numpy(), ref)
        covered = sorted(out['state']['label_map']['grade'].values()) == [0, 1, 2]
        return same and covered, f'与 LabelEncoder 一致={same}，映射 {out["state"]["label_map"]["grade"]}'

    def check_onehot():
        out = invoke('T04', {'data': df, 'target': 'target'}, {'method': 'onehot', 'columns': ['grade']})
        ref = pd.get_dummies(df, columns=['grade'])
        names_ok = [c for c in out['data'].columns if c.startswith('grade_')] == \
                   [c for c in ref.columns if c.startswith('grade_')]
        values_ok = np.array_equal(out['data'].filter(like='grade_').to_numpy().astype(int),
                                   ref.filter(like='grade_').to_numpy().astype(int))
        return names_ok and values_ok, f'列数 {out["data"].shape[1]} vs {ref.shape[1]}，取值一致={values_ok}'

    def check_target_untouched():
        out = invoke('T04', {'data': df, 'target': 'target'}, {'method': 'label'})
        return out['data']['target'].equals(df['target']), '标签编码不碰目标列'

    guard('T04', '标签编码与 LabelEncoder 一致', check_label)
    guard('T04', '独热编码与 get_dummies 一致', check_onehot)
    guard('T04', '默认不改动目标列', check_target_untouched)


# ---------------- T05 划分 ----------------
def t05() -> None:
    """核对 T05：同种子划分结果与 sklearn 一致，无目标列时报错。"""
    df = iris()

    def check_split():
        out = invoke('T05', {'data': df, 'target': 'target'}, {'test_size': 0.3, 'random_state': 42})
        train, test = out['state']['train'], out['state']['test']
        ref_train, ref_test = train_test_split(df, test_size=0.3, random_state=42, stratify=df['target'])
        same = list(train.index) == list(ref_train.index) and list(test.index) == list(ref_test.index)
        no_overlap = not set(train.index) & set(test.index)
        total = len(train) + len(test) == len(df)
        ratio = out['state']['test']['target'].value_counts(normalize=True).round(2).nunique() == 1
        return (same and no_overlap and total and ratio,
                f'训练 {len(train)} / 测试 {len(test)}，与 sklearn 同种子索引一致={same}，无重叠={no_overlap}')

    def check_no_target():
        out = invoke('T05', {'data': df.drop(columns=['target'])}, {})
        return out['status'] == 'error' and '目标列' in out['message'], out['message']

    guard('T05', '同种子划分结果与 sklearn 一致', check_split)
    guard('T05', '无目标列时给出明确报错', check_no_target)


# ---------------- T06 PCA ----------------
def t06() -> None:
    """核对 T06：PCA 得分与方差贡献率，以及维数越界校验。"""
    df = iris()
    cols = [c for c in df.columns if c != 'target']

    def check_pca():
        out = invoke('T06', {'data': df, 'target': 'target'}, {'n_components': 2})
        scaled = StandardScaler().fit_transform(df[cols])
        ref = PCA(n_components=2).fit_transform(scaled)
        got = out['data'][['PC1', 'PC2']].to_numpy()
        same = np.allclose(got, ref, atol=1e-6) or np.allclose(np.abs(got), np.abs(ref), atol=1e-6)
        ratio = PCA(n_components=2).fit(scaled).explained_variance_ratio_.sum()
        return (same and close(out['metrics']['explained_variance'], ratio, 1e-4),
                f'与 sklearn PCA 一致={same}，方差贡献率 {out["metrics"]["explained_variance"]} vs {ratio:.4f}')

    def check_too_many():
        out = invoke('T06', {'data': df, 'target': 'target'}, {'n_components': 9})
        return out['status'] == 'error' and '不得超过' in out['message'], out['message']

    guard('T06', '主成分得分与方差贡献率与 sklearn 一致', check_pca)
    guard('T06', '维数超过特征数时拒绝', check_too_many)


# ---------------- T07-T12 六种分类器 ----------------
def classifiers() -> None:
    """核对 T07~T14：六种分类器的预测、指标、混淆矩阵与树深。"""
    df = iris()
    ctx: dict = {'data': df, 'target': 'target'}
    step(ctx, 'T05', {'test_size': 0.3, 'random_state': 42})
    train, test = ctx['train'], ctx['test']
    feats = [c for c in train.columns if c != 'target']
    y_train, y_test = train['target'], test['target']

    cases = {
        'T07': ('K 近邻', KNeighborsClassifier(n_neighbors=5, metric='minkowski'), {'n_neighbors': 5}),
        'T08': ('朴素贝叶斯', GaussianNB(var_smoothing=1e-9), {}),
        'T09': ('决策树', DecisionTreeClassifier(max_depth=5, criterion='gini', random_state=42), {'max_depth': 5}),
        'T10': ('随机森林', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42), {}),
        'T11': ('支持向量机', SVC(C=1.0, kernel='rbf', random_state=42), {}),
        'T12': ('逻辑回归', LogisticRegression(C=1.0, max_iter=300, n_jobs=1), {}),
    }
    for tool_id, (label, ref_model, params) in cases.items():
        def check(tool_id=tool_id, label=label, ref_model=ref_model, params=params):
            out = step(ctx, tool_id, params)
            ref_model.fit(train[feats], y_train)
            ref_pred = ref_model.predict(test[feats])
            same = np.array_equal(np.asarray(ctx['pred']), ref_pred)
            acc_tool = accuracy_score(y_test, ctx['pred'])
            acc_ref = accuracy_score(y_test, ref_pred)
            return (same and close(acc_tool, acc_ref),
                    f'{label}预测逐条一致={same}，准确率 {acc_tool:.4f} vs sklearn {acc_ref:.4f}')
        guard(tool_id, f'{label}与 sklearn 同参数同结果', check)

    def check_metrics():
        out = step(ctx, 'T13', {'average': 'macro'})
        y_true, pred = ctx['y_true'], ctx['pred']
        ref = {'accuracy': accuracy_score(y_true, pred),
               'precision': precision_score(y_true, pred, average='macro', zero_division=0),
               'recall': recall_score(y_true, pred, average='macro', zero_division=0),
               'f1': f1_score(y_true, pred, average='macro', zero_division=0)}
        ok = all(close(out['metrics'][k], ref[k], 1e-4) for k in ref) and out['metrics']['n_samples'] == len(y_true)
        return ok, '、'.join(f'{k}={out["metrics"][k]}' for k in ref)

    def check_cm():
        out = step(ctx, 'T14', {})
        labels = sorted(pd.unique(ctx['y_true']).tolist())
        ref = confusion_matrix(ctx['y_true'], ctx['pred'], labels=labels)
        got = out['data'].iloc[:, 1:].to_numpy()
        fig_ok, fig_info = figure_nonblank(out['figure'])
        sums = got.sum() == len(ctx['y_true'])
        return (np.array_equal(got, ref) and fig_ok and sums,
                f'矩阵与 sklearn 一致={np.array_equal(got, ref)}，元素总和 {int(got.sum())}，{fig_info}')

    def check_tree_depth():
        out = step(ctx, 'T09', {'max_depth': 5})
        return out['metrics']['tree_depth'] <= 5, f'实际树深 {out["metrics"]["tree_depth"]} ≤ 5'

    guard('T13', '四项指标与 sklearn 逐项一致（macro）', check_metrics)
    guard('T14', '混淆矩阵与 sklearn 一致且图表可渲染', check_cm)
    guard('T09', '树深不大于是设定的最大深度', check_tree_depth)


# ---------------- T15/T16/T17/T18 聚类 ----------------
def clusters() -> None:
    """核对 T15~T18：三种聚类标签与轮廓系数。"""
    df = iris()
    feats = [c for c in df.columns if c != 'target']

    def check_kmeans():
        ctx = {'data': df, 'target': 'target'}
        out = step(ctx, 'T15', {'n_clusters': 3, 'random_state': 42})
        ref = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10).fit(df[feats])
        ari = adjusted_rand_score(ref.labels_, np.asarray(ctx['labels']))
        manual_inertia = float(((df[feats].to_numpy() - ref.cluster_centers_[ref.labels_]) ** 2).sum())
        sizes = out['metrics']['sizes']
        return (close(ari, 1.0, 1e-9) and close(out['metrics']['inertia'], manual_inertia, 1e-3)
                and sum(sizes.values()) == len(df),
                f'与标签一致 ARI={ari:.4f}，惯性 {out["metrics"]["inertia"]} vs 手算 {manual_inertia:.3f}，簇大小 {sizes}')

    def check_dbscan():
        ctx = {'data': df, 'target': 'target'}
        out = step(ctx, 'T16', {'eps': 0.35, 'min_samples': 5})
        ref = DBSCAN(eps=0.35, min_samples=5).fit_predict(df[feats].to_numpy())
        got = np.asarray(ctx['labels'])
        same = np.array_equal(got, ref)
        k = len(set(ref)) - (1 if -1 in ref else 0)
        noise = int((ref == -1).sum())
        return (same and out['metrics']['n_clusters'] == k and out['metrics']['noise'] == noise,
                f'与 sklearn 标签一致={same}，{k} 簇、噪声 {noise}')

    def check_agglo():
        ctx = {'data': df, 'target': 'target'}
        out = step(ctx, 'T17', {'n_clusters': 3, 'linkage': 'ward'})
        ref = AgglomerativeClustering(n_clusters=3, linkage='ward').fit_predict(df[feats].to_numpy())
        ari = adjusted_rand_score(ref, np.asarray(ctx['labels']))
        return close(ari, 1.0, 1e-9), f'与 sklearn 分区一致 ARI={ari:.4f}'

    def check_silhouette():
        ctx = {'data': df, 'target': 'target'}
        step(ctx, 'T15', {'n_clusters': 3, 'random_state': 42})
        out = step(ctx, 'T18', {'metric': 'euclidean'})
        ref = silhouette_score(df[feats].to_numpy(), np.asarray(ctx['labels']))
        return close(out['metrics']['silhouette'], ref, 1e-4), f'{out["metrics"]["silhouette"]} vs sklearn {ref:.4f}'

    def check_single_cluster():
        ctx = {'data': df, 'target': 'target', 'labels': pd.Series([0] * len(df))}
        out = invoke('T18', ctx, {'metric': 'euclidean'})
        return out['status'] == 'error' and '两个簇' in out['message'], out['message']

    guard('T15', 'K 均值标签与惯性可由 sklearn 复算', check_kmeans)
    guard('T16', 'DBSCAN 标签、簇数、噪声数与 sklearn 一致', check_dbscan)
    guard('T17', '层次聚类分区与 sklearn 一致', check_agglo)
    guard('T18', '轮廓系数与 sklearn 一致', check_silhouette)
    guard('T18', '只有一个簇时拒绝计算', check_single_cluster)


# ---------------- T19-T24 六种可视化 ----------------
def visuals() -> None:
    """核对 T19~T24：六种图实际绘入的数据与矩阵。"""
    df = iris()

    def check_hist():
        out = step({'data': df, 'target': 'target'}, 'T19', {'column': 'petal_length_cm', 'bins': 15})
        kind, data, bins = ARGS[-1]
        ref = df['petal_length_cm'].dropna().to_numpy()
        counts, _ = np.histogram(ref, bins=bins)
        fig_ok, info = figure_nonblank(out['figure'])
        return (kind == 'hist' and bins == 15 and np.allclose(np.sort(data), np.sort(ref))
                and out['metrics']['column'] == 'petal_length_cm' and fig_ok,
                f'绘入 {len(data)} 个样本（数据源 {len(ref)} 个），分箱 {bins}，{info}')

    def check_box():
        out = step({'data': df, 'target': 'target'}, 'T20', {'column': 'sepal_width_cm', 'group_by': 'target'})
        kind, groups = ARGS[-1]
        ref = [g['sepal_width_cm'].dropna().to_numpy() for _, g in df.groupby('target')]
        same = len(groups) == len(ref) and all(np.allclose(np.sort(a), np.sort(b)) for a, b in zip(groups, ref))
        fig_ok, info = figure_nonblank(out['figure'])
        return kind == 'boxplot' and same and fig_ok, f'3 组箱线数据与源数据一致={same}，{info}'

    def check_scatter():
        out = step({'data': df, 'target': 'target'}, 'T21', {'x': 'sepal_length_cm', 'y': 'petal_width_cm'})
        kind, xs, ys = ARGS[-1]
        ok = kind == 'scatter' and np.allclose(xs, df['sepal_length_cm']) and np.allclose(ys, df['petal_width_cm'])
        fig_ok, info = figure_nonblank(out['figure'])
        return ok and fig_ok, f'横纵坐标与源列一致={ok}，{info}'

    def check_heatmap():
        out = step({'data': df, 'target': 'target'}, 'T22', {'method': 'pearson'})
        kind, matrix = ARGS[-1]
        cols = [c for c in df.columns if c != 'target']
        ref = df[cols].corr('pearson').to_numpy()
        ok = kind == 'imshow' and np.allclose(matrix, ref, atol=1e-9)
        fig_ok, info = figure_nonblank(out['figure'])
        return ok and fig_ok, f'热力图矩阵与 df.corr 逐元素一致={ok}，{info}'

    def check_cluster_plot():
        ctx = {'data': df, 'target': 'target'}
        step(ctx, 'T15', {'n_clusters': 3, 'random_state': 42})
        out = step(ctx, 'T23', {'label_col': 'cluster'})
        kinds = [a for a in ARGS if a[0] == 'scatter']
        n_points = sum(len(a[1]) for a in kinds)
        ok = len(kinds) == 3 and n_points == len(df) and out['metrics']['clusters'] == 3
        fig_ok, info = figure_nonblank(out['figure'])
        return ok and fig_ok, f'{len(kinds)} 个簇各一组散点，合计 {n_points} 点，{info}'

    def check_confusion_plot():
        ctx = {'data': df, 'target': 'target'}
        step(ctx, 'T05', {'test_size': 0.3, 'random_state': 42})
        step(ctx, 'T08', {})
        step(ctx, 'T13', {})
        out = step(ctx, 'T24', {})
        kind, matrix = ARGS[-1]
        ref = confusion_matrix(ctx['y_true'], ctx['pred'])
        ok = kind == 'imshow' and np.array_equal(matrix, ref)
        fig_ok, info = figure_nonblank(out['figure'])
        return ok and fig_ok, f'图内矩阵与 sklearn 混淆矩阵一致={ok}，{info}'

    guard('T19', '直方图绘入的样本与指定列一致', check_hist)
    guard('T20', '箱线图分组数据与源数据一致', check_box)
    guard('T21', '散点图横纵坐标取自指定列', check_scatter)
    guard('T22', '热力图矩阵等于相关系数矩阵', check_heatmap)
    guard('T23', '聚类图按簇着色且点数等于样本数', check_cluster_plot)
    guard('T24', '混淆矩阵图内数值与 sklearn 一致', check_confusion_plot)


# ---------------- T25 交叉验证 ----------------
def cross_validation() -> None:
    """核对 T25：各折均值、分层退化与样本不足的报错。"""
    df = iris()
    ctx: dict = {'data': df, 'target': 'target'}
    feats = [c for c in df.columns if c != 'target']

    def check_folds():
        out = step(ctx, 'T25', {'algo': 'T10', 'folds': 5, 'stratify': True, 'random_state': 42})
        ref = cross_validate(RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
                             df[feats], df['target'],
                             cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                             scoring='accuracy')['test_score']
        # 工具指标保留 4 位小数，容差取 1e-3
        mean_ok = close(out['metrics']['cv_accuracy_mean'], float(np.mean(ref)), tol=1e-3)
        fold_ok = len(out['data']) == 5
        fig_ok, info = figure_nonblank(out['figure'])
        return (mean_ok and fold_ok and fig_ok,
                f'5 折均值 {out["metrics"]["cv_accuracy_mean"]:.4f} vs sklearn {np.mean(ref):.4f}；{info}')
    guard('T25', '交叉验证各折均值与 sklearn 复算一致', check_folds)

    def check_fallback():
        small = pd.DataFrame({'a': list(range(10)),
                              'target': [0] * 8 + [1, 1]})
        out = invoke('T25', {'data': small, 'target': 'target'}, {'folds': 5, 'stratify': True})
        return out['status'] == 'success' and '自动改为普通分折' in out['message'], out['message']
    guard('T25', '某类样本少于折数时自动退回普通分折', check_fallback)

    def check_reject():
        tiny = pd.DataFrame({'a': [1, 2, 3, 4], 'target': [0, 1, 0, 1]})
        out = invoke('T25', {'data': tiny, 'target': 'target'}, {'folds': 5})
        return out['status'] == 'error' and '不够分' in out['message'], out['message']
    guard('T25', '样本不足以分折时明确拒绝而非报底层异常', check_reject)


def fig_info(text: str) -> str:
    """原样返回文本，保留给审计输出格式使用。"""
    return text


# ---------------- T26-T29 回归 ----------------
def regression_tools() -> None:
    """核对 T26~T29：回归预测、指标、对比图与文本目标拦截。"""
    df, _ = dataset_manager.get_dataset('diabetes')
    df = df.copy()
    ctx: dict = {'data': df, 'target': 'target'}
    step(ctx, 'T05', {'test_size': 0.3, 'random_state': 42, 'stratify': False})
    train, test = ctx['train'], ctx['test']
    feats = [c for c in train.columns if c != 'target']

    def check_linear():
        out = step(ctx, 'T26', {'fit_intercept': True})
        ref = LinearRegression(fit_intercept=True).fit(train[feats], train['target'])
        ref_pred = ref.predict(test[feats])
        same = np.allclose(np.asarray(ctx['pred'], dtype=float), ref_pred, atol=1e-8)
        gap = float(np.abs(np.asarray(ctx['pred'], dtype=float) - ref_pred).max())
        return same and out['metrics']['algorithm'], \
            f'{len(ref_pred)} 条预测逐条一致={same}，最大偏差 {gap:.2e}，算法 {out["metrics"]["algorithm"]}'

    def check_forest_reg():
        out = step(ctx, 'T27', {'n_estimators': 100, 'max_depth': 10})
        ref = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=1)
        ref.fit(train[feats], train['target'])
        ref_pred = ref.predict(test[feats])
        same = np.allclose(np.asarray(ctx['pred'], dtype=float), ref_pred, atol=1e-6)
        gap = float(np.abs(np.asarray(ctx['pred'], dtype=float) - ref_pred).max())
        return same, f'{len(ref_pred)} 条预测逐条一致={same}，最大偏差 {gap:.2e}'

    def check_reg_metrics():
        out = step(ctx, 'T28', {})
        y_true = np.asarray(ctx['y_true'], dtype=float)
        pred = np.asarray(ctx['pred'], dtype=float)
        ref = {'mae': float(mean_absolute_error(y_true, pred)),
               'rmse': float(np.sqrt(mean_squared_error(y_true, pred))),
               'r2': float(r2_score(y_true, pred))}
        ok = all(close(out['metrics'][key], ref[key], 1e-4) for key in ref)
        return ok, '、'.join(f'{key}={out["metrics"][key]} vs {ref[key]:.4f}' for key in ref)

    def check_pred_plot():
        out = step(ctx, 'T29', {})
        kind, xs, ys = ARGS[-1]
        y_true = np.asarray(ctx['y_true'], dtype=float)
        pred = np.asarray(ctx['pred'], dtype=float)
        pair_ok = ((np.allclose(np.sort(xs), np.sort(y_true)) and np.allclose(np.sort(ys), np.sort(pred)))
                   or (np.allclose(np.sort(xs), np.sort(pred)) and np.allclose(np.sort(ys), np.sort(y_true))))
        fig_ok, info = figure_nonblank(out['figure'])
        return kind == 'scatter' and pair_ok and fig_ok, f'散点取真实值与预测值成对={pair_ok}，{info}'

    def check_reject_text_target():
        bad = pd.DataFrame({'x': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                            'y': ['甲', '乙', '丙', '丁', '戊', '己']})
        bad_ctx: dict = {'data': bad, 'target': 'y'}
        step(bad_ctx, 'T05', {'test_size': 0.5, 'stratify': False})
        out = invoke('T26', bad_ctx, {})
        return out['status'] == 'error' and '数值' in out['message'], out['message'][:60]

    guard('T26', '线性回归预测与 sklearn 逐条一致', check_linear)
    guard('T27', '随机森林回归预测与 sklearn 逐条一致', check_forest_reg)
    guard('T28', 'MAE/RMSE/R² 与 sklearn 一致', check_reg_metrics)
    guard('T29', '预测对比图取真实值与预测值成对', check_pred_plot)
    guard('T26', '目标列不是数值时拒绝执行', check_reject_text_target)


# ---------------- T30 数据概览 ----------------
def profile_tool() -> None:
    """核对 T30：概览的行列统计与缺失计数。"""
    df, _ = dataset_manager.get_dataset('iris')

    def check_profile():
        out = invoke('T30', {'data': df, 'target': 'target'}, {})
        table = out['data']
        names = [str(v).replace('（目标列）', '') for v in table['列名']]
        ok = (out['metrics']['n_rows'] == len(df) and out['metrics']['n_cols'] == df.shape[1]
              and len(table) == df.shape[1] and names == list(df.columns))
        return ok, (f'{out["metrics"]["n_rows"]} 行 {out["metrics"]["n_cols"]} 列，'
                    f'逐列 {len(table)} 行，缺失合计 {out["metrics"]["n_missing"]}')

    def check_missing():
        d = df.copy()
        d.loc[:4, 'sepal_length_cm'] = np.nan
        out = invoke('T30', {'data': d, 'target': 'target'}, {})
        return out['metrics']['n_missing'] == 5, f'构造 5 个缺失，统计到 {out["metrics"]["n_missing"]}'

    guard('T30', '概览的规模与逐列统计与数据一致', check_profile)
    guard('T30', '缺失值总数与数据一致', check_missing)


# ---------------- 数据管理与智能体 ----------------
def dataset_layer() -> None:
    """核对数据管理层：CSV 入库闭环与任务类型推断。"""
    df = iris().head(30)

    def check_roundtrip():
        raw = df.to_csv(index=False).encode('utf-8')
        rec = dataset_manager.save_dataset(raw, 'audit_tmp.csv', '审计临时表', 'target')
        got, meta = dataset_manager.get_dataset(rec['dataset_id'])
        same = got.shape == df.shape and meta['n_samples'] == len(df)
        dataset_manager.delete_dataset(rec['dataset_id'])
        gone = dataset_manager.find_dataset(rec['dataset_id']) is None
        return same and gone and meta['task_type'] == 'classification', \
            f'入库 {rec["dataset_id"]}，取回形状 {got.shape}，删除后记录已消失={gone}'

    def check_type_infer():
        housing, _ = dataset_manager.get_dataset('california_housing')
        ok = (dataset_manager.infer_task_type(df, 'target') == 'classification'
              and dataset_manager.infer_task_type(housing, 'target') == 'regression')
        return ok, '离散整数目标→分类；连续目标→回归'

    guard('数据管理', 'CSV 入库→取用→删除闭环', check_roundtrip)
    guard('数据管理', '任务类型推断（离散=分类，连续=回归）', check_type_infer)


def agent_layer() -> None:
    """核对智能体层：任务书示例、聚类、可视化、澄清与回归。"""
    doc_q = '对鸢尾花数据集，用朴素贝叶斯进行分类，并给出分类结果的精确率和召回率'

    def check_doc_example():
        parsed = intent_parser.parse(doc_q)
        ok = (parsed['task_type'] == 'classification' and parsed['algorithm'] == 'T08'
              and [d['dataset_id'] for d in parsed['datasets']] == ['iris'] and parsed['need_metrics'])
        return ok, f'task={parsed["task_type"]}, algo={parsed["algorithm"]}, dataset={[d["dataset_id"] for d in parsed["datasets"]]}'

    def check_doc_result():
        res = executor.run_task(doc_q, save_record=False)
        m = res['metrics']
        # 独立复算：同样的规则流程在 sklearn 上重做一遍
        df = iris()
        tr, te = train_test_split(df, test_size=0.3, random_state=42, stratify=df['target'])
        feats = [c for c in df.columns if c != 'target']
        model = GaussianNB().fit(tr[feats], tr['target'])
        pred = model.predict(te[feats])
        ref = {'accuracy': accuracy_score(te['target'], pred),
               'precision': precision_score(te['target'], pred, average='macro', zero_division=0),
               'recall': recall_score(te['target'], pred, average='macro', zero_division=0)}
        ok = res['status'] == 'success' and all(close(m[k], ref[k], 1e-4) for k in ref)
        return ok, f'准确率 {m["accuracy"]} vs 复算 {ref["accuracy"]:.4f}；精确率 {m["precision"]} vs {ref["precision"]:.4f}'

    def check_cluster_task():
        res = executor.run_task('把鸢尾花分成 3 类，看看每一类长什么样', save_record=False)
        m = res['metrics']
        return (res['status'] == 'success' and m['n_clusters'] == 3 and m['silhouette'] > 0.3,
                f'3 簇，轮廓系数 {m["silhouette"]}')

    def check_viz_task():
        res = executor.run_task('帮我看下红酒数据里各个特征之间有没有关系', save_record=False)
        ids = [t['tool_id'] for t in res['trace']]
        return (res['status'] == 'success' and ids == ['T22'] and res['dataset']['dataset_id'] == 'wine',
                f'步骤 {ids}，数据集 {res["dataset"]["dataset_id"]}')

    def check_missing_dataset():
        res = executor.run_task('帮我做一个分类', save_record=False)
        return res['status'] == 'need_clarification', res['status']

    def check_regression():
        res = executor.run_task('预测加州房价', save_record=False)
        m = res.get('metrics') or {}
        ok = res['status'] == 'success' and 'r2' in m and 'rmse' in m
        return ok, f'{res["status"]}，R²={m.get("r2")}，RMSE={m.get("rmse")}'

    guard('智能体', '任务书示例句解析出分类/朴素贝叶斯/鸢尾花', check_doc_example)
    guard('智能体', '任务书示例句的指标可由 sklearn 独立复算', check_doc_result)
    guard('智能体', '聚类语句自动选 3 簇并给轮廓系数', check_cluster_task)
    guard('智能体', '相关性语句自动选热力图与对应数据集', check_viz_task)
    guard('智能体', '缺数据集时要求澄清而不是瞎猜', check_missing_dataset)
    guard('智能体', '回归语句自动跑通并给出 R² 与 RMSE', check_regression)


def main() -> None:
    """运行全部审计项，把明细写入 outputs/tool_audit_result.json。"""
    print('=== 注册工具清单 ===')
    specs = list_tools()
    print(f'共 {len(specs)} 个：', '、'.join(f'{s.tool_id}{s.name}' for s in specs))
    t01(); t02_t03(); t04(); t05(); t06(); classifiers(); clusters(); visuals()
    cross_validation()
    regression_tools(); profile_tool()
    dataset_layer(); agent_layer()

    total = len(ROWS)
    passed = sum(1 for r in ROWS if r['ok'])
    print(f'\n=== 审计结果：{passed}/{total} 通过 ===')
    for r in ROWS:
        if not r['ok']:
            print(f'  未通过：{r["tool"]} {r["item"]} —— {r["detail"]}')
    out = ROOT / 'outputs' / 'tool_audit_result.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    out.write_text(json.dumps({'passed': passed, 'total': total, 'rows': ROWS},
                              ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'明细已写入 {out}')
    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
