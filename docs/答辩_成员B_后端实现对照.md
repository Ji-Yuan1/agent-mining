# 答辩_成员B_后端实现对照（数据管理与工具层）

> 用法：每个功能只讲四件事——**干什么 → 在哪（文件:行号）→ 谁调谁（3~5 步）→ 关键逻辑一两句**。
> 行号取自当前代码；`core/pipeline.py`、`core/agent/`、`core/advisor.py` 是别人的模块，只标位置不展开。

## 0. 我负责什么

| 模块 | 文件（相对路径） | 一句话 |
| --- | --- | --- |
| 数据管理 | `core/dataset_manager.py`（517 行） | SQLite 存元数据、6 个内置数据集、CSV 上传入库、改名/改目标列/删除 |
| 数据目录 | `data/builtin/`、`data/uploads/`、`data/registry.db` | 内置与上传的 CSV、上传数据旁的 json、本地注册表 |
| 工具契约 | `core/tool_registry.py`（197 行） | 统一声明参数、统一校验、统一调用、统一报错 |
| 30 个工具 | `core/tools/`（8 个文件） | T01—T30 的算法实现 |
| 演示与证据 | `演示数据集/`、`examples/run_tool.py`、`scripts/audit_tools.py` | 演示数据、单工具调用示例、工具审计 |

三个约定（后面反复用到）：工具规格 `ToolSpec`（`core/tool_registry.py:24-35`）、统一返回 `{status,data,figure,metrics,message,state}`（`core/tool_registry.py:58-68`）、数据集记录字段（`core/dataset_manager.py:33-46`）。

---

## 1. 启动时导入 6 个内置数据集

- **干什么**：第一次打开页面，把 6 个 sklearn 数据集变成可下拉的数据集，断网也能用。
- **在哪**：`app.py:852-856`（`boot()` 调 `ensure_builtin()`）；`core/dataset_manager.py:327-369`（主流程）、`24-31`（6 个数据集清单）、`299-306`（建库）、`320-324`（读自带 CSV）。
- **调用链**：`app.py:855` → `ensure_builtin()`（`327`）→ `init_db()`（`299`）建表 → 逐个读 `data/builtin/<名字>.csv`（`339-345`）→ `infer_task_type`（`117`）判任务类型 → `_insert`（`309`）写一行。
- **关键逻辑**：仓库已带 CSV 就直接读、没有才调 sklearn 再落盘；已存在的跳过，所以第二次启动什么也不做；某个数据集加载失败只记一笔（`_mark_skip`，`81-85`）不影响其他。

## 2. 侧栏数据集下拉与切换

- **干什么**：列出所有数据集，选中哪份，后面所有工具就用哪份数据。
- **在哪**：`app.py:1738-1743`（下拉框）、`app.py:1585-1600`（取列表 + `label_of` 拼显示文本）、`app.py:1761`（取数据）、`core/dataset_manager.py:372-380`（`list_datasets`）、`391-400`（`get_dataset`）。
- **调用链**：`list_datasets()`（`372`）→ 拼成 `[内置]/[上传] 名称（分类，150 行 × 4 特征）`→ 下拉选中拿到 `dataset_id` → `_load_frame`（`app.py:49-56`）→ `get_dataset`（`391`）返回 `df` 和 `meta`。
- **关键逻辑**：`get_dataset` 是唯一取数入口，先查注册表再 `pd.read_csv`；同一份数据用“编号 + 校验和”缓存，切模式不重复读；切换时若已有步骤链会先弹确认（`app.py:1722-1735`），避免误清空。

## 3. 上传 CSV 并入库（我主讲的部分）

- **干什么**：选一个 CSV，确认目标列，点入库，数据进库并自动切过去。
- **在哪**：按钮 `app.py:1814-1818`；面板 `app.py:1490-1579`（选文件 `1507`、预览 `1515`、目标列 `1532`、推断任务类型 `1537`、入库 `1552`）；后端 `core/dataset_manager.py:174-200`（`read_csv_any`）、`403-449`（`save_dataset`）。
- **调用链**：`_preview_frame`（`app.py:26-29`，只读前 500 行）→ `read_csv_any`（`174`，编码/分隔符重试 + 列名规范化）→ `save_dataset`（`403`）→ `_insert`（`309`）+ `_write_sidecar`（`223`）→ `app.py:1707-1715` 自动切到新数据集。
- **关键逻辑**：编码按 UTF-8 → GB18030 逐个试；目标列默认最后一列，可选“不设目标列（按聚类处理）”；用整表内容的 SHA-256 去重（`426-429`），重复上传直接拒绝并自动切到已有那条（`app.py:1558-1569`）；数据写 `data/uploads/u_xxx.csv`，同名 `.json` 记住名称与目标列，换机器重建注册表也不会丢。

## 4. 管理数据集：改名 / 改目标列 / 删除

- **干什么**：上传的数据可以改显示名、随时改目标列（决定分类还是聚类）、删掉。
- **在哪**：面板 `app.py:1820-1887`；后端 `core/dataset_manager.py:466-479`（`rename_dataset`）、`482-507`（`update_target`）、`452-463`（`delete_dataset`）。
- **调用链**：改目标列 → `update_target`（`482`）→ 只读表头 `nrows=0`（`495`）→ 校验列名 → `infer_task_type` 重算任务类型（`499`）→ 只 `UPDATE` 注册表（`501-503`）。
- **关键逻辑**：只改“哪一列是答案”的标记，数据文件一个字节都不动，所以秒级生效、原始数据保留；改名只改 `name`，编号与文件不变；删除会同时删 CSV、json 与注册表行，界面删前必须勾选确认（`app.py:1879-1881`）。

## 5. 手动流程里“选工具、填参数”

- **干什么**：把 30 个工具按类别列出来，选中就按它的参数声明自动生成控件。
- **在哪**：`app.py:2017-2063`（工具面板）、`app.py:743-783`（`_render_param_widget`）；`core/tool_registry.py:71-77`（`list_tools`）、`80-85`（`get_spec`）。
- **调用链**：`list_tools()`（`71`）→ 首次访问时 `_ensure_loaded`（`42`）导入 `core/tools`，各模块的 `@tool` 把自己注册进 `REGISTRY`（`48-55`）→ 界面按 `spec.params` 逐个渲染控件（`app.py:2052-2056`）→ 「加入步骤」写进 `steps`（`app.py:2061-2063`）。
- **关键逻辑**：参数类型决定控件（数字/勾选/下拉/多选列），列候选会自动排除目标列（`app.py:767-782`）；界面只读规格、拿不到函数，**绕不过校验**；新增工具只需写函数 + 装饰器 + 在 `core/tools/__init__.py:2` 里 import，界面自动出现。

## 6. 执行时工具怎么被调起来（契约层）

- **干什么**：步骤链一步接一步执行，每步都过同一套参数校验、同一套报错翻译。
- **在哪**：`core/pipeline.py:160`（别人模块，只标位置：`invoke(tool_id, ctx, params)`）；`core/tool_registry.py:176-197`（`invoke`）、`140-154`（`coerce_params`）、`157-173`（`_readable_error`）。
- **调用链**：`Pipeline.run` → `invoke`（`176`）→ ① 工具存在？→ ② `coerce_params` 校验参数（`183`）→ ③ `func(ctx, **参数)`（`187`）→ ④ 结果归一 / 异常翻中文（`188-196`）。
- **关键逻辑**：多写的参数直接拒绝（`143-146`），`"否"`/`"0"` 会正确变 `False`（`88-105`），数值超范围当场报错；底层报错翻译成“目标列有空值，先做 T01”这类可执行提示（`160-172`）；工具出错返回 `status='error'`，流程带着中文原因停下，不会算到底。

## 7. 30 个工具一览（编号 → 文件 → 行号）

> 下表简称的文件都在 `core/tools/` 下（例如 `preprocess.py` 即 `core/tools/preprocess.py`），行号是该文件内的行号。

| 类别 | 工具与行号 | 要点 |
| --- | --- | --- |
| 概览 | T30 `core/tools/profile.py:17-67` | 逐列类型、缺失、范围、最常见值，一屏看数据 |
| 预处理 | T01 `preprocess.py:21-48`、T02 `55-83`、T03 `94-121`、T04 `131-175`、T05 `186-208`、T06 `218-236` | 填充；标准化/归一化**只在训练集拟合**防泄漏；编码不碰目标列；划分自动分层；PCA 前先标准化 |
| 分类 | T07 `classify.py:51`、T08 `59`、T09 `68`、T10 `80`、T11 `90`、T12 `99` | 六种分类器共用一个 `_fit_predict`（`19-44`），预测列放第一列 |
| 分类评估 | T13 `classify.py:108-141`、T14 `147-175` | 指标附“多数类基线”和训练集准确率；混淆矩阵热力图 |
| 聚类 | T15 `cluster.py:33`、T16 `52`、T17 `73` | 簇标签写回数据；DBSCAN 单簇时直接提醒 |
| 聚类评估 | T18 `cluster.py:90-116` | 轮廓系数 + 按 0.5/0.35 给结论 |
| 可视化 | T19 `visualize.py:25`、T20 `43`、T21 `68`、T22 `99`、T23 `122`、T24 `150` | 图存 `outputs/figs/`，文件名带毫秒时间戳不覆盖 |
| 交叉验证 | T25 `evaluate.py:72-163` | 轮换 K 折，每折均值±标准差；可每折内部标准化 |
| 回归 | T26 `regression.py:55`、T27 `64`、T28 `73-91`、T29 `94-116` | 回归只用 MAE/RMSE/R²；预测-真实散点贴对角线 |

公共函数在 `core/tools/common.py`：`feature_columns`（`56-64`）挡非数值特征、`ensure_discrete_target`（`37-44`）挡连续目标做分类、`save_figure`（`67-74`）统一存图。

## 8. 证据（30 秒说清）

- `scripts/audit_tools.py`：与 sklearn/pandas 独立复算逐项比对（`42-54` 记录与容错、`62-83` 拦截绘图取真实入参、`665-687` 汇总并写 `outputs/tool_audit_result.json`）。
- `examples/run_tool.py:13-37`：命令行直接调 T05→T02→T08→T13，还故意传错参数演示中文报错——证明工具脱离界面可用。
- 测试：`tests/test_dataset.py`（入库/去重/改名/目标列/编码/旁文件）、`tests/test_tools.py`（注册表、参数校验、连续目标拒绝）、`tests/test_evaluate.py`、`tests/test_regression.py`。

## 9. 现场演示顺序（对应手册 4.2，约 1 分 30 秒）

1. 点侧栏「上传 CSV 数据集」（`app.py:1814`）→ 选 `演示数据集/健身房会员续费.csv`。
2. 指预览表：`read_csv_any` 前 500 行，列类型徽标标出文本/缺失。
3. 目标列选「是否续费」，任务类型自动定为分类（`infer_task_type`，`core/dataset_manager.py:117`）。
4. 点「入库」：解析、去重、写 `data/uploads`、写注册表与 json。
5. 看提示「已入库并切换到…」，侧栏展开「管理数据集」。
6. 把目标列临时改成「不设目标列」，说明只改标记、数据不动；收尾一句“30 个工具统一契约、可单独调用、有审计脚本”。

## 10. 常被追问的 5 个问题

| 问题 | 一句话答案 |
| --- | --- |
| 换机器上传的数据会丢吗？ | 不会，CSV 与 json 都在 `data/uploads`，启动时 `sync_uploads`（`core/dataset_manager.py:238-296`）自动补登记。 |
| 怎么保证不重复入库？ | 整表内容算 SHA-256 比对 `checksum`（`426-429`），重复直接拒绝并切到已有那条。 |
| 中文列名会不会被改坏？ | `_clean_columns`（`94-114`）只把标点空格折成下划线，中文明确保留。 |
| 参数写错会怎样？ | `coerce_params`（`140-154`）在计算前拒绝未声明参数与越界值，返回中文提示。 |
| 怎么证明工具算得对？ | `scripts/audit_tools.py` 用 sklearn/pandas 独立复算逐项比对，绘图还拦截真实入参核对。 |

## 11. 行号速查

| 想讲的点 | 翻这里 |
| --- | --- |
| 6 个内置数据集清单 | `core/dataset_manager.py:24-31` |
| CSV 编码/分隔符鲁棒读取 | `core/dataset_manager.py:156-200` |
| 中文列名规范化 | `core/dataset_manager.py:94-114` |
| 任务类型推断 | `core/dataset_manager.py:117-133` |
| CSV 入库主流程 | `core/dataset_manager.py:403-449` |
| 改名 / 改目标列 / 删除 | `core/dataset_manager.py:466-479`、`482-507`、`452-463` |
| 工具契约 | `core/tool_registry.py:10-35`、`48-55` |
| 参数校验 / 报错翻译 / 调用入口 | `core/tool_registry.py:140-154`、`157-173`、`176-197` |
| 上传面板 / 管理面板 | `app.py:1490-1579`、`app.py:1820-1887` |
| 选工具面板 / 参数控件 | `app.py:2017-2063`、`app.py:743-783` |
