# 基于智能体的数据挖掘自动化工具

课程项目（Python 项目开发实践）。把常用数据挖掘方法封装为 30 个可独立调用的工具，并内置从自然语言到工具编排的自动化链路。默认规则链路不联网、同一输入结果可复现；可选接入 OpenAI 兼容大模型增强解析、规划与解释，失败自动回退规则。

## 一、五个模块与实现位置

| 模块 | 实现位置 | 说明 |
| --- | --- | --- |
| 交互界面 | `app.py` | Streamlit 页面：数据集与上传管理、手动流程编排、自然语言输入、结果与图表展示 |
| 数据管理 | `core/dataset_manager.py` | SQLite 数据集注册表、6 个内置数据集离线导入、CSV 入库与统一取数接口 |
| 方法工具化 | `core/tool_registry.py`、`core/tools/` | 30 个工具（T01~T30），统一描述、参数校验与返回结构，可单独调用 |
| 完整流程 | `core/pipeline.py`、`core/compare.py` | 步骤栈编排、顺序与列名校验、保存/加载 JSON 复现、分支对比、运行记录 |
| 智能体自动化 | `core/agent/`、`core/advisor.py` | 意图解析、数据集打分检索、工具选配、执行解释、数据诊断与建议 |

## 二、快速开始

环境：Python 3.10 及以上（本项目在 3.11 上验证）。

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py      # 启动界面
python -m pytest -q                 # 136 项单元测试与界面冒烟
python examples\run_tool.py         # 单工具调用示例
```

界面三步上手：① 左侧选数据集（或点「上传 CSV 数据集」在主区面板预览前 5 行并入库）→ ② 顶部选模式：默认「自然语言」说一句话自动完成，熟悉后用「手动流程」自己编排（首屏只显示一行诊断摘要，可点「推荐下一步」；高级参数默认折叠）→ ③ 点「运行」或「执行流程」，在下方看结论、指标、图表，并可导出结果或下载完整 HTML 分析报告。

## 三、目录结构

```
agent-mining/
├─ app.py                  界面入口
├─ core/
│  ├─ dataset_manager.py   数据集注册表与取数
│  ├─ tool_registry.py     工具契约、参数校验与调用
│  ├─ pipeline.py          步骤栈编排与运行记录
│  ├─ advisor.py           数据集诊断与流程建议
│  ├─ compare.py           两条流程并排对比
│  ├─ tools/               T01~T30 工具实现
│  └─ agent/               intent.py（规则解析）、llm.py（可选大模型）、
│                          selector.py（检索与选配）、executor.py（执行与解释）
├─ data/
│  ├─ builtin/             6 个内置数据集 CSV（随仓库分发，离线可用）
│  └─ samples/             演示/验证用样例 CSV
├─ 演示数据集/             10 份可自行导入的演示 CSV 与说明.md
├─ scripts/                生成、检查与验证脚本
├─ tests/                  单元测试与界面冒烟测试
├─ examples/run_tool.py    单工具调用示例
├─ outputs/                运行时生成：flow.json、figs/、runs/、验证记录（不入库）
├─ .env.example            大模型接口配置模板
├─ pyproject.toml          pytest 与 ruff 配置
├─ requirements.txt
├─ README.md               本文件
├─ ROADMAP.md              后续开发计划
└─ Project3--Python项目开发实践-任务书.docx
```

## 四、工具清单（30 个）

| 类别 | 工具 |
| --- | --- |
| 预处理 | T01 缺失值填充、T02 标准化、T03 归一化、T04 类别编码、T05 训练测试划分、T06 主成分降维 |
| 分类 | T07 K 近邻、T08 朴素贝叶斯、T09 决策树、T10 随机森林、T11 支持向量机、T12 逻辑回归 |
| 回归 | T26 线性回归、T27 随机森林回归 |
| 评估 | T13 分类指标、T14 混淆矩阵、T18 轮廓系数、T25 交叉验证、T28 回归指标 |
| 聚类 | T15 K 均值、T16 密度聚类、T17 层次聚类 |
| 可视化 | T19 直方图、T20 箱线图、T21 散点图、T22 相关性热力图、T23 聚类结果图、T24 混淆矩阵图、T29 预测真实对比图 |
| 概览 | T30 数据概览 |

所有工具遵循同一契约：入参按声明校验，返回状态、数据、图表、指标、说明与上下文，异常统一转为中文可读提示。

## 五、数据集说明

- **内置数据集**：iris 鸢尾花、wine 红酒、breast_cancer 乳腺癌、digits 手写数字、diabetes 糖尿病、california_housing 加州房价。CSV 随仓库分发在 `data/builtin/`，首次启动直接读取、断网可用。
- **上传 CSV**：自动探测编码与分隔符、规范化列名、剔除全空列、推断任务类型，并用内容校验值去重。目标列默认取最后一列，可在界面改为其他列或「不设目标列（按聚类处理）」；上传数据与旁文件元信息存放在 `data/uploads/`，注册表重建时自动补登记。
- **演示数据**：`data/samples/` 放脚本用到的 2 份样例（健身会员流失演示、客户流失样例）；`演示数据集/` 放 10 份可手工导入的演示 CSV，字段、目标列与看点见 [演示数据集/说明.md](演示数据集/说明.md)。
- **运行状态**：`data/registry.db` 与 `data/uploads/` 为运行时状态，首次启动自动重建，已加入 `.gitignore`。

## 六、自动化链路与可选大模型

1. **意图解析**：默认由 `core/agent/intent.py` 用任务词典、算法词典、正则与槽位模板解析；词典位于该文件的 `DATASET_TERMS`、`ALGO_TERMS`、`TASK_TERMS`，新增说法只需补词条。
2. **数据集检索**：`selector.py` 在本地注册表上按编号命中、名称命中、任务类型匹配与来源偏好打分排序，也支持句子直接点名上传数据集。
3. **工具选配**：按「任务类型 → 工具类别 → 参数依赖」确定性生成步骤链；先通过 `probe()` 检查数据实况，有缺失补 T01、有文本列补 T04；标准化/归一化排在划分之后，交叉验证时并入每一折内部完成。连续目标被要求分类等不匹配情况会明确说明并给替代建议。
4. **执行与解释**：`pipeline.py` 逐步调用工具并汇总指标、图表与轨迹；`executor.py` 用真实指标与阈值模板生成中文解释；`advisor.py` 给出这份数据能做/不建议做/推荐流程/下一步；手动模式支持保存方案 A/B 并排对比指标差值。
5. **可选大模型**：在项目根目录 `.env`（模板见 `.env.example`）配置 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 后，勾选界面「用大模型解析这句话」可替换解析、规划、解释三个环节；模型不接触原始数据、不生成或执行代码。未配置、超时（默认 45 秒，可用 `LLM_TIMEOUT` 调整）、HTTP 报错或 JSON 不合规时自动回退本地规则，界面标明实际来源；模型解释中的数字须与真实指标对得上，否则整句丢弃。没有 Key 时可运行 `python scripts\verify_llm.py` 用本地 mock 接口离线验证整条链路。

## 七、已知限制

- 覆盖分类、回归、聚类与可视化；回归用 MAE / RMSE / R² 评估，不套用准确率。目标列类型与任务不匹配时直接说明并给替代建议，不静默降级。
- 指标默认来自单次训练测试划分；需要看稳定性时加 T25 交叉验证（均值±标准差）。两者都只用于流程验证：没有超参数调优与独立外部测试集。
- 目标列自动分箱、网格调参、报告导出尚未实现，见 [ROADMAP.md](ROADMAP.md)。
- 大模型解析为可选增强，依赖联网与 Key，同一句话的解析结果不保证逐次一致；答辩或需要复现时请用规则链路。

## 八、验证与工程约定

改完代码按下面顺序离线验证（脚本生成的记录写入 `outputs/`，该目录不入库，可随时重跑）：

```powershell
python -m pytest -q                    # 136 项单元测试与界面冒烟
python scripts\smoke_check.py           # 注册表与数据链路冒烟
python scripts\audit_tools.py           # 30 个工具 52 项契约与数值审计
python scripts\verify_cases.py          # 8 条端到端验证用例
python scripts\nl_test_matrix.py        # 43 条自然语言用例（含语义断言）
python scripts\verify_llm.py            # 大模型链路（本地 mock，不消耗额度）
```

可选：`python scripts\check_new_demo_datasets.py` 只读检查 `演示数据集/` 的全部 CSV。

工程约定：

- **分层**：`app.py` 只负责界面与状态，不写业务逻辑；`core/` 不导入 streamlit；`core/tools/` 一个函数对应一个工具编号；`scripts/` 放可重复执行的生成/检查/验证脚本；`tests/` 离线、不依赖本机数据库状态。
- **注释**：每个函数与类写一句 docstring 说明用途；只在「为什么这样做 / 容易踩坑」处写行内注释，不复述代码。
- **新增工具**：在 `core/tools/` 对应模块写函数并用 `@tool(ToolSpec(...))` 注册，确保模块在 `core/tools/__init__.py` 被导入，再补 `tests/test_tools.py` 用例；编号从 T31 起顺延。
- **新增数据集**：样例 CSV 放 `data/samples/` 或 `演示数据集/`，通过界面上传或 `dataset_manager.save_dataset()` 入库；内容相同会被 checksum 拦下。
- **文档维护**：README 负责总览与上手，ROADMAP 负责后续计划，`演示数据集/说明.md` 负责数据字典；阶段性验收/调试记录属于过程材料，不长期保留在仓库中。

## 九、模块分工对应

任务书要求 4~5 人一组。组员姓名与学号在实验报告中填写；人数更多时可把模块二、三再拆给第四、第五人，代码位置不变。

| 承担模块 | 主要代码 |
| --- | --- |
| 模块二、模块三 | `core/dataset_manager.py`、`core/tool_registry.py`、`core/tools/` |
| 模块一、模块四 | `app.py`、`core/pipeline.py`、`core/compare.py` |
| 模块五 | `core/agent/`、`core/advisor.py`、`scripts/verify_cases.py` |