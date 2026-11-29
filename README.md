# 基于智能体的数据挖掘自动化工具

课程项目（Python 项目开发实践）的实现代码。系统把数据挖掘常用方法封装为可独立调用的工具，并在项目内实现从自然语言到工具编排的自动化链路。自动化逻辑全部内建，不依赖在线大模型：断网可运行，同一输入重复执行结果一致。

## 一、五个模块与实现位置

| 模块 | 实现位置 | 说明 |
| --- | --- | --- |
| 交互界面 | `app.py` | Streamlit 页面：数据集区、工具区、结果区与独立自然语言输入区，手动与自动两种模式；自然语言区带「AI 建议」面板（`core/advisor.py`），按数据集实况提示能做/不能做与推荐流程 |
| 数据管理 | `core/dataset_manager.py` | SQLite 数据集注册表，内置 sklearn 数据集导入、CSV 入库、统一取数接口 |
| 方法工具化 | `core/tool_registry.py`、`core/tools/` | 24 个工具，统一工具描述与返回结构，参数可声明、可单独调用 |
| 完整流程 | `core/pipeline.py` | 步骤栈编排，可替换、回退、保存为 JSON 并复现，运行记录落盘 |
| 智能体自动化 | `core/agent/` | 内置词典解析、数据集打分检索、能力矩阵选配、执行编排与模板化解释 |

## 二、目录结构

```
project3_agent_mining/
├─ app.py                  界面入口
├─ core/
│  ├─ dataset_manager.py   数据集注册表与取数
│  ├─ tool_registry.py     工具契约、参数校验与调用
│  ├─ pipeline.py          步骤栈编排与运行记录
│  ├─ tools/               预处理、分类、聚类、可视化工具
│  └─ agent/               意图解析、数据集检索、工具选配、执行解释
│     ├─ intent.py         规则意图解析（默认）
│     ├─ llm.py            可选的大模型意图解析（OpenAI 兼容）
│     ├─ selector.py       数据集检索与步骤选配
│     └─ executor.py       串联执行与结果解释
├─ data/                   registry.db、内置与上传数据、样例 CSV
├─ outputs/                图表、运行记录、验证用例记录
├─ tests/                  单元测试与界面冒烟测试
├─ examples/run_tool.py    单工具调用示例
├─ scripts/
│  ├─ smoke_check.py       冒烟检查
│  ├─ verify_cases.py      八条验证用例与记录生成
│  ├─ verify_llm.py        大模型解析链路离线验证
│  └─ mock_llm_server.py   本地 mock 的 OpenAI 兼容接口
├─ .env.example            大模型接口配置模板
├─ pyproject.toml          pytest 与 ruff 配置
├─ requirements.txt
└─ README.md
```

## 三、环境与安装

- Python 3.10 及以上（本项目在 3.13 上验证）
- 依赖：`python -m pip install -r requirements.txt`

## 四、运行方式

```powershell
# 启动界面
python -m streamlit run app.py

# 单元测试
python -m pytest tests -q

# 八条验证用例，结果写入 outputs/验证用例记录.md
python scripts/verify_cases.py

# 单工具调用示例
python examples/run_tool.py
```

## 五、数据集说明

内置六个数据集：iris 鸢尾花、wine 红酒、breast_cancer 乳腺癌、digits 手写数字、diabetes 糖尿病、california_housing 加州房价。前五个由 sklearn 随包提供；加州房价需首次联网下载，若下载失败会写入 `data/builtin_skip.json` 并在后续启动时跳过，不影响其余功能。

上传 CSV 时系统自动探测编码与分隔符、剔除全空列、推断任务类型，并以内容校验值做重复检查。目标列默认取最后一列，可在界面上修改。

## 六、工具清单

| 类别 | 工具 |
| --- | --- |
| 预处理 | T01 缺失值填充、T02 标准化、T03 归一化、T04 类别编码、T05 训练测试划分、T06 主成分降维 |
| 分类 | T07 K 近邻、T08 朴素贝叶斯、T09 决策树、T10 随机森林、T11 支持向量机、T12 逻辑回归 |
| 评估 | T13 分类指标、T14 混淆矩阵、T18 轮廓系数 |
| 聚类 | T15 K 均值、T16 密度聚类、T17 层次聚类 |
| 可视化 | T19 直方图、T20 箱线图、T21 散点图、T22 相关性热力图、T23 聚类结果图、T24 混淆矩阵图 |

所有工具遵循同一契约：入参按声明校验，返回状态、数据、图表、指标、说明与上下文，异常统一转为可读提示。

## 七、自动化的实现方式

1. 意图解析：默认由 `core/agent/intent.py` 用任务词典、算法词典、正则与槽位模板，把语句转换为任务类型、数据集线索、算法线索、簇数与维数；也可切换到 `core/agent/llm.py` 的大模型解析（见下）。
2. 数据集检索：`core/agent/selector.py` 在本地注册表上按名称命中、任务类型匹配与来源偏好打分排序，并在界面展示候选与得分。
3. 工具选配：预置“任务类型—工具类别—参数依赖”能力矩阵，确定性生成步骤链，不使用随机选择。选配前会用 `probe()` 读取数据实况——存在缺失值就补 T01，存在文本特征列就补 T04，避免在含文本列的数据上把分类器直接打挂。
4. 结果解释：`core/agent/executor.py` 用指标模板与阈值规则生成说明，结论由真实指标填充。

词典位于 `core/agent/intent.py` 的 `DATASET_TERMS`、`ALGO_TERMS` 与 `TASK_TERMS`，新增说法只需补词条，无需改解析流程。

### 数据集建议：告诉新手这份数据能做什么

自然语言区上方有一块「💡 AI 建议」面板，实现在 `core/advisor.py`，纯本地规则、不联网、不消耗模型额度。它读取当前数据集的真实实况（行数、列数、目标列类别分布、缺失值、文本列、各列数值范围），给出四类信息：

1. 结论：这是什么类型的数据、目标列有几个类别或数值范围是多少。
2. 可以做 / 不建议做：分类、聚类、画图、预处理分别在不在工具集覆盖范围内；连续目标会明确说明不能做分类与回归。
3. 推荐流程：按「填充 → 编码 → 标准化 → 划分 → 模型 → 指标 → 画图」的工具顺序列出步骤名。
4. 注意事项与四句可直接使用的话：类别不平衡、样本过少、多分类混淆矩阵、量纲差异等按数据实况触发；每句右侧有「用这句」按钮，点一下填入下方输入框。

判定标准都能在界面上追到数据来源：例如「各列数值范围相差约 2645 倍」是真实算出最大值与最小值之比 ≥ 50 才提示标准化，「3 个类别（setosa 50 条…）」是直接统计目标列。

### 可选：接入大模型做意图解析

- 范围：只替换“语言理解”这一层。数据集检索、工具选配、管线执行与结果解释仍走本地确定性逻辑，模型不接触数据、不生成代码、不执行工具。
- 启用：配置环境变量 `LLM_API_KEY`（OpenAI 兼容接口，用 `LLM_BASE_URL`、`LLM_MODEL` 指向各自服务商），界面勾选「用大模型解析这句话」。也可写进项目根目录 `.env`，模板见 `.env.example`。本项目实测可用的是智谱 `glm-4-flash`：`LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4`。
- 回退：没有 Key、请求超时（10 秒）、HTTP 报错或返回 JSON 不合规时，静默回退本地规则解析；界面用「解析来源」标明本次实际用的是大模型还是规则。
- 离线验证：`python scripts\verify_llm.py` 会在本地起一个 mock 接口（`scripts\mock_llm_server.py`），真实走一遍 HTTP 解析与执行链路，不需要真实 Key；脚本会自动登记所需的演示数据集（`data/samples/fitness_churn_demo.csv`），干净环境可直接运行。
- 取舍：规则链路不联网、结果可复现，适合答辩现场；大模型解析更懂口语，但结果不保证逐字复现，需要联网。

## 八、已知限制

- 工具集覆盖分类、聚类与可视化，回归建模未纳入；遇到回归任务会明确提示而不静默降级。
- 指标基于单次训练测试划分，未做交叉验证与调参，用于流程验证而非最终模型评估。
- 图表保存于 `outputs/figs/`，运行记录保存于 `outputs/runs/`，可通过运行标识回溯。
- 大模型解析是可选增强：依赖联网与 Key，输出经 JSON 校验后才使用，同一句话的解析结果不保证逐次一致；需要可复现演示时用规则链路。
- 部分内置数据集（如 california_housing）依赖在线下载，受限网络下会被跳过，见 `data/builtin_skip.json`。

## 九、三人分工对应

| 成员 | 承担模块 | 主要代码 |
| --- | --- | --- |
| 成员A | 模块二、模块三 | `core/dataset_manager.py`、`core/tool_registry.py`、`core/tools/` |
| 成员B | 模块一、模块四 | `app.py`、`core/pipeline.py` |
| 成员C | 模块五 | `core/agent/`、`scripts/verify_cases.py` |

## 十、界面自测记录

2026-11-28 在浏览器里真实点击验证过两条入口：手动九步链条在「健身会员流失演示」上跑出 accuracy 0.9222、precision 0.9101、recall 0.9167、F1 0.9132，与命令行脚本逐项一致；自然语言入口自动选配出「缺失值填充 → 类别编码 → 训练测试划分 → 决策树 → 分类指标 → 混淆矩阵」并跑通。过程、截图与一致性核对见 `outputs/界面验证记录.md` 与 `outputs/gui_verify/`。

## 十一、代码规范与维护约定

**分层职责**：`app.py` 只负责界面与状态，不写业务逻辑；`core/` 不导入 streamlit；`core/tools/` 每个函数对应一个工具编号；`scripts/` 放可重复执行的验证脚本；`tests/` 不联网、不依赖本地数据库状态。

**风格约定**：行宽 120（`pyproject.toml` 的 `[tool.ruff]`）；公共函数一律写一句 docstring，说明输入输出与副作用；工具函数的参数说明写在 `ToolSpec` 的 `Param` 里，不重复到 docstring；测试函数名用 `test_` + 行为描述，不写无信息量的 docstring。

**新增一个工具**：先在 `core/tools/` 对应模块写好函数并用 `@tool(ToolSpec(...))` 注册（给出编号、类别、参数、输出键、适用任务类型、优先级）；再在 `core/tools/__init__.py` 确保模块被导入；最后补一条 `tests/test_tools.py` 用例。编号沿用 T 序列，不与已有冲突。

**新增一个数据集**：把 CSV 放进 `data/samples/`，用界面「上传 CSV 数据集 → 入库」或 `dataset_manager.save_dataset()` 登记；重复上传同一文件会被 checksum 拦下。

**验证顺序**（改完代码按这个顺序跑，全部离线）：

```powershell
python -m pytest -q                  # 单元测试与界面冒烟
python scripts\smoke_check.py        # 注册表与数据链路冒烟
python scripts\verify_cases.py       # 八条用例，输出 outputs/验证用例记录.md
python scripts\verify_llm.py         # 大模型链路（用本地 mock，不消耗额度）
```

**关于联网**：`run_task` 默认 `use_llm=False`，程序化调用与测试一律走本地规则；只有界面勾选或显式传 `True` 才调用外部模型，避免误消耗额度、也保证结果可复现。

