# 基于智能体的数据挖掘自动化工具

课程项目（Python 项目开发实践）的实现代码。系统把数据挖掘常用方法封装为可独立调用的工具，并在项目内实现从自然语言到工具编排的自动化链路。自动化逻辑全部内建，不依赖在线大模型：断网可运行，同一输入重复执行结果一致。

## 一、五个模块与实现位置

| 模块 | 实现位置 | 说明 |
| --- | --- | --- |
| 交互界面 | `app.py` | Streamlit 页面：数据集区、工具区、结果区与独立自然语言输入区，手动与自动两种模式 |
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
├─ data/                   registry.db、内置与上传数据、样例 CSV
├─ outputs/                图表、运行记录、验证用例记录
├─ tests/                  单元测试与界面冒烟测试
├─ examples/run_tool.py    单工具调用示例
├─ scripts/
│  ├─ smoke_check.py       冒烟检查
│  └─ verify_cases.py      八条验证用例与记录生成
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

1. 意图解析：`core/agent/intent.py` 使用任务词典、算法词典、正则与槽位模板，把语句转换为任务类型、数据集线索、算法线索、簇数与维数。
2. 数据集检索：`core/agent/selector.py` 在本地注册表上按名称命中、任务类型匹配与来源偏好打分排序，并在界面展示候选与得分。
3. 工具选配：预置“任务类型—工具类别—参数依赖”能力矩阵，确定性生成步骤链，不使用随机选择。选配前会用 `probe()` 读取数据实况——存在缺失值就补 T01，存在文本特征列就补 T04，避免在含文本列的数据上把分类器直接打挂。
4. 结果解释：`core/agent/executor.py` 用指标模板与阈值规则生成说明，结论由真实指标填充。

词典位于 `core/agent/intent.py` 的 `DATASET_TERMS`、`ALGO_TERMS` 与 `TASK_TERMS`，新增说法只需补词条，无需改解析流程。

## 八、已知限制

- 工具集覆盖分类、聚类与可视化，回归建模未纳入；遇到回归任务会明确提示而不静默降级。
- 指标基于单次训练测试划分，未做交叉验证与调参，用于流程验证而非最终模型评估。
- 图表保存于 `outputs/figs/`，运行记录保存于 `outputs/runs/`，可通过运行标识回溯。

## 九、三人分工对应

| 成员 | 承担模块 | 主要代码 |
| --- | --- | --- |
| 成员A | 模块二、模块三 | `core/dataset_manager.py`、`core/tool_registry.py`、`core/tools/` |
| 成员B | 模块一、模块四 | `app.py`、`core/pipeline.py` |
| 成员C | 模块五 | `core/agent/`、`scripts/verify_cases.py` |

## 十、界面自测记录

2026-11-28 在浏览器里真实点击验证过两条入口：手动九步链条在「健身会员流失演示」上跑出 accuracy 0.9222、precision 0.9101、recall 0.9167、F1 0.9132，与命令行脚本逐项一致；自然语言入口自动选配出「缺失值填充 → 类别编码 → 训练测试划分 → 决策树 → 分类指标 → 混淆矩阵」并跑通。过程、截图与一致性核对见 `outputs/界面验证记录.md` 与 `outputs/gui_verify/`。
