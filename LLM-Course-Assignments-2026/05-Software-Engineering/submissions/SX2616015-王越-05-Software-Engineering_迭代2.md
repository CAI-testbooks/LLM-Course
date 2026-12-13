# RepoDev-Agent 智能软件开发助手

| 项目 | 信息 |
| --- | --- |
| 作业方向 | 05 · 智能软件工程综合作业 |
| 学号 | SX2616015 |
| 姓名 | 王越 |
| 报告日期 | 2026-12-13 |
| 代码仓库 | [RepoDev-Agent](https://github.com/CCCyueyueyueyue/RepoDev-Agent-) |
| 实验代码版本 | `c03200c` |

## 摘要

RepoDev-Agent 面向 Python 软件开发。系统由 `sweagent` 驱动代码模型与文件工具，通过 `repodev` 把自然语言需求、失败测试、工作副本和独立验收串成同一个任务。本报告验证函数补全、仓库补丁生成和回归测试编写。Qwen3-Coder Flash 在 HumanEval 固定五题上各生成一个候选，经审查后通过 **5/5** 题，样本 `pass@1 = 1.00`。在 Click 案例中，模型编写的两项测试均在原版失败、在应用参考源码补丁后通过，独立验收为 **4/4**。Packaging 和 Click 的真实模型源码候选均已生成，独立验收发现了具体实现错误。

## 一、系统设计

`sweagent` 负责把任务和已有观察交给模型、执行工具请求、反馈结果并记录退出。`repodev` 负责需求与仓库上下文、失败基线、工作副本、任务状态和独立验收。函数补全与仓库修改共用引擎循环，调用方可以为各自的任务指定可读写文件和验证方式。

```mermaid
flowchart LR
    I["需求与仓库上下文"] --> P["repodev 规划与基线"]
    P --> A["sweagent · DefaultAgent"]
    A -->|任务和观察| M["代码模型"]
    M -->|工具调用| A
    A -->|动作| E["受控文件后端"]
    E -->|输出与返回码| A
    A -->|提交与轨迹| V["候选补丁或函数补全"]
    V --> R["审查与独立测试"]
```

### 1. `sweagent` 执行引擎

| 源码位置 | 职责 |
| --- | --- |
| `src/sweagent/__init__.py` | 定义 `Agent`、`Model` 和 `Environment` 的接口。模型、执行环境和流程可按任务组合。 |
| `src/sweagent/agents/default.py` | `DefaultAgent` 管理对话历史、工具执行次序、运行计数、退出条件和轨迹。 |
| `src/sweagent/models/litellm_model.py` | `LitellmModel` 通过 LiteLLM 接入 Qwen3-Coder Flash，并提供工具定义和动作解析器的注入接口。 |
| `src/sweagent/models/utils/actions_toolcall.py` | 将环境返回的文本、返回码和异常信息整理成带调用标识的工具观察。 |
| `src/sweagent/environments/`、`config/` 和 `run/` | 提供可配置的运行后端和引擎命令行。本文实验通过 `Environment` 接口注入各自的文件工作区。 |

#### 模型和工具循环

1. **构造任务。** `DefaultAgent.run()` 使用 Jinja2 渲染系统消息和任务消息。仓库任务提供需求、验收条件和仓库资料。Bug 修复提示额外列出失败用例总数及至多 12 个用例标识，便于模型通过搜索和按行读取定位相关代码。
2. **查询模型。** `query()` 将当前消息历史交给 `LitellmModel`。模型服务收到注册工具的 JSON Schema，返回的 `tool_calls` 由动作解析器转换成内部文件操作。`tool_call_id` 随动作保留，用于匹配执行后的观察。
3. **执行并反馈。** `execute_actions()` 将动作交给 `Environment.execute()`。例如 `read_lines` 返回指定区间的文本，`replace_text` 报告替换结果或匹配错误。模型客户端把结果转换为 `tool` 消息，作为下一轮模型请求的输入。
4. **结束或继续。** 文件后端确认候选变更满足提交条件时，`submit_patch` 发出 `Submitted`。引擎记录 `exit_status` 和 `submission`。普通操作结果留在消息历史中，循环继续请求模型，直到提交、预算限制或异常退出。

#### 文件范围与任务约束

`repodev/execution/file_tools.py` 为列文件、文件读取、内容搜索、按行读取、整文件写入、精确替换和提交定义统一的参数。`DevelopmentEnvironment` 根据任务的许可范围复核实际路径和操作，单次最多读取 100 行，替换时要求原片段唯一匹配。每次仓库任务在独立的 `project/` 副本中修改文件。Bug 修复任务对已有生产文件使用局部替换，并要求提交结果同时包含生产代码改动和指定路径的新 pytest 文件。HumanEval 则将可编辑范围设为单题工作目录中的 `completion.py`，一题的实际轨迹由写入和提交两次工具操作组成。

#### 退出与证据

`DefaultAgent` 在模型查询前检查调用次数、累计估算费用和运行时间。仓库案例的配置为最多 35 次查询、0.25 美元估算费用和 240 秒运行时间阈值。连续的格式错误或超出预算会生成相应的退出信息。适配入口用 `save(None)` 取得消息、动作及观察，附上任务 ID、模型来源、后端类型和用量，遮盖凭据后保存 `trajectory.json`。模型已提交、生成有效 Git 差异和测试通过是不同的事件，分别可从轨迹、补丁和验收记录核对。

### 2. `repodev` 的需求开发与 Bug 修复

| 环节 | 实现与产物 |
| --- | --- |
| 需求整理 | `repodev.workflow.develop` 提取明确写出的预期行为，形成验收条件、测试任务和仓库上下文，记录在 `requirements.json`、`context.json` 和 `task.json`。 |
| 失败基线 | `repodev.workflow.fix` 支持已存在的复现测试或由案例提供的验收程序。测试先在固定副本执行，确认出现预期失败才开始模型调用，基线保存在 `baseline.json`。 |
| 生成候选 | 同一个引擎接收任务描述、失败用例标识和工具范围，返回源码改动与新回归测试。工作流把实际改变写入 `changes.patch`，并在 `evidence.json` 标记候选。 |
| 独立验收 | 仓库案例的 `verify` 入口核对审查确认的补丁 SHA-256，在完整基线副本应用补丁，运行独立用例。Click 的新测试还在未打补丁和已打补丁的源码副本分别执行。结果写入 `reviewed-verification.json`。 |

### 3. 统一测试执行器

`repodev.execution.test_runner` 通过子进程运行预先选定的测试命令。pytest 写出 JUnit XML，仓库独立验收程序写出 JSON，两种报告转换为相同的用例标识、状态与诊断字段。运行记录包含退出码、耗时、测试输出和逐项统计。断言失败、导入或报告错误、未运行用例和超时分别记录。稳定的用例标识用于确认失败基线和修复后复测针对的是同一项行为。Click 的复测要求新测试在原版确实触发断言失败，并确认这些用例在修复后通过，同时另行检查原有兼容性行为。

## 二、实验与案例

### 案例一 · HumanEval 函数补全

实验固定 OpenAI HumanEval 数据版本 `6d43fb980f9fee3c892a914eda09951f772ad10d`，校验归档 SHA-256，选择 `HumanEval/0` 至 `HumanEval/4`。生成端只接收函数签名和题面，每题保留一次生成的候选补全。参考答案和测试数据在评分环节使用，参考答案先经同一执行器检查，五题均通过。 [HumanEval 数据和测试](https://github.com/openai/human-eval/tree/6d43fb980f9fee3c892a914eda09951f772ad10d)

Qwen3-Coder Flash 为五题都提交了补全。模型请求与工具调用各 10 次，服务报告总用量为 14,411 Token。审查时移除了 `HumanEval/2` 中逐字重复的题面前缀，保留其函数续写，其余四份补全原样进入评分。评分端按题将补全与题面拼接，调用上游的测试函数并保留逐题结果。

| 题目 | 要求 | 独立评分 |
| --- | --- | --- |
| `HumanEval/0` | 判断是否存在差值小于阈值的一对数 | 通过 |
| `HumanEval/1` | 将字符串拆成互相独立的括号组 | 通过 |
| `HumanEval/2` | 计算正浮点数的小数部分 | 通过 |
| `HumanEval/3` | 判断账户余额是否曾为负 | 通过 |
| `HumanEval/4` | 计算平均绝对偏差 | 通过 |

每题只有一个评分候选，因此该子集的 `pass@1` 为 `5/5 = 1.00`。原始补全、审查版和逐题评分分别保存在 `samples.jsonl`、`samples-reviewed.jsonl` 和 `score.json`。

![HumanEval 五题真实模型补全、代码摘录和独立评分](RepoDev-Agent-assets/humaneval-pilot.png)

*图 1　HumanEval 真实模型生成与评分。图中内容取自已保存的生成和评分记录。*

### 案例二 · Click #2939 回归测试生成与修复验证

Click 8.2.1 中，`CliRunner` 测试接受 `click.File("r")` 的命令时，多行或空标准输入均可能在正常结束时错误退出。固定基线 `fd183b2` 上，独立验收的多行和空输入两项失败，普通文件读取和交互提示两项通过。 [Click #2939](https://github.com/pallets/click/issues/2939)

Qwen3-Coder Flash 编写了 `tests/test_repodev_stdin_regression.py`，分别检查多行和空输入是否以退出码 0 结束。验证用补丁由**参考源码修复**和**模型生成的回归测试**组成。在未修复源码上，两个测试都因实际退出码为 1 而失败。应用参考修复后，两项测试均通过。独立测试另行验证多行输入、空输入、普通文件读取和交互提示，结果为 **4/4**。证据的来源标记为 `reference-source-and-live-regression`。

![Click 的模型回归测试、修复前后结果与独立验收](RepoDev-Agent-assets/click-2939-regression.png)

*图 2　Click 回归测试生成与复测。图中内容取自生成测试补丁和审查验收记录。*

### 仓库任务的真实模型验收

两个任务都获得了模型提交的源码候选。下表给出最近一次候选的独立验收，基线与参考补丁结果用于确认测试能够识别预期改动。

| 仓库任务 | 固定基线 | 参考补丁验收 | 最新真实模型源码候选 |
| --- | --- | --- | --- |
| Packaging #885 · PEP 751 集合标记 | 2 通过、3 预期失败 | 5/5 通过 | 26 次工具调用后提交。2 项通过，3 项因集合进入字符串拼接路径触发 `TypeError`。 |
| Click #2939 · 模拟标准输入 | 2 通过、2 预期失败 | 4/4 通过 | 27 次工具调用后提交。导入时出现 `NameError: name 'LazyFile' is not defined`，独立用例未能开始。 |

Packaging 的验收覆盖锁文件标记的集合成员判断、名称规范化和空集合默认值。以两个选定的仓库任务为分母，真实模型生成的源码通过独立验收的任务数为 **0/2**。 [Packaging #885](https://github.com/pypa/packaging/issues/885)

项目源码在 Windows、Python 3.11.9 下的独立回归测试为 **62 项通过**，覆盖需求规划、受控文件工具、失败基线、候选提交、报告解析及 HumanEval 评分。

## 三、运行与复现

在 Windows 上准备 Git 和 Python 3.11，按代码仓库 README 安装项目及锁定依赖。以下命令从项目根目录执行。`generate` 和仓库案例的 `run` 使用 README 中配置的模型服务。

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m sweagent --help
& $python -m repodev.workflow.fix --help
& $python -m pytest -q
```

### HumanEval

先下载固定题库并验证参考答案。`generate` 要求新的输出目录。检查生成文件，确认待评分的补全文件及其摘要后，用同一组任务评分。

```powershell
$evalData = '.repodev\humaneval\HumanEval.jsonl.gz'
$evalRun = Join-Path '.repodev\humaneval' ('run-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Force '.repodev\humaneval' | Out-Null
Invoke-WebRequest 'https://raw.githubusercontent.com/openai/human-eval/6d43fb980f9fee3c892a914eda09951f772ad10d/data/HumanEval.jsonl.gz' -OutFile $evalData
& $python .\benchmarks\run_humaneval.py reference --data $evalData --output '.repodev\humaneval\reference.json'
& $python .\benchmarks\run_humaneval.py generate --data $evalData --output-dir $evalRun
```

```powershell
$samples = Join-Path $evalRun 'samples.jsonl'
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $samples).Hash
& $python .\benchmarks\run_humaneval.py score --data $evalData --samples $samples --reviewed-sha256 $digest --output (Join-Path $evalRun 'score.json')
```

### 仓库级候选生成与复测

以下以 Click 为例。`run` 校验基线归档、复现预期失败后请求模型，提交时输出包含补丁和轨迹的运行目录。将复测命令的目录和摘要替换为实际审查确认的值。`verify` 在干净副本运行独立验收，并检查生成的回归测试。

```powershell
$clickArchive = '.repodev\click-2939\baseline.zip'
New-Item -ItemType Directory -Force '.repodev\click-2939' | Out-Null
Invoke-WebRequest 'https://codeload.github.com/pallets/click/zip/fd183b2' -OutFile $clickArchive
& $python .\benchmarks\run_case.py run click-2939 --archive $clickArchive
& $python .\benchmarks\run_case.py verify click-2939 --archive $clickArchive --run-dir '<候选运行目录>' --reviewed-sha256 '<已核对的 SHA-256>'
```

## 四、结论与局限

本项目实现了共用执行引擎的需求开发、函数补全和 Bug 修复候选生成。统一的测试记录可以定位失败用例，修复前后的测试结果可用于验证生成的回归测试是否确实重现故障。HumanEval 的分数限于五题子集。仓库级实验完成了参考源码修复与模型生成测试的组合验收，真实模型独立修复的效果仍受源码候选错误限制。基于独立验收结果再次自动修改的反思流程尚未接入，MBPP 与 SWE-bench 官方评测尚未开展。
