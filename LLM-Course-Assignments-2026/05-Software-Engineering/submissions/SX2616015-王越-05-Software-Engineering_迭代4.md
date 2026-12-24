# RepoDev-Agent 智能软件开发助手

| 项目 | 信息 |
| --- | --- |
| 作业方向 | 05 · 智能软件工程综合作业 |
| 学号 | SX2616015 |
| 姓名 | 王越 |
| 实验日期 | 2026-12-24 |
| 安装包 | `repodev-agent 0.1.0` |
| 代码仓库 | [RepoDev-Agent](https://github.com/CCCyueyueyueyue/RepoDev-Agent-) |

## 摘要

RepoDev-Agent 面向 Python 软件开发。`sweagent` 驱动代码模型与文件工具，`repodev` 负责需求整理、工作副本、测试和反思修复。用户可以通过统一命令行启动任务，按任务 ID 查询各轮修改及验收结果，并导出 Markdown 或 JSON 报告。Windows 环境下，源码和安装版各通过 **97 项项目测试**。Qwen3-Coder Flash 在 HumanEval 固定五题上取得 `pass@1 = 1.00`。在两个真实仓库任务中，Packaging 经两轮反思通过全部 5 项独立验收，Click 的新任务达到调用上限时只生成了回归测试。真实模型完成并通过验收的仓库任务为 **1/2**。

## 一、系统设计

`sweagent` 负责把任务和已有观察交给模型、执行工具请求、反馈结果并记录退出。`repodev` 负责需求与仓库上下文、失败基线、工作副本、任务状态和独立验收。函数补全与仓库修改共用引擎循环，调用方可以为各自的任务指定可读写文件和验证方式。

```mermaid
flowchart LR
    C["repodev 命令行"] --> I["需求与仓库上下文"]
    I --> P["repodev 规划与基线"]
    P --> A["sweagent · DefaultAgent"]
    A -->|任务和观察| M["代码模型"]
    M -->|工具调用| A
    A -->|动作| E["受控文件后端"]
    E -->|输出与返回码| A
    A -->|提交与轨迹| V["候选补丁或函数补全"]
    V --> R["审查与独立测试"]
    R -->|已审查的失败| F["Reflection 反馈与预算"]
    F -->|下一轮及上一轮修改| A
    A -->|轨迹与退出状态| H["任务记录"]
    R -->|逐轮验收| H
    H --> Q["查询与报告导出"]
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

### 4. Reflection 反思与有限重试

`repodev.workflow.reflection` 读取独立验收报告，抽取失败用例标识、异常类型和批准源码位置。`reflection_session` 核对任务 ID、固定基线和审查补丁摘要，在新工作副本中恢复前一轮修改，再启动一个新的 Agent。各轮保存完整 `changes.patch`、增量 `round.patch` 和执行轨迹。首次运行目录中的 `reflection.json` 记录轮次、累计用量和停止原因。每次 `reflect` 最多新增一轮，产生新补丁后暂停，等待人工审查和独立复测。

默认最多追加三轮，以初始候选加反思轮累计 100 次模型调用、100 次工具执行、900 秒活动耗时和 0.25 美元估算费用作为限制。费用按模型响应后可取得的记录估算。达到预算、验收通过、重复补丁或出现验证设施故障时停止。

### 5. 统一 CLI 与任务报告

`pyproject.toml` 将 `repodev` 注册为命令行入口。Windows 下的 `repodev.exe` 和 `python -m repodev` 都调用 `repodev.cli.main()`。命令行负责解析参数并调用对应工作流，模型与工具的交互仍由 `sweagent` 执行。

| 命令 | 输入与结果 |
| --- | --- |
| `develop`、`fix` | 接收需求或缺陷描述以及文件范围。修复任务先用已有测试复现问题，再要求模型提交源码修改和回归测试。 |
| `run`、`verify`、`reflect` | 用于 Packaging 和 Click 固定案例。依次生成候选、核对审查后的补丁摘要并复测，必要时根据失败反馈继续修复。 |
| `task list`、`task show ID` | 按最近活动时间列出任务，或按完整 ID 查看原始需求、执行步骤和各轮状态。两种查询都支持 `--json`。 |
| `report ID` | 默认输出 Markdown，使用 `--format json` 可导出结构化结果。指定 `--output` 时创建新文件，遇到同名文件则报错。 |
| `demo`、`--help` | 运行内置计算器示例，或查看命令及参数说明。 |

`tracking/records.py` 从本地运行目录读取任务。多轮修复沿用首次任务 ID，查询时按 `reflection.json` 还原轮次，校验基线、前序补丁和当前补丁的 SHA-256。`report.py` 将同一份记录转换为两种格式，保留每轮的模型用量、测试统计、补丁摘要和证据路径。导出时过滤原始测试输出并遮盖常见凭据。

初始工作流的验收步骤可能因等待审查而标记为 `skipped`。审查完成后，任务查询读取各轮的 `reviewed-verification.json`，显示对应的独立验收结论。这样可以从同一个任务 ID 追溯候选生成、审查和最终结果。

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

### 案例三 · Packaging #885 与 Click #2939 的真实模型反思

两个任务均从此前已审查的 Qwen3-Coder Flash 候选继续反思。Packaging 在两轮追加修复后通过完整验收，Click 重复提交首次候选。固定基线与参考补丁结果用于确认测试能够识别预期改动。

| 仓库任务 | 固定基线 | 首次真实候选 | 反思后的独立验收 |
| --- | --- | --- | --- |
| [Packaging #885](https://github.com/pypa/packaging/issues/885) · PEP 751 集合标记 | 2 通过、3 预期失败 | 2/5，另 3 项因集合进入字符串拼接路径触发 `TypeError` | 反思 1 为 4/5，反思 2 为 **5/5**。 |
| Click #2939 · 模拟标准输入 | 2 通过、2 预期失败 | 导入 `NameError: name 'LazyFile' is not defined`，独立用例未开始 | 反思 1 重复原补丁，停止原因 `repeated_patch`。 |

Packaging 的第一轮反思使集合成员及空集合检查通过，剩余名称规范化和否定检查失败。第二轮源码增量增加了名称规范化，并通过全部五项独立用例。三轮分别使用 26、30、16 次模型调用，累计 72 次模型调用和工具执行、230.68 秒活动耗时，估算费用 0.13299 美元。最终全量补丁 SHA-256 为 `47ee5b898731514ac329d1bbcfaa8c352c191a60585bff77317071ef0f22701d`。

Click 首次使用 27 次调用，反思追加 20 次调用。第二份完整补丁与首轮摘要一致，`round.patch` 为 0 字节。会话累计 47 次模型调用和 47 次工具执行，活动耗时 110.36 秒，估算费用 0.06514 美元。系统在复测前检测到重复补丁并停止。Click 实测结束后，反馈格式增加了上一轮补丁的区间摘要，后续 Packaging 实测包含该信息。

![Packaging 和 Click 的真实模型反思结果、调用量和修复增量](RepoDev-Agent-assets/reflection-results.png)

*图 3　从实际反思清单、各轮验收报告和最后一轮增量整理的实测证据。*

以两项选定仓库任务为分母，真实模型验收成功数从首次候选的 **0/2** 提升至反思后的 **1/2**。

### 案例四 · 安装版 CLI 的任务查询与报告导出

在 Windows Python 3.11.1 的新虚拟环境中，按锁文件校验并安装 87 项依赖，再安装项目 wheel。`pip check` 通过。源码和安装版各运行一遍完整测试，均为 **97 项通过**。新增的 3 项 CLI 测试覆盖任务查询、失败记录保留、多轮归并与报告导出，也检查了补丁摘要不符、敏感信息过滤和同名文件保护。

在源码目录外运行安装后的 `repodev.exe`。内置的 CSV 开发示例和计算器示例使用确定性模型，独立验收分别为 **4/4** 和 **2/2**。随后按任务 ID 查询两个真实仓库任务，并分别导出 Markdown 和 JSON，核对报告中的状态、用量和证据。

**Packaging #885。** 任务 `9149ebaf2ff9498381e1f29d854f391c` 在任务列表中只有一条记录。展开后可见首次生成和两轮反思。三个轮次的补丁摘要均与实际文件一致，轨迹文件均可定位。重新导出的 Markdown 与首次导出逐字节一致。使用 `verify` 在干净副本复测最终模型补丁，5 项独立验收全部通过。

**Click #2939。** 新任务 `c06ac9a2eb5346d1a5fa26aca9f93d18` 在第 35 次模型调用后达到单轮上限。`sweagent` 以 `LimitsExceeded` 退出，工作副本中只有 `tests/test_repodev_stdin_regression.py` 的改动。由于缺少生产代码修改，实施步骤标记为 `failed`，独立验收为 `not_run`。会话停止原因是 `incomplete_submission`。此次运行共执行 35 次工具操作，活动耗时 55.29 秒，估算费用 0.04542 美元。

![安装版 CLI 导出的 Packaging 逐轮验收记录和 Click 未完成提交记录](RepoDev-Agent-assets/cli-task-report.png)

*图 4　根据两项任务的 Markdown 和 JSON 导出记录整理的截图。Packaging 展示完整的反思过程，Click 展示调用上限触发后的任务状态。*

## 三、运行与复现

在 Windows 上准备 Git 和 Python 3.11，按代码仓库 README 安装项目及锁定依赖。以下命令从项目根目录执行。HumanEval 的 `generate` 和仓库案例的 `run`、`reflect` 需要配置模型服务。

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$repodev = (Resolve-Path '.\.venv\Scripts\repodev.exe').Path
& $repodev --help
& $python -m repodev --help
& $repodev fix --help
& $python -m pytest -q
```

### 命令行演示、查询与导出

在一个新的运行目录中执行 CSV 示例。`task list --json` 返回该目录中的任务，取出任务 ID 后查看步骤和验收结果，再将同一任务导出为两种格式。最后运行计算器示例。查询默认读取当前目录的 `.repodev/`，本例用 `--root` 限定查询范围。

```powershell
$sampleRoot = Join-Path '.repodev' ('sample-' + [guid]::NewGuid().ToString('N'))
& $repodev develop --output-dir $sampleRoot
$tasks = & $repodev task list --root $sampleRoot --json | ConvertFrom-Json
$taskId = $tasks.task_id
& $repodev task show $taskId --root $sampleRoot
& $repodev report $taskId --root $sampleRoot --output "reports\$taskId.md"
& $repodev report $taskId --root $sampleRoot --format json --output "reports\$taskId.json"
& $repodev demo --output-dir $sampleRoot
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

以下命令默认运行 Packaging。复现 Click 时将 `$caseId` 改为 `click-2939`。`run` 校验固定基线归档，在复现指定用例的失败后请求模型，输出任务 ID 和证据目录。

```powershell
$sources = @{
    'packaging-885' = 'https://codeload.github.com/pypa/packaging/zip/d8e3b31b734926ebbcaff654279f6855a73e052f'
    'click-2939' = 'https://codeload.github.com/pallets/click/zip/fd183b2'
}
$caseId = 'packaging-885'
$caseDir = Join-Path '.repodev' $caseId
New-Item -ItemType Directory -Force -Path $caseDir | Out-Null
$archive = Join-Path $caseDir 'baseline.zip'
Invoke-WebRequest $sources[$caseId] -OutFile $archive
& $repodev run $caseId --archive $archive
```

当 `run` 返回 `candidate` 时，将 `$originalRun` 设为首次 `evidence.json` 所在的目录。审查该目录下的 `changes.patch` 并确认摘要，再运行 `verify`。复测在干净副本执行，Click 还会对比回归测试在原版与修复版上的表现。

```powershell
$originalRun = '<首次运行目录>'
$reviewedRun = $originalRun
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $reviewedRun 'changes.patch')).Hash
& $repodev verify $caseId --archive $archive --run-dir $reviewedRun --reviewed-sha256 $digest
```

若独立验收失败，可用首次运行目录启动反思。生成新候选后，将 `$reviewedRun` 改为命令输出的新一轮目录，重新审查完整补丁并执行摘要计算和 `verify`。再次对首次运行目录执行 `reflect`，系统据最新验收结果决定继续或结束。

```powershell
& $repodev reflect $caseId --archive $archive --run-dir $originalRun
```

## 四、结论与局限

统一 CLI 将 `sweagent` 的执行轨迹与 `repodev` 的任务记录、补丁和独立验收关联起来。Packaging 的多轮记录可以追溯到最后一次修复，Click 的失败记录可以定位到生成阶段。两例说明，判断仓库任务是否完成，需要同时检查提交内容和独立验收结果。

HumanEval 结果限于固定五题，仓库任务结果限于两个参与调试的案例。Click 的模型源码修复尚未通过验收。要评估反思机制在其他任务上的效果，仍需在隔离环境中使用独立样本和一致的运行预算开展对照实验。MBPP 与 SWE-bench 官方评测尚未开展。
