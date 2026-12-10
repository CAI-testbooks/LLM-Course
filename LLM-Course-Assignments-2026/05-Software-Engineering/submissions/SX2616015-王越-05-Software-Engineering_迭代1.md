# RepoDev-Agent 智能软件开发助手

| 项目 | 信息 |
| --- | --- |
| 作业方向 | 05 · 智能软件工程综合作业 |
| 学号 | SX2616015 |
| 姓名 | 王越 |
| 代码仓库 | [RepoDev-Agent](https://github.com/CCCyueyueyueyue/RepoDev-Agent-) |

## 摘要

RepoDev-Agent 面向 Python 代码仓库，将自然语言需求转化为可逐项检查的任务，在独立工作副本中调用代码模型生成候选补丁，并保存工具轨迹和独立验收证据。系统以 `sweagent` 为执行引擎，以 `repodev` 组织需求、仓库上下文、Git 基线和验收。实验选取 Packaging 的环境标记功能开发和 Click 的标准输入回归修复。参考补丁经引擎回放后，两例分别通过 5 项和 4 项独立验收。两例的真实模型请求均在连接时失败，模型在这组任务上的生成效果尚无可用结果。

## 一、系统设计

`sweagent` 管理模型与工具的往返。`repodev` 为一次软件开发任务准备输入和工作副本，并在引擎退出后按 Git 差异和测试结果判断任务状态。两个 Python 包随同一个项目安装。

```mermaid
flowchart LR
    T["任务、验收条件与仓库上下文"] --> A["sweagent · DefaultAgent"]
    A -->|消息历史| M["模型客户端"]
    M -->|工具请求| A
    A -->|文件操作| E["受控文件后端"]
    E -->|结果和返回码| A
    A -->|退出信息和轨迹| R["repodev · 补丁与独立验收"]
```

### 1. `sweagent` 执行引擎

| 源码位置 | 职责 |
| --- | --- |
| `src/sweagent/__init__.py` | 定义 `Agent`、`Model` 和 `Environment` 接口，约定任务运行、模型请求、动作执行和序列化的基本行为。 |
| `src/sweagent/agents/default.py` | `DefaultAgent` 维护消息历史，逐轮查询模型、执行动作并回传观察，同时记录预算和退出状态。 |
| `src/sweagent/models/litellm_model.py` | `LitellmModel` 通过 LiteLLM 请求模型，注册工具定义，解析模型响应，并记录可用的成本信息。 |
| `src/sweagent/models/utils/actions_toolcall.py` | 将工具执行结果封装为与原请求对应的消息。观察记录包含原始输出、返回码和时间戳。 |
| `src/sweagent/environments/`、`config/` 和 `run/` | 提供通用后端、配置和引擎命令行。本文的两个仓库案例通过 `Environment` 接口接入受控文件后端。 |

#### 模型与工具循环

1. `DefaultAgent.run()` 使用 Jinja2 将系统约束和任务渲染为初始消息。任务输入包含需求、验收条件和仓库资料，随后每轮运行都沿用累积的消息历史。
2. `query()` 将消息历史交给模型客户端。在真实模型模式下，LiteLLM 请求携带七种文件工具的 JSON Schema。模型返回 `tool_calls` 后，动作解析器校验工具名和参数字段，生成引擎可以执行的动作。`tool_call_id` 随动作保留，用于关联工具请求及其结果。
3. `execute_actions()` 按顺序调用 `Environment.execute()`。例如 Click 案例的按行读取动作指定了 `src/click/testing.py` 的第 115–127 行。后端读取副本后返回文本和返回码，模型客户端将它们写为 `tool` 消息。片段匹配失败等操作错误也经这条路径反馈。
4. `submit_patch` 在工作副本存在改动时触发 `Submitted`。引擎追加退出消息并返回 `exit_status` 与 `submission`，由工作流记录变更文件、生成补丁并安排验收。

#### 工具的定义与约束

`repodev/execution/file_tools.py` 从同一份定义生成模型工具描述和后端需要的参数约束。真实模型运行时，`LitellmModel` 接收这组工具及其解析器，`DefaultAgent` 按统一接口调用文件后端。七种操作包括列出可访问文件、读取整文件、搜索字面文本、按行读取、写入整文件、替换唯一匹配片段和提交补丁。

仓库案例把 `src/` 下选定的 Python 文件设为可编辑，把 `tests/` 下的测试文件设为只读。这些文件工具在本次任务的 `project/` 副本内读写。后端校验每次操作的路径、字段和内容大小。单次按行读取最多 100 行，片段替换要求旧文本在文件中恰好匹配一次。工具轨迹记录模型读取的代码和执行的修改。

#### 预算、异常与运行轨迹

在发起下一次模型查询前，引擎检查调用次数、累计估算成本和运行时间。两个仓库案例设置的阈值分别为 35 次查询、0.25 美元和 240 秒。达到步数或成本上限时记录 `LimitsExceeded`，达到时间阈值时记录 `TimeExceeded`。格式错误进入消息历史供模型修正，连续三次格式错误时记录 `RepeatedFormatError`。循环中的未捕获异常也写入退出消息。

每次运行新建一个 `DefaultAgent`。引擎通过 `save(None)` 返回序列化后的消息、动作、观察、配置、请求次数和退出信息。工作流再附加任务 ID、模型来源、后端类型及用量，遮盖已知凭据后写入 `trajectory.json`。当模型服务返回用量时，记录可汇总 Token 数和成本估算。课题使用 Qwen3-Coder Flash，确定性演示和参考补丁回放也由同一执行循环驱动。

### 2. `repodev` 任务编排

1. **需求整理。** `repodev.workflow.develop` 用规则拆分需求，将明确写出的预期行为转为验收条件，并按正常、边界、异常或兼容性提示生成测试任务。工作流还读取仓库说明和测试配置，为模型提供带来源的上下文。
2. **建立基线。** 仓库案例入口校验固定源码归档，为任务创建 `project/` 工作副本和 Git 基线。独立测试先在基线上复现预期失败，任务记录保留测试输出和执行状态。
3. **生成及验证补丁。** 引擎提交后，工作流核对实际文件变更并导出 `changes.patch`。审查者确认补丁的 SHA-256 后，验收入口在重新解压的完整基线副本上应用补丁，运行预先编写的独立测试。`Submitted` 表示引擎已交回修改，`candidate` 表示工作流已得到待审查补丁，复测结论写入 `reviewed-verification.json`。

| 产物 | 可核对的信息 |
| --- | --- |
| `requirements.json`、`context.json` | 需求、验收条件、测试任务、仓库资料和文件范围 |
| `task.json`、`baseline.json` | 任务步骤、状态变更和修改前的测试输出 |
| `trajectory.json`、`changes.patch` | 模型与工具轨迹、引擎退出原因和实际代码差异 |
| `evidence.json`、`reviewed-verification.json` | 候选状态、模型来源以及审查后的独立验收结果 |

## 二、实验设计与案例

实验使用两个自定义 Python 仓库任务。每例固定需求、基线提交和独立测试，指标为通过的用例数、通过的任务数及工具调用次数。同一组用例依次用于基线复现、参考实现检查和回放补丁复测。这里的**参考补丁回放**指把公开参考实现转换为文件工具调用，由 `DefaultAgent` 执行并提交，再独立检查生成的 Git 补丁。

### 案例一 · Packaging #885 锁文件环境标记

**任务。** 为 `Marker` 接口增加 PEP 751 需要的 `extras` 与 `dependency_groups`。集合成员比较使用规范化后的名称，锁文件上下文中缺省集合为空，同时保留已有 `extra` 及未知标记的处理行为。 [Packaging #885](https://github.com/pypa/packaging/issues/885)

**复现与实现。** 在固定基线 `d8e3b31` 上，集合成员、依赖组名称规范化与否定、缺省集合三项用例失败，两项兼容性用例通过。回放从列出文件和搜索相关符号开始，按行读取词法分析与标记求值代码，再修改 `src/packaging/_tokenizer.py` 和 `src/packaging/markers.py`。24 次工具调用包括 1 次列文件、2 次搜索、10 次按行读取、10 次片段替换和 1 次提交。

**结果。** 在干净基线应用经审查的补丁后，5 项独立验收全部通过。

![Packaging #885 的固定基线、参考补丁回放和独立验收记录](RepoDev-Agent-assets/packaging-885.png)

*图 1　Packaging 功能开发的参考补丁回放记录。*

### 案例二 · Click #2939 标准输入回归修复

**任务。** 在 Click 8.2.1 中，用 `CliRunner` 测试接受 `click.File("r")` 的命令。命令以 `-` 读取模拟标准输入时，多行输入结束或输入为空都会误报 `Aborted!`。预期是正常返回，同时保留普通文件读取和交互提示在输入耗尽时的原有行为。 [Click #2939](https://github.com/pallets/click/issues/2939)

**复现与修复。** 在固定基线 `fd183b2` 上，多行和空输入两项用例失败，另外两项通过。回放搜索输入处理函数并按行定位，修改 `src/click/testing.py`，使文件迭代按正常的迭代结束语义返回，在两处交互提示中处理输入耗尽。9 次工具调用包括 1 次列文件、1 次搜索、3 次按行读取、3 次片段替换和 1 次提交。

**结果。** 在干净基线应用经审查的补丁后，4 项独立验收全部通过。

![Click #2939 的固定基线、参考补丁回放和独立验收记录](RepoDev-Agent-assets/click-2939.png)

*图 2　Click 回归修复的参考补丁回放记录。*

### 结果与范围

| 案例 | 基线用例通过 | 参考提交用例通过 | 参考补丁回放用例通过 | Qwen3-Coder Flash 实际运行 |
| --- | ---: | ---: | ---: | --- |
| Packaging #885 | 2/5 | 5/5 | 5/5 | 首次请求连接失败 |
| Click #2939 | 2/4 | 4/4 | 4/4 | 首次请求连接失败 |

参考补丁回放通过 **2/2 个任务**，合计通过 **9/9 项独立验收**。两次真实模型尝试均在工具执行前中止，未生成候选补丁，因此本组实验缺少可用于评价模型生成表现的完成记录。在内置功能示例的模型接入验证中，Qwen3-Coder Flash 完成 4 次工具调用，生成的候选补丁经审查后通过 4 项独立测试。项目本身在 Windows Python 3.11.9 上通过 **40 项 pytest 测试**，覆盖模型工具协议、文件范围、候选生成流程和任务记录等行为。

## 三、运行与复现

### 1. 安装与运行

在 Windows 上准备 Git 和 Python 3.11，再按仓库 README 安装锁定依赖。以下命令在项目根目录查看执行引擎入口、运行内置演示和运行项目测试。

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m sweagent --help
& $python -m repodev.workflow.develop
& $python -m pytest -q
```

内置演示使用确定性模型，运行记录保存在 `.repodev/develop/` 下。

### 2. 复核独立验收

表中列出了复现基线与上游参考结果所用的版本。`benchmarks/acceptance.py` 从给定检出目录加载目标仓库的源码，并运行与案例相同的测试。

| 案例编号 | GitHub 仓库 | 基线归档版本 | 参考归档版本 |
| --- | --- | --- | --- |
| `packaging-885` | `pypa/packaging` | `d8e3b31b734926ebbcaff654279f6855a73e052f` | `f58537628042c7f29780b9d33f31597e7fc9d664` |
| `click-2939` | `pallets/click` | `fd183b2` | `2a0e3ba907927ade6951d5732b775f11b54cb766` |

以下以 Packaging 为例。复核 Click 时，使用表中对应的案例编号、仓库和版本。基线出现表中的预期失败，参考版本应通过全部用例。

```powershell
$case = 'packaging-885'
$repository = 'pypa/packaging'
$revisions = @(
    'd8e3b31b734926ebbcaff654279f6855a73e052f',
    'f58537628042c7f29780b9d33f31597e7fc9d664'
)
$caseDir = Join-Path (Get-Location) ".repodev\course-eval\$case"
New-Item -ItemType Directory -Force -Path $caseDir | Out-Null

foreach ($revision in $revisions) {
    $archive = Join-Path $caseDir "$revision.zip"
    $checkoutDir = Join-Path $caseDir $revision
    Invoke-WebRequest "https://codeload.github.com/$repository/zip/$revision" -OutFile $archive
    Expand-Archive -LiteralPath $archive -DestinationPath $checkoutDir -Force
    $checkout = Get-ChildItem -LiteralPath $checkoutDir -Directory |
        Select-Object -First 1 -ExpandProperty FullName
    & $python -I -B -X utf8 .\benchmarks\acceptance.py $case $checkout
}
```

### 3. 生成候选并复测

按 README 配置 Qwen3-Coder Flash 的服务和凭据后，用相同基线归档启动模型运行。`run` 会先校验归档 SHA-256、建立基线并执行独立测试，再请求模型生成候选。

```powershell
$archive = Join-Path $caseDir "$($revisions[0]).zip"
& $python .\benchmarks\run_case.py run $case --archive $archive
```

得到候选后，从命令报告的 `evidence.json` 路径找到运行目录。审查该目录的 `changes.patch` 后，在下面的命令中填入同一目录和已核对的补丁摘要。复测结果保存在该目录的 `reviewed-verification.json`。

```powershell
& $python .\benchmarks\run_case.py verify $case --archive $archive --run-dir '<候选运行目录>' --reviewed-sha256 '<已核对的 SHA-256>'
```

## 四、结论与局限

项目实现了从需求整理、模型工具执行到候选补丁和独立验收的流程。两个仓库案例证明，同一执行引擎可以完成多文件功能修改和单文件回归修复的补丁回放，并留下可检查的运行轨迹。测试规划当前生成的是测试任务，案例实际执行的是预先编写的独立用例。自动编写单元测试、基于独立测试结果的自动反思与再次修复尚未实现。本文评估的数据范围为两个自定义任务，HumanEval、MBPP 和 SWE-bench 的正式评测及仓库案例的真实模型成功率仍缺少实测结果。
