# SpecGuard：规格约束测试与反馈修复助手

**方向 05：智能软件工程 · v0.2 工程实现与 MBPP 断言对照实验**

| 学号 | 姓名 | 工作安排 |
|---|---|---|
| SX2624010 | 周金毅 | Agent 主流程、规格门控、反馈修复与核心测试。 |
| BX2616901 | 樊佳佳 | 数据准备与划分、独立评估、指标统计和实验分析。 |
| SX2616071 | 杨余松 | 模型服务与 Docker 部署、CLI/Web 联调、演示与报告整合。 |

公开代码仓库：[specguard-agent](https://github.com/GinnneZhou/specguard-agent)

### 摘要

本项目实现了一个 Python 函数开发助手，支持根据需求生成代码、自动编写测试，并依据执行反馈修复代码。研究关注生成测试中的错误断言：在统一推理预算下，增加规格审查是否能够减少误修并提高最终正确率。

我们先用加法和回文两个预设案例验证了代码生成与修复流程。本次从 MBPP 验证集取出 90 条公开断言，单独考察测试审查的第一步。静态检查接受了其中 88 条。对这 88 条断言逐一修改期望值，检查器仍全部接受。把断言改成函数调用与自身比较后，检查器全部拒绝。第 3.3 节给出了对照方法、拒绝原因和复现代码。模型评审和修复效果尚待实测。

### 已实现功能

| 功能 | 对应实现 |
|---|---|
| 需求到代码、测试、修复闭环 | specguard/engine.py；CLI 与本地 Web |
| 四种策略与统一预算 | oneshot / feedback / unfiltered / gated |
| 评估隔离与可追溯日志 | evaluator 独立数据；候选、测试和调用记录 |
| 数据、汇总与复现工具 | scripts/；configs/；runs/ |
| 报告与使用说明 | 本报告、README、运行日志和演示截图 |

## 1. 系统设计与研究方法

### 1.1 系统流程

需求与函数接口 → 初始实现；需求 → 独立测试生成 → 静态检查与规格评审。随后在执行器中运行公开测试与获准生成测试，按错误反馈修复；预算耗尽或满足停止条件时选择最终候选。隐藏测试只在 Agent 完结后评估。

| 模块 | 职责 |
|---|---|
| backend.py / prompts.py | 接入本地模型服务；阶段提示与调用计数 |
| engine.py | 生成、门控、执行反馈、修复、候选选择与回退 |
| sandbox.py | 真实模型代码在 Docker 中执行；可信样例专用本地执行器 |
| datasets.py / evaluate.py | 任务与评估数据分离；结束后评估初始/最终候选 |
| reporting.py / cli.py / web.py | 汇总、命令行、可追溯交互展示 |

### 1.2 四种实验条件

| 策略 | 使用的反馈 | 作用 |
|---|---|---|
| oneshot | 单次生成，不修复 | 模型初始能力参考 |
| feedback | 公开测试的执行结果 | 普通反馈修复基线 |
| unfiltered | 公开测试与全部生成测试 | 观察错误测试的影响 |
| gated | 公开测试与门控后的生成测试 | 主方法；与上一行构成去门控消融 |

### 1.3 门控设计

测试生成器与规格评审器只读取需求和公开示例。静态检查拒绝恒真、自我比较及不受支持的断言形式；规格评审检查期望值是否有需求依据。接受决策独立于候选代码的执行结果，失败的有效测试仍用于反馈修复。

规格门控采用启发式判断，仍可能接受错误测试或拒绝有效测试。候选选择优先满足公开测试，并记录回退依据；最终正确率由独立隐藏测试评估。

### 1.4 预算与停止规则

当前配置：最多 3 轮修复、8 次模型调用、总输出 8,192 tokens、单次最多 1,536 tokens、最多 6 条生成测试，温度 0.2、种子 42。测试生成和评审计入同一预算，真实模型调用记录服务返回的 usage；缺失 usage 的运行标记为计量不完整。

停止条件包括一次生成完成、可用测试通过、候选不再改变和预算耗尽。最终选择仅依据公开信息；没有可执行测试的候选保持未验证状态。

## 2. 数据、评估与运行方案

### 2.1 数据划分

| 数据 | 使用方式 | 当前状态 |
|---|---|---|
| 内置演示（中文界面） | 加法、回文两个任务；公开测试与隐藏评估分离 | 已跑 8 条策略轨迹 |
| MBPP train / validation | ID 601–974 开发，511–600 用于验证 | 已检查 90 条公开断言，模型实验待跑 |
| HumanEval+ | 完整 164 个任务作为冻结最终测试；保留英文原提示 | 导出与评估工具已实现，待跑 |
| SpecGuard-12 | 12 个中文自定义函数任务；与 HumanEval 分开报告 | 模型结果待跑 |

MBPP 开发阶段使用一条原始测试作为公开示例，其余测试与参考实现单独保存，结果按该开发划分报告。HumanEval+ 的隐藏测试和参考实现与 Agent 上下文、工具返回及挂载目录隔离。中文演示与标准英文基准分别统计。

SpecGuard-12 用于自定义任务评估。目前完成了参考实现与测试的一致性检查，模型评估尚未运行；其结果与 HumanEval+ 分别报告。

当前适配器能从 69 道 HumanEval 原提示静态抽取可执行公开样例，另 95 道没有可执行公开样例。后者的 feedback 缺少反馈，会退化为一次生成。评估覆盖全部 164 题，同时报告这两个子组的结果。

### 2.2 指标与统计

- 初始/最终成功率：对应候选通过任务全部隐藏测试的比例。
- 救回率：初始失败而最终成功 / 初始失败；误修率：初始成功而最终失败 / 初始成功。
- 测试质量：结束后参考实现审计，加人工规格核验；候选通过率不是测试正确性标签。
- 成本：真实输入/输出 tokens、调用数、执行次数、端到端时延和峰值显存。
- 缺测、超时和服务异常分开记录，未评估任务保持缺测状态。

四条件固定模型、精度、任务和初始生成设置。反馈方法使用相同预算上限，并报告实际消耗；一次生成作为初始能力参考。统计比较采用任务配对，多种子按任务聚类分析。

### 2.3 24GB 单卡方案

主模型选 Qwen2.5-Coder-7B-Instruct，通过本地兼容 HTTP 服务接入。初始配置采用 BF16/FP16、单并发和较短上下文；根据显存测量调整量化方式或上下文长度，各条件使用相同配置。本项目采用推理实验，不进行微调。

本机离线验证使用 Python 3.9.6，尚未进行 NVIDIA GPU 和 Docker 集成实验。24GB 配置的可运行性、峰值显存和推理时延为待测项目。

数据来源：[MBPP](https://github.com/google-research/google-research/tree/master/mbpp)、[EvalPlus](https://github.com/evalplus/evalplus)；模型：[Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)。

## 3. 离线回放与 MBPP 断言对照实验

第 3.1、3.2 节使用预设响应（`replay-demo-NOT-A-MODEL`）验证程序流程。第 3.3 节直接调用项目的静态检查函数，使用 MBPP 公开样例，未调用模型。

验证数据保存在 reports/offline-smoke/evaluated.jsonl。每种策略运行两个内置任务，共 8 条已评估轨迹；35 项单元测试全部通过。环境与检查记录见 reports/validation.json。

| 策略 | 已评估轨迹 | 初始成功数 | 最终成功数 | 预设响应调用数 |
|---|---:|---:|---:|---:|
| oneshot | 2 | 0 | 0 | 2 |
| feedback | 2 | 0 | 1 | 3 |
| unfiltered | 2 | 0 | 2 | 8 |
| gated | 2 | 0 | 2 | 8 |

![离线流程回放最终成功数，每策略 2 个内置任务](SX2624010-assets/success.svg)

### 3.1 流程检查

加法任务的初始实现把加法写成减法，公开测试可以发现错误；回文任务初始实现只比较原始字符串，公开示例 level 不足以暴露大小写和标点问题。生成测试补充这些情况后，预设修复路径能够产生正确实现。

门控版在两个任务中各接受两条符合规格的测试，拒绝一条错误期望值测试和一条恒真测试；评估器随后检查隐藏用例。这确认了测试记录、拒绝原因、修复与独立评估的数据链路。

### 3.2 测量范围

本次两个任务的响应和修复路径均由样例预设。unfiltered 与 gated 最终成功数相同；这组数据仅反映离线流程的执行情况，方法间的性能差异仍需真实模型实验检验。

mock 的 token 为模拟计数，时延主要来自本地进程启动。真实模型的 token 消耗、推理延迟和 GPU 显存尚未测量。

### 3.3 MBPP 公开断言对照实验

如果一条测试写对了函数名和参数，却写错了期望值，静态检查能发现吗？以 MBPP/511 为例，公开样例要求 `find_Min_Sum(12)` 返回 `7`。把 `7` 改成 `8`，两条断言的语法结构相同，检查器都接受。再把右侧换成 `find_Min_Sum(12)`，检查器会拒绝这条自比较断言。

我们从 MBPP validation 的 90 道题（ID 511–600）各取第一条公开测试，直接调用 `static_test_check`。对通过检查的样例，各构造两个变体，保持左侧函数和参数不变。两组变体使用相同的题目，避免把原本就无法解析的样例算作成功拦截。整个过程只解析断言，不运行题目代码，也不读取隐藏测试或参考实现。

| 输入 | 样本数 | 通过静态检查 | 被拒绝 | 通过比例 |
|---|---:|---:|---:|---:|
| 原始公开断言 | 90 | 88 | 2 | 97.8% |
| 将期望值换成同类型的不同值 | 88 | 88 | 0 | 100.0% |
| 将期望值换成左侧函数调用 | 88 | 0 | 88 | 0.0% |

两条被拒的原始断言分别是 MBPP/533 和 MBPP/596。前者用类型对象 `int` 作参数，后者用 `sys.getsizeof(...)` 计算期望值，均超出了当前只允许字面量的规则。这里用公开样例衡量规则能覆盖的写法。实际运行时，系统只对新生成的测试应用这条规则，原有公开测试仍会执行。

静态检查可以排除这批自比较断言，但无法分辨同样写法下的两个不同答案。下一步会在相同题目和预算下比较 `unfiltered` 与 `gated`，分别统计被接受的测试与参考实现的一致率、修复前后隐藏测试的通过情况和额外调用成本。表中的比例只反映断言通过静态检查的情况，不能据此推断模型解题成功率或误修率。

<details>
<summary>复现 266 次静态检查（Python 3.9.6）</summary>

使用 [SpecGuard c396a55](https://github.com/GinnneZhou/specguard-agent/tree/c396a556a3ae9e141d80fb6189f4bc89780d3e81) 的项目根目录。以下命令准备验证集，并检查公开输入与[数据清单](https://github.com/GinnneZhou/specguard-agent/blob/c396a556a3ae9e141d80fb6189f4bc89780d3e81/reports/mbpp-dev-manifest.json)中的哈希是否一致。

```bash
python3 scripts/prepare_data.py mbpp --split validation --output data/prepared/mbpp-dev
python3 - <<'PY'
import ast, hashlib, json
from collections import Counter
from pathlib import Path
from specguard.datasets import load_tasks
from specguard.engine import static_test_check

path = Path("data/prepared/mbpp-dev/tasks.jsonl")
manifest = json.loads(Path("reports/mbpp-dev-manifest.json").read_text())
assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["public_sha256"]
original, changed, repeated = Counter(), Counter(), Counter()
for task in load_tasks(path):
    test, = task.public_tests
    ok, reason = static_test_check(test, task.entry_point)
    original[reason] += 1
    if not ok:
        print(task.task_id, reason)
        continue
    expr = ast.parse(test).body[0].test
    call = ast.unparse(expr.left)
    value = ast.literal_eval(expr.comparators[0])
    if type(value) is bool:
        other = not value
    elif type(value) in (int, float):
        other = value + 1
    elif type(value) is str:
        other = value + "!"
    elif type(value) is dict:
        other = {} if value else {"x": 1}
    else:  # list or tuple
        other = value + type(value)([0])
    assert type(other) is type(value) and other != value
    changed[static_test_check(f"assert {call} == {other!r}", task.entry_point)[1]] += 1
    repeated[static_test_check(f"assert {call} == {call}", task.entry_point)[1]] += 1
print(original, changed, repeated)
PY
```

</details>

## 4. 演示案例

以下为本地 Web 的 replay 演示。截图中的代码、测试审查和候选轨迹对应 reports/offline-smoke/evaluated.jsonl。

### 案例 A：加法错误与错误测试

需求：add(a, b) 返回两数之和。初始代码 return a - b，公开测试 add(2, 3) == 5 失败。门控接受正确加法断言，拒绝 add(2, 3) == -1 及 assert True。预设修复变为 return a + b，最终通过 3 条隐藏用例。

![案例 A：加法任务的本地演示界面，replay](SX2624010-assets/demo-add.jpg)

### 案例 B：公开示例通过，但边界需求遗漏

需求：忽略大小写和非字母数字后判断回文。初始代码直接比较字符串与逆序，能通过 level。生成测试加入 Panama 句子，修复实现先清洗并小写再比较；错误测试 is_palindrome('Ab') == True 被拒绝。最终通过 4 条隐藏用例。

![案例 B：回文任务的本地演示界面，replay](SX2624010-assets/demo-palindrome.jpg)

## 5. 复现与讨论

### 5.1 本地复现入口

```sh
python3 -m unittest discover -s tests -v
python3 -m specguard smoke --out runs/smoke-new
python3 -m specguard web --backend replay
```

在项目目录执行；输出目录需尚未存在。Web 默认仅在本地提供演示。真实模型实验、Docker 构建和基准命令见 README.md；实验设计见本报告第 1、2 节。每次运行保留代码版本、数据哈希、模型 revision、配置、种子与原始日志。

### 5.2 后续实验

计划先在 24GB GPU 上用 MBPP/511–515 检查模型服务、Docker 执行和资源开销。确认运行正常后，固定种子 42，在验证集 90 题上运行四种策略，每组单独保存并评估。前 5 题的试运行记录不重复计入汇总。配置冻结后再运行完整 HumanEval+。

### 5.3 局限与讨论

规格评审仍是模型判断，可能与代码生成共享错误；静态门控限制测试表达形式，可能拒绝有用复杂测试。公开代码基准可能被基础模型训练见过，函数级任务也不能代表真实仓库维护。参考实现审计不是完备正确性证明。当前没有真实 GPU 结果，不能回答研究假设是否成立。

### 参考资料

[1] 课程：[2026 综合作业要求](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/README.md)、[方向 05](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/05-Software-Engineering/README.md)。

[2] Qwen 团队：[Qwen2.5-Coder-7B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)。

[3] Google Research：[Mostly Basic Python Problems](https://github.com/google-research/google-research/tree/master/mbpp)。

[4] EvalPlus：[代码正确性增强评估工具与数据](https://github.com/evalplus/evalplus)。

[5] Chen et al.：[Teaching Large Language Models to Self-Debug](https://arxiv.org/abs/2304.05128)。

[6] Chen et al.：[Revisit Self-Debugging with Self-Generated Tests for Code Generation](https://arxiv.org/abs/2501.12793)。
