# SpecGuard：规格约束测试与反馈修复助手

**方向 05：智能软件工程 · v0.1 工程实现与离线验证报告**

| 学号 | 姓名 | 工作安排 |
|---|---|---|
| SX2624010 | 周金毅 | Agent 主流程、规格门控、反馈修复与核心测试。 |
| BX2616901 | 樊佳佳 | 数据准备与划分、独立评估、指标统计和实验分析。 |
| SX2616071 | 杨余松 | 模型服务与 Docker 部署、CLI/Web 联调、演示与报告整合。 |

公开代码仓库：[specguard-agent](https://github.com/GinnneZhou/specguard-agent)

### 摘要

本项目实现了一个 Python 函数开发助手，支持根据需求生成代码、自动编写测试，并依据执行反馈修复代码。研究关注生成测试中的错误断言：在统一推理预算下，增加规格审查是否能够减少误修并提高最终正确率。

系统提供 CLI 和 Web 界面，实现了四种对照策略、预算计数、执行隔离接口及独立评估。本阶段通过预设响应的 replay 模式验证生成、测试、修复和评估流程；真实模型、GPU 和完整基准实验尚未开展。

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
| MBPP train / validation | ID 601-974 开发；511-600 配置选择；记录下载哈希 | 已准备 90 条验证任务；真实实验待跑 |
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

## 3. 离线验证结果

本节使用 deterministic replay / mock，模型标识为 replay-demo-NOT-A-MODEL。响应由内置样例预设，以下结果用于验证程序流程。

验证数据保存在 reports/offline-smoke/evaluated.jsonl。每种策略运行两个内置任务，共 8 条已评估轨迹；35 项单元测试全部通过。环境与检查记录见 reports/validation.json。

| 策略 | 已评估轨迹 | 初始成功数 | 最终成功数 | 预设响应调用数 |
|---|---:|---:|---:|---:|
| oneshot | 2 | 0 | 0 | 2 |
| feedback | 2 | 0 | 1 | 3 |
| unfiltered | 2 | 0 | 2 | 8 |
| gated | 2 | 0 | 2 | 8 |

![离线流程回放最终成功数；每策略 2 个内置任务](SX2624010-assets/success.svg)

### 3.1 流程检查

加法任务的初始实现把加法写成减法，公开测试可以发现错误；回文任务初始实现只比较原始字符串，公开示例 level 不足以暴露大小写和标点问题。生成测试补充这些情况后，预设修复路径能够产生正确实现。

门控版在两个任务中各接受两条符合规格的测试，拒绝一条错误期望值测试和一条恒真测试；评估器随后检查隐藏用例。这确认了测试记录、拒绝原因、修复与独立评估的数据链路。

### 3.2 测量范围

本次两个任务的响应和修复路径均由样例预设。unfiltered 与 gated 最终成功数相同；这组数据仅反映离线流程的执行情况，方法间的性能差异仍需真实模型实验检验。

mock 的 token 为模拟计数，时延主要来自本地进程启动。真实模型的 token 消耗、推理延迟和 GPU 显存尚未测量。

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

下一步在 24GB GPU 上验证模型服务与 Docker 执行器，使用少量 MBPP 任务测量资源开销，再开展四条件开发实验。配置冻结后运行完整 HumanEval+，比较最终成功率、误修率、救回率与成本，并分析成功修复、错误测试和回退案例。

### 5.3 局限与讨论

规格评审仍是模型判断，可能与代码生成共享错误；静态门控限制测试表达形式，可能拒绝有用复杂测试。公开代码基准可能被基础模型训练见过，函数级任务也不能代表真实仓库维护。参考实现审计不是完备正确性证明。当前没有真实 GPU 结果，不能回答研究假设是否成立。

本阶段完成了系统实现、评估接口和离线演示。后续实验将检验规格门控对错误测试及误修的影响，以及审查开销与修复收益之间的关系。

### 参考资料

[1] 课程：[2026 综合作业要求](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/README.md)、[方向 05](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/05-Software-Engineering/README.md)。

[2] Qwen 团队：[Qwen2.5-Coder-7B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)。

[3] Google Research：[Mostly Basic Python Problems](https://github.com/google-research/google-research/tree/master/mbpp)。

[4] EvalPlus：[代码正确性增强评估工具与数据](https://github.com/evalplus/evalplus)。

[5] Chen et al.：[Teaching Large Language Models to Self-Debug](https://arxiv.org/abs/2304.05128)。

[6] Chen et al.：[Revisit Self-Debugging with Self-Generated Tests for Code Generation](https://arxiv.org/abs/2501.12793)。
