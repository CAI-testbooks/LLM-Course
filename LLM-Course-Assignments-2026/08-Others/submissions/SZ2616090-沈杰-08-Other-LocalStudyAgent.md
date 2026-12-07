# 面向课程资料的本地优先智能体——基于小模型与云端协同的学习任务助手

- **提交人**：SZ2616090 沈杰
- **小组成员**：SZ2616090 沈杰、SZ2616089 韩越、SZ2616153 刘明浩
- **提交方向**：08-Other（自由选题 · 关键词 `LocalStudyAgent`）
- **报告性质**：**阶段报告（PR 2/6 · 阶段 2：多步状态机 Agent、受限工具执行、安全导出与对照组 B）**
- **日期**：2026-12-07
- **独立代码仓库**：[https://github.com/Sj295/local-study-agent](https://github.com/Sj295/local-study-agent)
- **累计版本记录**：PR1 [`v0.1`](https://github.com/Sj295/local-study-agent/tree/v0.1)（commit [`9d622ec`](https://github.com/Sj295/local-study-agent/commit/9d622ecbc3a0d1a482b3c276c4326bcdd692f314)）→ PR2 [`v0.2`](https://github.com/Sj295/local-study-agent/tree/v0.2)（commit [`e9d3f9a`](https://github.com/Sj295/local-study-agent/commit/e9d3f9a6559dad332108157967f15b2fcbe5a726)）

> **阶段边界声明**：本阶段（PR2 / `v0.2`）在 PR1 普通 RAG（对照组 A）基础上，交付**纯本地多步学习任务 Agent（对照组 B）**、四类受限工具与安全导出、可取消本地界面、A/B 开发集同题对比、5 例故障注入恢复验证，以及**冻结的 60 题测试集（SHA-256 锁定）**。**本阶段云端升级开关保持关闭（云端 API 调用 0 次，费用 0.00 元），尚未接入云端模型适配器与路由 v1/v2**（分别规划在 PR3 与 PR4）。文中 PR3–PR6 均明确标为“计划”，所有实验数据均来自本机真实运行日志，且严格区分“程序检查通过率”与 PR5“人工盲评端到端成功率 / 引用支持率”。

---

## 1. 摘要

本项目面向单用户中文课程资料学习场景，研究“本地小模型 + 可追溯 RAG + 受限工具与校验修复 + 预算约束云端协同”的工程与实验权衡。核心研究问题为：在相同资料、任务与工具条件下，受预算约束的云端升级机制能否提升本地小模型 Agent 的任务成功率，以及提升质量需要多少 API 调用、费用与等待时间。

- **阶段 1（PR1 / `v0.1`，已完成）**：完成 Python 3.12 + `uv.lock` 工程骨架、30 份开放许可中文大模型课程语料（含 PDF 乱码与扫描件防护）、20 题本地模型基线探测（选定 `qwen3:8b` Q4_K_M 为主模型，`qwen3:4b` 为快速基线）、有界分块/top-k 对照及对照组 A（普通 RAG）30 题开发集基线。
- **阶段 2（PR2 / `v0.2`，本次交付）**：
  1. **显式状态机与受限工具集（对照组 B）**：实现 `LocalStudyAgent` 显式状态机（`received → planning → validating_plan → executing_tools → checking_evidence → generating → validating_result → repairing → exporting → completed/insufficient_evidence/failed/cancelled`）与四类白名单工具（`search_documents`、`read_chunks`、`validate_result`、`export_markdown`），施加硬上限（最多 8 步、单步最多修复/重试 1 次、总模型调用上限 12 次）及严格路径越界拦截（仅允许导出至 `runs/exports/`，原始资料只读）。
  2. **多类任务结构化与安全导出**：为跨文档比较、复习提纲、练习题生成（题干/答案/解析/来源）与带天数约束复习计划引入专用 Pydantic Schema，并导出包含元数据、执行步骤与可定位引用的 Markdown 文件。
  3. **可取消本地界面与自动化验证**：Streamlit 工作台升级为后台线程执行 + 实时状态与步骤展示 + 真实“取消当前任务”按钮（取消后立即停止后续模型与工具调用）；新增 26 项 PR2 边界测试，全套 `pytest` 达到 **43/43 离线通过**（约 1.2 s）。
  4. **开发集 A/B 严格同题对比与故障恢复实测**：在 `benchmarks/dev_tasks_30.json`（30 题，同模型 `qwen3:8b`、同语料、同分块 `c450_o60`）上，对照组 B 相比对照组 A：累计文档召回从 **81.0% → 93.3%**（+12.3 pp），严格结构约束通过率从 **24/30 (80.0%) → 29/30 (96.7%)**（+16.7 pp，其中 `quiz_generation` 从 **0/5 → 5/5**），引用有效率 **100.0%**（104/104），工具调用正确率 **100.0%**（170/170），代价为端到端中位耗时由 **15.58 s 增至 69.62 s**、总模型调用由 30 次增至 85 次；5 例工具故障注入恢复专项验证达到 **5/5 通过**。
  5. **构建并冻结 60 题测试集**：按 `benchmarks/TEST_SPEC.md` 完成 6 类各 10 题（`refusal_or_recovery` 含 5 题拒答 + 5 题固定规则瞬时故障恢复）的 `benchmarks/test_tasks_60.json`，冻结 SHA-256 为 `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03` 并写入 `pytest` 锁定防篡改。

---

## 2. 选题理由、相关工作对照与两阶段累计进度

### 2.1 课程要求对应

| 课程要求 / 分值 | 阶段 1（PR1 / `v0.1`）已交付 | 阶段 2（PR2 / `v0.2`）本次新增交付 |
| --- | --- | --- |
| 过程性迭代（30 分） | PR1、PDF `/ToUnicode` 乱码防护、代理干扰与 Schema 必填修复 | PR2、SQLite 级联误删修复、`AgentPlan` 截断压缩修复、证据均衡预览修复（27/30 → 29/30） |
| 完整性与复现性（20 分） | 公开仓库、`uv.lock`、6 份离线样例、`doctor/ingest/ask/eval/pytest` | 43 项离线单测、一键演示 `scripts/demo_pr2.py`、更新架构与复现文档 |
| 技术深度与创新（30 分） | 20 题 4B/8B 基线、分块/top-k 对照、对照组 A（普通 RAG） | 显式状态机 Agent（对照组 B）、受限工具与有界修复、A/B 开发集严格对比、5 例故障恢复验证、60 题冻结测试集 |
| 报告质量（15 分） | 阶段 1 报告与 4 类普通 RAG 失败分析 | 阶段 2 累计报告：A/B 量化对比（含 token/延迟代价）、真实缺陷与语义抽查分析 |
| Demo 与展示（5 分） | Streamlit 三页面基础界面 | 工作台多步步骤/故障演练/Markdown 下载/实时取消界面截图（4 张）与 CLI 演示脚本 |

### 2.2 与 2025 往年项目对照

参考课程仓库 2025 年提交（未复现其实验结果）：医疗 RAG（SX2516078 李威）与金融 RAG（SZ2515029 许晋诚）验证了本地小模型结合 RAG 与引用溯源的基本可行性；数据分析代理（SX2508019 叶思雨）体现了“输入任务 → 工具执行 → 产物导出”闭环；具身智能体（SX2516063 魏文玺）聚焦仿真环境交互。本项目聚焦中文课程资料学习任务，系统构建并测量“普通 RAG（A）→ 纯本地校验修复 Agent（B）→ 预算约束混合协同 Agent（C，含路由 v1/v2 与引用支持性校验）→ 云端参照（D）”的质量、引用支持率、延迟与费用权衡。

---

## 3. 语料数据与 60 题冻结测试集

### 3.1 开放许可中文课程语料（30 份，PR1 建立、PR2 沿用）

正式语料保持 30 份明确开放许可中文大模型课程资料（约 3.33 MB，完整来源、固定 commit 与 SHA-256 见 [`data/manifests/corpus_manifest.json`](https://github.com/Sj295/local-study-agent/blob/v0.2/data/manifests/corpus_manifest.json)）：

| 上游来源 | 固定 Commit | 份数 | 格式 | 许可协议 | 覆盖主题 |
| --- | --- | ---: | --- | --- | --- |
| `datawhalechina/happy-llm` | `1e0b3a1e6f89` | 7 | Markdown | CC BY-NC-SA 4.0 | NLP 基础、Transformer、PLM、LLM、训练实践、应用、强化学习 GRPO |
| `datawhalechina/all-in-rag` | `df20779771ce` | 11 | Markdown | CC BY-NC-SA 4.0 | RAG 流程、加载、分块、嵌入、向量库、索引优化、混合检索、重构、进阶、评估、Agentic RAG |
| `datawhalechina/hello-agents` | `c52b39dc875c` | 7 | Markdown | CC BY-NC-SA 4.0 | 智能体基础、LLM 基础、经典范式、记忆与检索、上下文工程、MCP/A2A 协议、性能评估 |
| `ZiwayZhao/LLM-Fundamentals-zh` | `77b65c7a9d24` | 4 | PDF | CC BY-NC-SA 4.0 | 第 4 章现代 Transformer、第 6 章推理优化、第 11 章后训练对齐、第 13 章评估 |
| 项目自编导引 `course_study_guide_llm_core.txt` | local | 1 | TXT | CC BY 4.0 | 注意力机制、RAG、PEFT 与 Agent 核心要点 |

### 3.2 开发集与冻结测试集（PR2 完成冻结）

| 数据集 | 路径 | 题量 | 类别分布 | SHA-256 哈希 | 使用规则 |
| --- | --- | ---: | --- | --- | --- |
| 开发集（Dev） | [`benchmarks/dev_tasks_30.json`](https://github.com/Sj295/local-study-agent/blob/v0.2/benchmarks/dev_tasks_30.json) | 30 | 6 类 × 5 题（拒答 5 题） | `177e7f8a587b3f3056ebe7c80b516484b2b31c452e1398e4ec0e5442b9faef3c` | PR1–PR4 调参与错误分析 |
| **冻结测试集（Test）** | [`benchmarks/test_tasks_60.json`](https://github.com/Sj295/local-study-agent/blob/v0.2/benchmarks/test_tasks_60.json) | **60** | 6 类 × 10 题（5 拒答 + 5 固定故障恢复） | `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03` | **PR2 起冻结，禁止调参，仅 PR5 一次性主实验使用** |

- **隔离与静态核验**：`test_tasks_60.json` 与 `dev_tasks_30.json` 共享同一 30 份课程知识库（严格限定为“同语料库未见学习任务泛化”），但 60 条问题 ID、文本与约束组合与开发集完全零重叠；通过离线静态文本脚本确认全部 55 道可答样本的 `reference_doc_ids` 与 `required_evidence_keywords` 均真实存在于对应语料文档中，且全程未在测试集上运行任何模型推理。
- **固定规则故障注入**：测试集 `refusal_or_recovery` 的 5 道故障恢复题采用 `ToolExecutor` 侧确定性注入（3 题 `search_documents` 首次 `transient_timeout`，2 题 `read_chunks` 首次 `transient_io_error`，故障信息绝不泄露给模型 Prompt），用于严格检验“工具瞬时故障恢复”与“资料缺失拒答”的语义区分；文件哈希已锁定至 [`tests/test_benchmarks.py`](https://github.com/Sj295/local-study-agent/blob/v0.2/tests/test_benchmarks.py)。

---

## 4. PR2 系统架构：显式状态机、受限工具与安全不变量

详细架构与状态转移说明见 [`docs/ARCHITECTURE.md`](https://github.com/Sj295/local-study-agent/blob/v0.2/docs/ARCHITECTURE.md)。PR2 核心新增以下模块：

1. **受限工具执行器与安全导出（[`src/local_study_agent/tools/executor.py`](https://github.com/Sj295/local-study-agent/blob/v0.2/src/local_study_agent/tools/executor.py)）**：
   - 白名单 `TOOL_ALLOWLIST = ("search_documents", "read_chunks", "validate_result", "export_markdown")`，任何未授权工具名直接拦截；
   - 四类工具均采用严格 Pydantic 参数校验（如 `top_k` 严格要求 1–10 整数，拒收布尔值/字符串/越界值；`query` 与 `chunk_ids` 拒收空白）；
   - `export_markdown` 经 `resolve_safe_export_path` 强制限定写入 `runs/exports/`，拦截 `..`、绝对路径、`~`、目录分隔符与空字节，绝不触碰或修改原始资料；
   - 内置 `FaultInjector` 按调用次数确定性注入 `transient_timeout`、`transient_io_error` 或 `permanent_error`。
2. **显式状态机 Agent（[`src/local_study_agent/agent/state_machine.py`](https://github.com/Sj295/local-study-agent/blob/v0.2/src/local_study_agent/agent/state_machine.py)）**：
   - **任务规划与校验**：`AgentPlan` 识别任务类型、拆分 1–3 个检索子查询并生成 3–6 步白名单计划；若规划 JSON 失败或含违规工具，最多修复 1 次。
   - **工具执行与故障恢复**：顺序执行多轮 `search_documents`，针对 `min_sources >= 2` 的限定文档比较自动补查未覆盖文档；工具遇可重试瞬时故障时进入 `repairing` 状态自动重试（单步最多 1 次）；若重试耗尽或遇永久故障则立即以 `status="failed"` 终止，绝不误报 `insufficient_evidence`。
   - **工具结果驱动的下一步决策（`checking_evidence`）**：模型审查均衡选取的候选片段摘要（`EvidenceDecisionPayload`），动态决定 `generate`、`search_more`、`read_more` 或 `insufficient_evidence`；随后通过 `read_chunks` 工具读取完整分块原文。
   - **结构化生成、程序校验与有界修复**：依据任务类型选用 `GroundedAnswerPayload`、`CrossDocComparePayload`、`ReviewOutlinePayload`、`QuizGenerationPayload` 或 `StudyPlanPayload`；调用 `validate_result` 校验无截断、引用全部可解析、来源文档数与题量/天数约束；不通过时携带精确错误清单进入 `repairing` 最多修复 1 次，仍不通过则显式失败并保留部分成果。
   - **硬上限与实时取消**：`max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12` 全部硬约束；每次状态切换、模型调用与工具调用前均检查 `cancel_check()`，触发取消后立即终止且不再发起任何后续调用。
3. **可取消 Streamlit 本地界面（[`app.py`](https://github.com/Sj295/local-study-agent/blob/v0.2/app.py)）**：
   - 工作台支持在对照组 B（多步 Agent）与对照组 A（普通 RAG）间切换，后台线程运行 Agent 并配合 `threading.Event` 实现真实“取消当前任务”按钮；界面不展示或依赖私有推理链（`think=false`），仅展示明确状态名、工具执行表、校验结论、可定位原文片段与 Markdown 下载按钮。

### 4.1 离线自动化测试（43/43 通过）

执行 `uv run pytest -v` 全部 **43/43 通过**（耗时约 1.2 s，纯离线无需密钥），在 PR1 原有 17 项测试基础上新增 26 项 PR2 边界测试（`tests/test_tools_and_export.py`、`tests/test_agent_state_machine.py`、`tests/test_benchmarks.py`）：
- 非白名单工具拦截与 `search_documents`/`read_chunks` 非法参数（空查询、`top_k=0/25/True/"5"`、多余字段）拒绝；
- 8 类路径越界 payload（`../`、绝对路径、`~/`、子目录、反斜杠、空字节等）全部拦截且原始语料文件字节未变；
- 不存在 `chunk_id` 识别、虚假引用与题量不符触发有界修复（成功修复 + 修复耗尽明确失败防死循环）；
- 瞬时故障重试 1 次恢复、连续 2 次故障重试耗尽返回 `failed`（不误报 `insufficient_evidence`）；
- `EvidenceDecisionPayload(decision="search_more")` 驱动二次检索、`max_steps` 与 `max_model_calls` 硬上限、`cancel_check` 立即阻断后续调用、SQLite 步骤持久化与 60 题冻结测试集 SHA-256 锁定检查。

---

## 5. PR2 开发期问题排查与迭代修复记录

在开发集与本地实机测试中，我们发现并修复了 3 个真实的工程缺陷：

1. **SQLite `INSERT OR REPLACE` 触发级联删除步骤记录**：单元测试检验 `store.list_steps(task_id)` 时发现步骤数意外为 0。根因在于 `steps.task_id` 定义了 `ON DELETE CASCADE`，而 `save_task()` 在更新任务状态时使用了 `INSERT OR REPLACE`，SQLite 会先删除旧 `tasks` 行并级联清空子表 `steps`。将其改为 `INSERT ... ON CONFLICT(task_id) DO UPDATE` 后彻底解决。
2. **`AgentPlan` 字段冗余触发 `done_reason=length` 截断**：首次实机运行 `scripts/demo_pr2.py` 时，4 个多步任务全部在规划阶段因 `AgentPlanStep` 每步重复输出 `query`/`top_k` 且规划上限仅 `num_predict=420` 导致 JSON 未闭合截断。将 `AgentPlanStep` 精简为 `step_index`/`tool_name`/`action` 三字段、限定 3–5 步并调高规划 `num_predict=768` 后，4/4 演示任务全部一次解析成功。
3. **证据审查阶段不均衡预览引发 3 例误拒答（27/30 → 29/30）**：在 30 题开发集首轮运行对照组 B 时，程序严格约束通过率为 `27/30`，失败的 3 题（`dev_11`、`dev_21`、`dev_23`）均为 `checking_evidence` 误判 `insufficient_evidence`（尽管当时检索文档召回已达 67%–100%）。根因有二：(a) 审查阶段此前按全局分数截断 `ranked_now[:8]`，将 `dev_11` 子查询 1/2 召回的 `RoPE/RMSNorm/SwiGLU/GQA` 片段挤出预览列表；(b) 审查提示词未明确区分“资料不足”与“基于已有知识点归纳生成复习计划/自测任务”。改为调用 `_select_balanced_chunks` 均衡预览并在提示词中明确综合生成类任务规则后，**全量干净重跑全部 30 题开发集**，严格约束通过率提升至 **29/30 (96.7%)**。

---

## 6. 实验结果：本地模型基线（PR1）、A/B 开发集对比与故障恢复（PR2）

全部实验在 Apple M1 Pro（16 GiB，macOS 26.2，Ollama `0.40.16` Metal GPU）上离线完成，固定 `qwen3:8b`（digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`）、`num_ctx=4096`、`temperature=0.0`、`seed=42`、`think=false`、`BAAI/bge-small-zh-v1.5`、`c450_o60`、`top_k=5`，云端 API 调用 0 次。所有表格数值均可由仓库 `reports/` 下原始 JSON 日志重算。

### 6.1 PR1 本地模型 20 题基线与检索参数选择（沿用基线）

- 20 题本地模型探测：`qwen3:8b`（Q4_K_M）结构合法 20/20、程序检查 20/20、热运行中位延迟 4.86 s、模型驻留 4.73 GiB（主模型）；`qwen3:4b` 程序检查 18/20、热运行中位延迟 6.20 s、驻留 2.96 GiB（快速基线）。
- 30 份语料有界检索对照选定 `c450_o60` + `top_k=5`（2,548 块，DocRecall@5 = 81.0%，KwRecall@5 = 92.0%，可答 vs 拒答 Top-1 均值差 0.163）。

### 6.2 对照组 A（普通 RAG）vs 对照组 B（纯本地多步 Agent）开发集对比（30 题）

> 说明：A 与 B 属于不同执行结构（单次检索生成 vs 多步规划/工具/校验状态机），以下同时报告质量指标与额外规划/审查带来的模型调用、token 与延迟代价。**基础程序检查**沿用 PR1 规则；**严格结构约束检查**在两者原始 JSON 输出上以完全相同规则额外核验题量（`expected_count`）、题干/答案/解析完备性、计划天数（`days`）与最少来源数（`min_sources`）。两者均不替代 PR5 人工盲评。原始对比日志见 [`reports/eval_dev_ab_comparison.json`](https://github.com/Sj295/local-study-agent/blob/v0.2/reports/eval_dev_ab_comparison.json)。

| 指标 | 对照组 A（普通 RAG，`v0.1`） | 对照组 B（纯本地 Agent，`v0.2`） | 变化（B vs A） |
| --- | ---: | ---: | ---: |
| 文档级召回（25 可答题，A 为 `@5` / B 为全步累计） | 0.8100 | **0.9333** | **+12.33 pp** |
| 证据关键词召回（25 可答题） | 0.9200 | **0.9667** | **+4.67 pp** |
| 引用有效率（有效 / 总引用） | 100.0% (45/45) | **100.0% (104/104)** | 持平（引用数 2.3×） |
| 拒答准确率（5 道语料外问题） | 100.0% (5/5) | **100.0% (5/5)** | 持平 |
| 基础程序检查通过率（PR1 规则） | 27/30 (90.0%) | **29/30 (96.7%)** | **+6.67 pp** |
| **严格结构约束通过率（统一规则）** | 24/30 (80.0%) | **29/30 (96.7%)** | **+16.67 pp** |
| 工具调用正确率 / 导出成功率 | — / — | **100.0% (170/170)** / **30/30** | 新增闭环能力 |
| 长度截断数（`done_reason=length`） | 0/30 | 0/30 | 0 |
| 总本地模型调用次数（均值/题） | 30（1.00 次/题） | 85（2.83 次/题） | +55 次（2.83×） |
| 累计 Prompt / Completion Tokens | 46,017 / 5,380 | 143,654 / 25,786 | 3.12× / 4.79× |
| 端到端中位耗时 / P95 耗时 | **15.58 s** / 21.25 s | 69.62 s / 87.36 s | +54.04 s（4.47×） |
| 云端 API 调用 / API 费用 | 0 / ¥0.00 | 0 / ¥0.00 | 纯本地离线 |

**按六类任务细分对比（每类 5 题）**：

| 任务类别 | A 文档召回@5 | B 累计文档召回 | A 严格检查 | B 严格检查 | 关键观察 |
| --- | ---: | ---: | ---: | ---: | --- |
| `factual_qa`（事实问答） | 1.0000 | 1.0000 | 5/5 | 5/5 | 单文档事实问答两者均稳定通过 |
| `cross_doc_compare`（跨文档比较） | 0.8000 | **0.9000** | 5/5 | 5/5 | `dev_06` 多讲义召回由 0.50 提至 1.00 |
| `review_outline`（复习提纲） | 0.8000 | **1.0000** | 5/5 | 5/5 | `dev_11` 现代 Transformer 召回由 0.00 提至 1.00 |
| `quiz_generation`（练习题生成） | 0.9000 | **1.0000** | **0/5** | **5/5** | A 全部退化为摘要缺答案/解析；B 专用 Schema 全部合规 |
| `constrained_plan`（带约束复习计划） | 0.5500 | **0.7667** | 4/5 | 4/5 | 多子查询使召回 +21.7 pp；B 唯一失误为 `dev_23` 意图误判 |
| `refusal_or_recovery`（资料不足拒答） | — | — | 5/5 | 5/5 | B 在审查阶段即识别无关语料，省去生成调用（仅 2 次调用） |

### 6.3 5 例工具故障注入与边界恢复专项验证（5/5 通过）

运行 `uv run python scripts/eval.py --config configs/eval.yaml --group fault`（日志见 [`reports/fault_recovery_verification.json`](https://github.com/Sj295/local-study-agent/blob/v0.2/reports/fault_recovery_verification.json)）：

| 编号 | 注入规则 | 期望状态 | 实际状态 | 重试次数 | 耗时 | 判定 |
| --- | --- | --- | --- | ---: | ---: | --- |
| `fault_01_transient_search_timeout` | `search_documents` 首次 `transient_timeout` | `completed` | `completed` | 1 | 45.88 s | 通过（自动恢复并导出） |
| `fault_02_transient_read_io` | `read_chunks` 首次 `transient_io_error` | `completed` | `completed` | 1 | 52.95 s | 通过（恢复完成 2 道练习题） |
| `fault_03_exhausted_search_timeout` | `search_documents` 连续 2 次超时（超上限 1） | `failed` | `failed` | 1 | 12.32 s | 通过（未误报资料不足） |
| `fault_04_permanent_tool_error` | `search_documents` 不可重试 `permanent_error` | `failed` | `failed` | 0 | 12.16 s | 通过（零重试立即终止） |
| `fault_05_refusal_after_search_recovery` | 语料外拒答题 + `search_documents` 首次超时 | `insufficient_evidence` | `insufficient_evidence` | 1 | 29.27 s | 通过（先恢复工具再正确拒答） |

### 6.4 一键多步演示与真实有界修复案例（`scripts/demo_pr2.py`）

在 `data/sample/`（6 份跨格式样例）上运行 `uv run python scripts/demo_pr2.py`（记录见 [`reports/demo_pr2_transcript.json`](https://github.com/Sj295/local-study-agent/blob/v0.2/reports/demo_pr2_transcript.json)），4/4 场景全部离线完成并导出 Markdown：
- **演示 1（跨文档比较，3 份注意力讲义）**：触发了真实校验修复闭环——`Step 5 [validate_result]` 检出仅引用了 1 份文档（`hello_ch03_llm_basics`），未满足 `min_sources=2` 约束 → 状态机自动进入 `repairing` → 经 1 次有界修复后 `Step 6 [validate_result]` 通过（6 条有效引用覆盖 2 份文档，0 条无效引用），导出 `7,318` 字节 Markdown；
- **演示 2（智能体三种范式复习提纲）**：自动拆分为 `ReAct`、`Plan-and-Solve`、`Reflection` 3 个子查询，7 条有效引用，导出 `7,768` 字节；
- **演示 3（3 道注意力机制练习题）**：6 步完成，3 条有效引用覆盖 2 份文档，导出 `4,657` 字节；
- **演示 4（RAG 流程 + `search_documents` 首次瞬时超时）**：`Step 1` 自动重试 1 次恢复，4 条有效引用，导出 `4,490` 字节。

### 6.5 本地界面演示截图（Streamlit `app.py`）

以下截图实采自本地运行中的 Streamlit 工作台（`http://127.0.0.1:8501`，完全本地模式 `qwen3:8b`，云端调用 `0` 次，勾选“演练故障恢复”并运行 3 道注意力练习题任务 `task_7c733c5f6ea5`）：

1. **运行中实时状态与“取消当前任务”按钮（后台线程 + `threading.Event`）**：

   ![运行中状态与取消按钮](https://raw.githubusercontent.com/Sj295/local-study-agent/v0.2/reports/screenshots/pr2_ui_running.png)

2. **任务完成后的状态机轨迹、6 步受限工具执行表（含 Step 1 瞬时故障重试恢复）与程序校验通过提示**：

   ![状态机轨迹与工具步骤](https://raw.githubusercontent.com/Sj295/local-study-agent/v0.2/reports/screenshots/pr2_ui_workbench_steps.png)

3. **安全导出至 `runs/exports/` 的 Markdown 下载按钮与可定位原文引用证据卡片**：

   ![安全导出与可定位引用](https://raw.githubusercontent.com/Sj295/local-study-agent/v0.2/reports/screenshots/pr2_ui_workbench_export_citations.png)

4. **实验与调用记录页：SQLite 持久化任务轨迹、步骤明细与零云端费用统计**：

   ![SQLite持久化调用记录](https://raw.githubusercontent.com/Sj295/local-study-agent/v0.2/reports/screenshots/pr2_ui_logs.png)

---

## 7. 诚实限制、人工抽查发现与对 PR3/PR4 的启发

对对照组 B 逐样本输出进行人工抽查，发现 4 项真实局限（均完整保留，不作掩饰）：

1. **意图识别关键词优先级冲突（`dev_23_plan_2day_agent`，开发集唯一失败样本）**：该题指令为“制定一份 2 天学习计划……每天写明复习目标和自测题方向”，由于规则匹配中 `自测题` 优先于 `学习计划`，导致任务被误归类为 `quiz_generation` 而输出了两道题而非两天计划。尽管程序严格检查正确拦截了该失误，但仍暴露出基于简单关键词优先级的脆弱性（将在 PR3/PR4 迭代中将显式天数/计划约束置于出题词之前）。
2. **有效引用 ID 仍可能出现细粒度语义偏差（实证呼应 PR4）**：人工核查演示 3（`task_7c733c5f6ea5` 第 2 题）发现，模型正确引用了 `happy_ch02_transformer__c0017`（位于 `2.1.4 自注意力` 小节），但该段落前两句先回顾了经典跨序列注意力（“Q 来自一个序列，K 与 V 来自另一个序列”）再引出自注意力，小模型直接将前句当作“自注意力中 Q/K/V 的来源”写入答案。此类错误无法被 `validate_result` 的 ID 存在性检查捕获，直接印证了 **PR4 引入 `check_support` 引用支持性校验器**的必要性。
3. **JSON 转义影响 LaTeX 公式展示（`dev_11`）**：在 JSON Schema 模式下，本地 8B 模型偶发输出未双转义的 `\bar`、`\text`，被 JSON 解析为控制字符，后续需在生成提示中要求避免原始反斜杠或用纯文本公式表达。
4. **多步编排的本地延迟与计算代价**：在 M1 Pro 上，Group B 中位延迟由 Group A 的 `15.58 s` 升至 `69.62 s`（约 4.5 倍），Prompt/Completion Token 分别增加至 3.12 倍与 4.79 倍。这定量说明“纯本地多步 Agent 虽大幅提升召回与结构遵从，但在 8B 量化模型上存在显著耗时与偶发语义失误”，为 PR3 研究“受预算约束的按需云端升级”提供了清晰基线。

---

## 8. 复现命令与后续阶段计划

完整复现步骤见 [`docs/REPRODUCIBILITY.md`](https://github.com/Sj295/local-study-agent/blob/v0.2/docs/REPRODUCIBILITY.md)，核心离线复现命令如下：

```bash
uv sync --frozen
./scripts/start_local_model.sh
uv run python scripts/doctor.py
uv run python scripts/ingest.py --input data/sample
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/demo_pr2.py
uv run streamlit run app.py
uv run pytest
uv run python scripts/eval.py --config configs/eval.yaml --group fault
uv run python scripts/eval.py --config configs/eval.yaml --group b
```

### 后续阶段计划（计划）

- **PR3（`v0.3`，计划）**：接入单一云端兼容 API 适配器、记录价格表日期、实现不可绕过预算账本与路由 v1（结构/工具/校验修复仍失败时升级），支持 `local`/`hybrid`/`cloud` 三模式（对照组 C/D），完成开发集小规模冒烟对比与模拟超时/预算耗尽测试。
- **PR4（`v0.4`，计划）**：开展开发集错误分类，实现 `check_support` 引用支持性校验器并完成 ~100 条人工标注 precision/recall 评估，升级路由 v2（语义不支持 + 低置信检索），修复 `dev_23` 意图优先级等开发集问题并冻结正式实验配置与配置哈希。
- **PR5（`v0.5`，计划）**：在本次已冻结的 60 题测试集（SHA-256 `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`）上运行 A/B/C/D 主实验与三项消融（去修复 / 云端预算 0-1-2 / 路由 v1 vs v2），完成人工盲评与 ≥5 个代表性失败案例分析。
- **PR6（`v1.0`，计划）**：功能冻结、全新虚拟环境复现验证、录制 3–5 分钟完整操作 Demo 视频，定稿最终课程报告并提交最终 PR。

---

## 9. 参考资料

1. 课程仓库 2026 总要求与方向 08 说明：`CAI-testbooks/LLM-Course/LLM-Course-Assignments-2026`
2. Datawhale 开源课程教程（CC BY-NC-SA 4.0）：`datawhalechina/happy-llm`、`datawhalechina/all-in-rag`、`datawhalechina/hello-agents`
3. 中文开源教材（CC BY-NC-SA 4.0）：`ZiwayZhao/LLM-Fundamentals-zh`
4. 本地推理与嵌入模型：Ollama（`qwen3:8b`、`qwen3:4b`）、`BAAI/bge-small-zh-v1.5`
