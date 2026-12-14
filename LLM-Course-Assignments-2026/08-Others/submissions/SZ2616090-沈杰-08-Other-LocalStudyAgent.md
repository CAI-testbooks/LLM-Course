# 面向课程资料的本地优先智能体——基于小模型与云端协同的学习任务助手

- **提交人**：SZ2616090 沈杰
- **小组成员**：SZ2616090 沈杰、SZ2616089 韩越、SZ2616153 刘明浩
- **提交方向**：08-Other（自由选题 · 关键词 `LocalStudyAgent`）
- **报告性质**：**阶段报告（PR 3/6 · 阶段 3：预算约束云端协同、路由 v1 与对照组 C/D）**
- **日期**：2026-12-14（实机实验与价格表基线日期：2026-12-08）
- **独立代码仓库**：[https://github.com/Sj295/local-study-agent](https://github.com/Sj295/local-study-agent)
- **累计版本记录**：PR1 [`v0.1`](https://github.com/Sj295/local-study-agent/tree/v0.1)（commit [`9d622ec`](https://github.com/Sj295/local-study-agent/commit/9d622ecbc3a0d1a482b3c276c4326bcdd692f314)）→ PR2 [`v0.2`](https://github.com/Sj295/local-study-agent/tree/v0.2)（commit [`e9d3f9a`](https://github.com/Sj295/local-study-agent/commit/e9d3f9a6559dad332108157967f15b2fcbe5a726)）→ PR3 [`v0.3`](https://github.com/Sj295/local-study-agent/tree/v0.3)（commit [`cca878d`](https://github.com/Sj295/local-study-agent/commit/cca878d63bf6771abb0a5cfd00944c7cfed26890)）

> **阶段边界声明**：本阶段（PR3 / `v0.3`）在 PR1 普通 RAG（对照组 A）与 PR2 纯本地多步 Agent（对照组 B）基础上，接入单一 OpenAI 兼容云端模型适配器（阿里云百炼 `deepseek-v4.1-flash-1017`，固定价格表日期 `2026-12-08`），实现不可绕过的预算账本（`BudgetLedger` / `ExperimentBudgetLedger`）、可观察事件驱动的 **路由 v1（T1/T2/T3）**，以及 `local` / `hybrid` / `cloud` 三种 Agent 模式（完整覆盖对照组 B/C/D）。**默认配置保持完全离线（`cloud_model.enabled=false`，无 API 密钥即可运行全部核心离线功能与 57 项单元测试）**。本阶段尚未实现引用支持性校验器 `check_support` 与路由 v2，也尚未冻结最终实验配置（均规划在 PR4）；PR2 已冻结的 60 题测试集本阶段未触碰（SHA-256 保持锁定）。文中严格区分“程序严格约束检查”与 PR5“人工盲评端到端成功率 / 引用支持率”，保留全部真实负结果与局限分析。

---

## 1. 摘要

本项目面向单用户中文课程资料学习场景，研究“本地小模型 + 可追溯 RAG + 受限工具与有界修复 + 预算约束云端协同”的工程与实验权衡。核心研究问题为：在相同资料、任务与工具条件下，受预算约束的云端升级机制能否提升本地小模型 Agent 的任务成功率，以及提升质量需要多少 API 调用、费用与等待时间。

- **阶段 1（PR1 / `v0.1`，已完成）**：完成 Python 3.12 + `uv.lock` 工程骨架、30 份开放许可中文大模型课程语料（含 PDF 乱码与扫描件防护）、20 题本地模型基线探测（确定 `qwen3:8b` Q4_K_M 为主模型、`qwen3:4b` 为快速基线）、有界分块/top-k 对照及对照组 A（普通 RAG）30 题开发集基线。
- **阶段 2（PR2 / `v0.2`，已完成）**：完成显式状态机与四类白名单受限工具（对照组 B）、专用结构化输出 Schema 与安全 Markdown 导出、可取消 Streamlit 界面、30 题开发集 A/B 严格同题对比（严格约束通过率 `29/30` vs `24/30`）、5 例工具故障恢复专项验证（`5/5`），以及 60 题冻结测试集（SHA-256 `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`）。
- **阶段 3（PR3 / `v0.3`，本次交付）**：
  1. **单一云端兼容 API 适配器与价格表**：接入阿里云百炼 OpenAI 兼容接口（固定模型快照 `deepseek-v4.1-flash-1017`、`enable_thinking=false`、`response_format={"type": "json_object"}`、`temperature=0.0`、`seed=42`），记录 `2026-12-08` 忙时保守标准单价（输入 ¥2.00 / 百万 tokens，输出 ¥8.00 / 百万 tokens），严格禁用明文密钥日志输出。
  2. **不可绕过预算账本与路由 v1**：实现 `BudgetLedger`（单任务默认上限 2 次云端调用、¥0.50）与 `ExperimentBudgetLedger`（实验总上限 ¥50.00），在任何网络请求发起前完成最坏费用预留、响应后按实际用量结算、超时按保守预留费用入账且绝不盲目重试；实现基于三类可观察事件的路由 v1（`v1_T1_structured_output_invalid`、`v1_T2_tool_call_or_arg_failed`、`v1_T3_validation_failed`），本地有界修复仍失败时仅上传当前步骤必要片段（最多 6 个分块），云端输出同样接受 `validate_result` 校验；资料不足与工具运行期故障绝不升级云端编造。
  3. **三模式统一编排与界面透明化**：`LocalStudyAgent` 与 CLI/Streamlit 界面统一支持 `local`（默认离线 · 对照组 B）、`hybrid`（路由 v1 · 对照组 C）与 `cloud`（云端参照 · 对照组 D）；界面显式提示将上传的必要资料范围、单任务/实验预算余额、升级触发编号、实际上传分块 ID 与 SQLite 持久化费用日志；全套离线单元测试扩充至 **57/57 通过（1.63 s）**。
  4. **实机升级验证与 12 题分层开发集 A/B/C/D 同题对比**：
     - 5 例真实“本地 + 云端”升级与预算门控验证达到 **5/5 通过**（总费用 `¥0.014522`），完整复现 T1/T2/T3 三类触发器的“本地失败 → 修复仍失败 → 升级云端 → 校验通过 → 导出”闭环、¥0.00 预算零网络拦截及本地独立完成零云端调用；
     - 在 12 题分层开发集（6 类 × 2 题，严格同题）上：对照组 A 严格通过 `9/12 (75.0%)`；对照组 B `11/12 (91.7%)`（¥0.00，中位 `73.20 s`）；对照组 C `11/12 (91.7%)`（本地独立完成率 `91.7%`，云端升级率 `0.0%`，总费用 `¥0.000000`，中位 `74.32 s`）；对照组 D `11/12 (91.7%)`（云端调用 34 次，总费用 `¥0.196008`，均摊 `¥0.016334`/题，中位耗时 `7.19 s`，较本地 8B 加速约 `10.3×`）。同时诚实揭示两项关键实证发现：**路由 v1 对结构合法但意图错配的 `dev_23` 存在漏检**，且**云端参照 D 在 `dev_11` 因上下文裁剪与更严格忠实度阈值出现过拒答**，直接为 PR4 错误分析与路由 v2 提供了实证切入点。

---

## 2. 选题理由、相关工作对照与三阶段累计进度

### 2.1 课程要求对应

| 课程要求 / 分值 | PR1（`v0.1`）已交付 | PR2（`v0.2`）已交付 | PR3（`v0.3`）本次新增交付 |
| --- | --- | --- | --- |
| 过程性迭代（30 分） | 工程骨架、PDF 乱码防护、代理与必填 Schema 修复 | SQLite 级联修复、`AgentPlan` 压缩、证据预览均衡修复 | 循环导入解耦（独立 `budget.py`）、单向架构维护、升级验证 `doc_scope` 纠偏与全量重跑 |
| 完整性与复现性（20 分） | `uv.lock`、6 份离线样例、`doctor/ingest/ask/eval` | 43 项离线单测、`demo_pr2.py`、架构与复现文档 | 57 项离线单测（含 `httpx.MockTransport` 模拟超时/500/预算耗尽）、`demo_pr3.py`（支持 `--mock` 与真实 API）、`.env.example` 与价格表日期记录 |
| 技术深度与创新（30 分） | 20 题 4B/8B 基线、分块/top-k 对照、对照组 A | 显式状态机（对照组 B）、受限工具与故障恢复、60 题冻结集 | 不可绕过预算账本（预留/结算/超时保守入账）、路由 v1（T1/T2/T3）、`local`/`hybrid`/`cloud` 统一编排、5 例实机升级验证与 12 题 A/B/C/D 同题对比 |
| 报告质量（15 分） | 阶段 1 报告与普通 RAG 失败分析 | 阶段 2 报告与 A/B 量化代价分析 | 阶段 3 累计报告：路由 v1 成本账本、A/B/C/D 质量—费用—延迟对比、路由 v1 漏检与云端过拒答的诚实负结果分析 |
| Demo 与展示（5 分） | Streamlit 三页面基础界面 | 工作台多步步骤/故障演练/导出/实时取消 4 张截图 | Streamlit 混合协同模式、数据上传边界提示、T3 升级实机轨迹与 SQLite 费用账本 4 张实机截图 |

### 2.2 与 2025 往年项目对照

参考课程仓库 2025 年提交（未复现其实验结果）：医疗 RAG（SX2516078 李威）与金融 RAG（SZ2515029 许晋诚）验证了本地小模型结合 RAG 与引用溯源的基本可行性；数据分析代理（SX2508019 叶思雨）体现了“输入任务 → 工具执行 → 产物导出”闭环；具身智能体（SX2516063 魏文玺）聚焦仿真环境交互。本项目聚焦中文课程资料学习任务，系统构建并测量“普通 RAG（A）→ 纯本地校验修复 Agent（B）→ 预算约束混合协同 Agent（C，含路由 v1/v2 与引用支持性校验）→ 云端参照（D）”的质量、引用支持率、延迟与费用权衡。

---

## 3. 语料数据与 60 题冻结测试集（沿用 PR1/PR2，测试集保持冻结）

| 数据集 / 语料 | 路径 | 规模 | SHA-256 / 固定版本 | 使用规则 |
| --- | --- | --- | --- | --- |
| 课程语料库 | [`data/manifests/corpus_manifest.json`](https://github.com/Sj295/local-study-agent/blob/v0.3/data/manifests/corpus_manifest.json) | 30 份（约 3.33 MB，CC BY-NC-SA 4.0 / CC BY 4.0） | 4 个开源仓库固定 commit + 1 份自编 TXT | 公开可复现，另附 `data/sample/` 6 份离线样例 |
| 开发集（Dev） | [`benchmarks/dev_tasks_30.json`](https://github.com/Sj295/local-study-agent/blob/v0.3/benchmarks/dev_tasks_30.json) | 30 题（6 类 × 5 题） | `177e7f8a587b3f3056ebe7c80b516484b2b31c452e1398e4ec0e5442b9faef3c` | PR1–PR4 调参、错误分析与小规模对比（PR3 固定分层 12 题子集） |
| **冻结测试集（Test）** | [`benchmarks/test_tasks_60.json`](https://github.com/Sj295/local-study-agent/blob/v0.3/benchmarks/test_tasks_60.json) | **60 题**（6 类 × 10 题，含 5 拒答 + 5 故障恢复） | `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03` | **PR2 起冻结并在 `pytest` 锁定，PR3 未运行任何测试集推理，仅 PR5 主实验使用** |

---

## 4. PR3 系统架构：云端适配、不可绕过预算账本与路由 v1

详细架构图与模块边界见 [`docs/ARCHITECTURE.md`](https://github.com/Sj295/local-study-agent/blob/v0.3/docs/ARCHITECTURE.md)。PR3 严格维持 `agent/ → models/ → budget.py → config.py/schemas.py` 单向无环依赖：

### 4.1 固定云端模型配置与价格表（[`configs/default.yaml`](https://github.com/Sj295/local-study-agent/blob/v0.3/configs/default.yaml) / [`models/cloud.py`](https://github.com/Sj295/local-study-agent/blob/v0.3/src/local_study_agent/models/cloud.py)）

| 配置项 | 固定值 | 说明 |
| --- | --- | --- |
| 服务商与协议 | `dashscope-openai-compatible`（`openai-chat-completions-v1`） | 阿里云百炼 OpenAI 兼容模式，仅接入单一服务商 |
| 接口地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 可由 `.env` 中 `CLOUD_API_BASE_URL` 覆盖，绝不硬编码密钥 |
| 固定模型标识 | `deepseek-v4.1-flash-1017` | 绑定具体版本快照，不依赖浮动别名 |
| 推理参数 | `temperature=0.0`、`seed=42`、`enable_thinking=false`、`max_tokens=1500` | 关闭私有思考链（对齐界面不展示 CoT 原则），使用 `response_format={"type": "json_object"}` + 紧凑 Schema 指导 |
| 价格表日期 | `2026-12-08` | 按阿里云百炼忙时保守按量标准价（缓存未命中）：输入 **¥2.00 / 百万 tokens**，输出 **¥8.00 / 百万 tokens**（闲时享 5 折 ¥1.00 / ¥4.00；账本按忙时口径保守计费防低估） |
| 预算硬上限 | 单任务 `2` 次（`hybrid`）/ `10` 次（`cloud`），单任务 `¥0.50`，实验总账本 `¥50.00` | `cloud_model.enabled` 默认 `false`（离线优先）；单次输入硬上限 `6000` tokens；云端最多发送 `6` 个必要分块 |

- **密钥与隐私安全**：`resolve_cloud_api_key()` 仅在运行时读取环境变量 `CLOUD_API_KEY`（或回退 `DASHSCOPE_API_KEY`），永不存入 `AppConfig`、永不出现在 `safe_dict()`、`RunEvent` 或异常报错中（内置 `_sanitize_secret()` 对异常文本做二次脱敏）。

### 4.2 不可绕过预算账本（[`src/local_study_agent/budget.py`](https://github.com/Sj295/local-study-agent/blob/v0.3/src/local_study_agent/budget.py)）

`CloudOpenAIAdapter._post_chat()` 将 `BudgetLedger.reserve()` 置于任何 `httpx` 网络请求与密钥检查之前，确保无法绕过预算控制：

1. **零预算/关闭云端零请求**：当 `cloud_enabled=False`、`max_cloud_calls=0` 或 `max_cost_cny=0.0` 时，在创建 HTTP 客户端前即抛出 `BudgetDenialError`，实际网络请求次数恒为 `0`。
2. **调用前预留 + 调用后结算**：调用前按保守估算输入 token 与 `max_tokens` 计算最坏费用并原子锁定至单任务与实验双层账本（`BudgetLedger` + `ExperimentBudgetLedger`）；收到响应后释放预留并按真实 `usage` token 结算实际费用（若上游省略 `usage` 则按保守预留费用结算）。
3. **超时与故障防护**：发生 `httpx.TimeoutException` 时，保留调用次数计数并将预留的最坏费用直接记为 `timeout_conservative` 入账，且**不自动盲目重试**；发生 HTTP 4xx/5xx 时同样消耗调用额度以防止无限重试；若价格表未知（单价置 `None`），则以调用数与输入 token 硬上限控制并标记 `cost_unknown=True`（预算为 ¥0.00 时依然拦截）。

### 4.3 路由 v1 触发器与三模式状态机（[`agent/router.py`](https://github.com/Sj295/local-study-agent/blob/v0.3/src/local_study_agent/agent/router.py) / [`agent/state_machine.py`](https://github.com/Sj295/local-study-agent/blob/v0.3/src/local_study_agent/agent/state_machine.py)）

状态机新增 `escalating` 显式状态，支持 `local`（对照组 B）、`hybrid`（对照组 C）与 `cloud`（对照组 D）三种执行模式，所有输出均记录明确 `completion_source`（`local_only` / `cloud_escalated` / `cloud_only` / `none`）：

| 触发编号 | 可观察触发条件 | 本地前置步骤 | 云端升级后行为 |
| --- | --- | --- | --- |
| `v1_T1_structured_output_invalid` | 规划或生成阶段本地 JSON 结构化输出解析失败 | 本地先执行最多 1 次有界修复，仍失败后触发 | 仅发送本步最小上下文至云端，返回后继续接受 `validate_plan` / `validate_result` 校验 |
| `v1_T2_tool_call_or_arg_failed` | 规划阶段输出非白名单工具或非法步骤参数 | 本地先执行最多 1 次有界修复，仍失败后触发 | 仅发送任务目标与文档目录（0 个分块正文）至云端规划，后续仍由本地工具执行 |
| `v1_T3_validation_failed` | `validate_result` 检出无效引用 ID、题量/天数不符、来源不足或长度截断 | 本地先执行最多 1 次有界修复并复检，仍不通过后触发 | 仅发送本步选中的最多 6 个必要分块与精确错误清单至云端，云端输出**必须再次通过 `validate_result`**（若仍失败且预算允许，最多再执行 1 次云端修复，总计 ≤ 2 次） |

**严格不升级边界**：(1) 资料不足拒答（`insufficient_evidence`）绝不升级云端补造答案；(2) 工具运行期故障（`FaultInjector` 瞬时超时耗尽或永久错误）绝不升级云端伪造检索结果；(3) `local` 模式即使环境变量存在密钥也绝不触发云端调用。

### 4.4 离线自动化测试（57/57 通过）

执行 `uv run pytest -v` 全部 **57/57 通过（耗时 1.63 s，完全离线、零密钥、零真实网络）**。在 PR1（17 项）与 PR2（26 项）基础上新增 14 项 PR3 专项测试（[`tests/test_budget_and_router.py`](https://github.com/Sj295/local-study-agent/blob/v0.3/tests/test_budget_and_router.py)、[`tests/test_cloud_and_hybrid_agent.py`](https://github.com/Sj295/local-study-agent/blob/v0.3/tests/test_cloud_and_hybrid_agent.py)）：
- 使用 `httpx.MockTransport` 模拟真实 HTTP 协议栈：验证 `enabled=False` / `max_cost_cny=0` / `max_cloud_calls=0` 零网络请求拦截、精确按 `2026-12-08` 价格表结算、`finish_reason=length` 截断检测、`ReadTimeout` 保守费用入账与单次终止、HTTP 500 重试计数、未知价格硬上限与 `cost_unknown=True`、实验总预算跨任务拦截、云端无效 JSON 仍结算已消耗 token、密钥在异常与 `safe_dict()` 中零泄露；
- 端到端状态机验证：T1/T2/T3 三类触发器升级与云端输出再校验、云端连续失败在 `max_cloud_calls=2` 硬停、资料不足与工具故障不升级、最小上传分块数严格小于全库分块数、`local` / `hybrid` / `cloud` 隔离及 `build_abcd_comparison` 确定性重算。

---

## 5. PR3 工程问题排查与迭代修复记录

1. **包初始化引发的循环导入解耦**：初版将 `BudgetLedger` 置于 `agent/budget.py`，而 `models/cloud.py` 导入预算账本时触发 `agent/__init__.py → state_machine.py → models/cloud.py` 循环导入。为严格遵守 `agent/ → models/` 单向依赖不变量，将无上层依赖的预算账本抽离至包根 `src/local_study_agent/budget.py`（并在 `agent/budget.py` 保留兼容重导出），彻底消除循环依赖。
2. **环境密钥安全防护核验**：配置阶段及时拦截了误写入 `.env.example` 的密钥并迁移至受 `.gitignore` 忽略的 `.env`，提交前完成全仓扫描确认 0 密钥泄露。
3. **升级验证用例 `esc_05` 文档范围误写纠偏**：首轮运行 5 例升级验证时前 4 例通过，`esc_05_local_independent_no_cloud`（询问 KV Cache）因脚本 `doc_scope` 遗漏了实际包含 KV Cache 的 `llm_fund_ch06_inference` 导致本地模型诚实拒答（`insufficient_evidence`，0 云端调用）。修正该用例 `doc_scope` 为 `["llm_fund_ch06_inference"]` 后**全量干净重跑 5 例**，最终达到 **5/5 全部通过**。

---

## 6. 实机实验结果与成本账本

全部实验在 Apple M1 Pro（16 GiB，macOS 26.2，Ollama `0.40.16` Metal GPU）上串行执行，本地固定 `qwen3:8b`（digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`）、云端固定阿里云百炼 `deepseek-v4.1-flash-1017`（价格表日期 `2026-12-08`，忙时保守单价 ¥2.00/M 输入、¥8.00/M 输出），统一 `BAAI/bge-small-zh-v1.5`、`c450_o60`、`top_k=5`。`scripts/doctor.py --check-cloud` 连通性探针实测延迟 `611.8 ms`、费用 `¥0.000084`。以下所有数值均可由对应原始 JSON 日志重算。

### 6.1 5 例真实“本地 + 云端”路由 v1 升级与预算门控验证（5/5 通过）

运行 `uv run python scripts/eval.py --config configs/eval.yaml --group escalation`（原始日志：[`reports/pr3_escalation_verification.json`](https://github.com/Sj295/local-study-agent/blob/v0.3/reports/pr3_escalation_verification.json)，累计 3 次云端调用，总费用 `¥0.014522`）：

| 用例编号 | 验证场景 | 实际状态 / 完成来源 | 触发编号 | 本地 / 云端调用 | 上传片段 / 字符 | 实测费用 | 耗时 | 判定 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `esc_01_t3_validation_to_cloud` | 本地及修复注入虚假引用（校验 2 次失败）→ 升级云端出题并再校验 | `completed` / `cloud_escalated` | `v1_T3_validation_failed` | 4 / 1 | 6 块 / 3,580 字 | `¥0.007110` | `33.16 s` | **通过** |
| `esc_02_t1_invalid_json_to_cloud` | 本地及修复 JSON 解析连续失败 → 升级云端生成并再校验 | `completed` / `cloud_escalated` | `v1_T1_structured_output_invalid` | 4 / 1 | 6 块 / 3,605 字 | `¥0.004752` | `31.85 s` | **通过** |
| `esc_03_t2_disallowed_tool_to_cloud` | 本地规划连续输出越权工具 → 升级云端规划，后续本地执行完成 | `completed` / `cloud_escalated` | `v1_T2_tool_call_or_arg_failed` | 4 / 1 | **0 块** / 684 字 | `¥0.002660` | `25.16 s` | **通过** |
| `esc_04_zero_budget_blocks_cloud` | 本地校验失败但任务预算设为 `¥0.00` → 零网络拦截并明确失败 | `failed` / `none` | `v1_T3`（`denied: zero_budget`） | 4 / **0** | 0 块 / 0 字 | `¥0.000000` | `32.43 s` | **通过** |
| `esc_05_local_independent_no_cloud` | 开启 `hybrid` 与预算运行常规课程问答 → 本地独立完成 | `completed` / `local_only` | 无 | 3 / **0** | 0 块 / 0 字 | `¥0.000000` | `47.06 s` | **通过** |

### 6.2 12 题分层开发集 A / B / C / D 严格同题对比

按 [`configs/eval.yaml`](https://github.com/Sj295/local-study-agent/blob/v0.3/configs/eval.yaml) 预定义分层子集 `dev_subset_12_ids`（从 `benchmarks/dev_tasks_30.json` 的 6 类任务中每类固定取 2 题，含已知困难样本 `dev_06`、`dev_11`、`dev_22`、`dev_23`），严格对齐 A/B/C/D 四组原始逐样本记录（日志：[`reports/eval_dev_group_c.json`](https://github.com/Sj295/local-study-agent/blob/v0.3/reports/eval_dev_group_c.json)、[`reports/eval_dev_group_d.json`](https://github.com/Sj295/local-study-agent/blob/v0.3/reports/eval_dev_group_d.json)、[`reports/eval_dev_abcd_comparison.json`](https://github.com/Sj295/local-study-agent/blob/v0.3/reports/eval_dev_abcd_comparison.json)）：

| 指标（12 题严格同题对比） | 对照组 A（普通 RAG） | 对照组 B（纯本地 Agent） | **对照组 C（混合 · 路由 v1）** | 对照组 D（云端参照 Agent） |
| --- | ---: | ---: | ---: | ---: |
| 模型配置 | `qwen3:8b` | `qwen3:8b` | `qwen3:8b` + `deepseek-v4.1-flash-1017` | `deepseek-v4.1-flash-1017` |
| 文档级召回（10 可答题） | 0.6750 (`@5`) | **0.9500**（累计） | **0.9500**（累计） | 0.8750（累计） |
| 引用有效率（有效 / 总引用） | 100.0% (19/19) | 100.0% (42/42) | 100.0% (42/42) | 100.0% (48/48) |
| 拒答准确率（2 道语料外题） | 100.0% (2/2) | 100.0% (2/2) | 100.0% (2/2) | 100.0% (2/2) |
| 工具调用正确率 / 导出数 | — / — | 100.0% (68/68) / 12 | 100.0% (68/68) / 12 | 100.0% (62/62) / 12 |
| 基础程序检查通过率 | 11/12 (91.7%) | 11/12 (91.7%) | 11/12 (91.7%) | 11/12 (91.7%) |
| **严格结构约束通过率** | 9/12 (75.0%) | **11/12 (91.7%)** | **11/12 (91.7%)** | **11/12 (91.7%)** |
| **本地独立完成率**（0 云端且通过） | 9/12 (75.0%) | 11/12 (91.7%) | **11/12 (91.7%)** | 0/12 (0.0%) |
| **云端升级率**（≥1 次云端） | 0.0% (0/12) | 0.0% (0/12) | **0.0% (0/12)** | 100.0% (12/12) |
| 模型调用次数（本地 / 云端） | 12 / 0 | 34 / 0 | **34 / 0** | 0 / 34 |
| 累计 Token（本地 P/C · 云端 P/C） | 18,761 / 2,284 · 0 / 0 | 56,895 / 10,866 · 0 / 0 | 56,895 / 10,866 · 0 / 0 | 0 / 0 · 57,104 / 10,225 |
| 端到端中位耗时 / P95 耗时 | 17.38 s / 21.12 s | 73.20 s / 88.89 s | 74.32 s / 87.80 s | **7.19 s / 9.21 s** |
| **总 API 费用 / 均摊每题 / 每通过题** | ¥0.00 / ¥0.00 / ¥0.00 | ¥0.00 / ¥0.00 / ¥0.00 | **¥0.000000 / ¥0.00 / ¥0.00** | ¥0.196008 / ¥0.016334 / ¥0.017819 |

**按六类任务细分对比（每类 2 题）**：

| 任务类别 | A 严格 | B 严格 | C 严格（云端调用/费用） | D 严格（云端调用/费用） | 关键观察 |
| --- | ---: | ---: | --- | --- | --- |
| `factual_qa` | 2/2 | 2/2 | 2/2（0 次 / ¥0.00） | 2/2（6 次 / ¥0.0310） | 四组全部稳定通过 |
| `cross_doc_compare` | 2/2 | 2/2 | 2/2（0 次 / ¥0.00） | 2/2（6 次 / ¥0.0356） | 多步检索均满足跨文档要求 |
| `review_outline` | 2/2 | 2/2 | **2/2**（0 次 / ¥0.00） | **1/2**（6 次 / ¥0.0386） | D 在 `dev_11` 因上下文缺 GQA 细节诚实拒答 |
| `quiz_generation` | **0/2** | 2/2 | 2/2（0 次 / ¥0.00） | 2/2（6 次 / ¥0.0351） | 多步专用 Schema 彻底解决普通 RAG 出题退化 |
| `constrained_plan` | 1/2 | 1/2 | 1/2（0 次 / ¥0.00） | **2/2**（6 次 / ¥0.0402） | 见第 7 节对 `dev_23` 程序检查假阳性的诚实剖析 |
| `refusal_or_recovery` | 2/2 | 2/2 | 2/2（0 次 / ¥0.00） | 2/2（4 次 / ¥0.0156） | 拒答题在证据审查阶段提前结束，省去生成调用 |

### 6.3 真实 API 演示脚本与 Streamlit 界面实机截图

1. **CLI 演示脚本（`scripts/demo_pr3.py`，真实本地 + 百炼 API，[`reports/demo_pr3_transcript.json`](https://github.com/Sj295/local-study-agent/blob/v0.3/reports/demo_pr3_transcript.json)）**：4 组场景全部通过——本地独立完成（`¥0.00`）、T3 校验失败升级云端并导出（`¥0.006920`，上传 6 块 / 3,650 字）、¥0.00 预算零网络拦截（`¥0.00`）、以及模拟 `ReadTimeout` 触发保守预留费用入账（`¥0.018458`，仅 1 次调用即明确终止，不死循环重试）。
2. **Streamlit PR3 实机截图（任务 `task_4fafb4351ad0`，`hybrid` 模式 + 演练 T3 升级，本地 4 次 + 云端 `deepseek-v4.1-flash-1017` 1 次，总耗时 `38.67 s`，费用 `¥0.006338`）**：

   - **界面 1：侧边栏协同模式（默认 `local`）切换至 `hybrid` 后的数据上传边界与预算余额显式提示**：

     ![PR3 混合模式数据上传范围与预算提示](https://raw.githubusercontent.com/Sj295/local-study-agent/v0.3/reports/screenshots/pr3_ui_hybrid_scope.png)

   - **界面 2：T3 升级实机闭环——状态机轨迹、路由 v1 升级审计表、实际上传 6 个分块 ID 与 8/8 工具步骤**：

     ![PR3 路由 v1 升级轨迹与校验通过](https://raw.githubusercontent.com/Sj295/local-study-agent/v0.3/reports/screenshots/pr3_ui_escalation_result.png)

   - **界面 3：实验与调用记录页——SQLite 持久化云端调用次数、升级次数、累计费用与“本地独立 vs 云端升级”任务分辨**：

     ![PR3 费用与调用记录汇总](https://raw.githubusercontent.com/Sj295/local-study-agent/v0.3/reports/screenshots/pr3_ui_cost_logs.png)

   - **界面 4：SQLite 运行事件明细表（完整记录 `router_v1_escalate`、`agent_cloud_escalate_validating_result`、Token 与单步费用）**：

     ![PR3 运行事件与费用账本明细](https://raw.githubusercontent.com/Sj295/local-study-agent/v0.3/reports/screenshots/pr3_ui_cost_events.png)

---

## 7. 诚实分析：为什么 12 题自然对比中路由 v1 未触发升级（直接驱动 PR4）

按照研究规范，本阶段完整保留并深入剖析对比实验中的真实局限与非预期发现：

1. **路由 v1 漏检结构合法但语义/意图偏离的失败（`dev_23_plan_2day_agent`）**：
   - 在 12 题自然开发集上，对照组 C 的云端升级率为 **0.0%**，与对照组 B 同样在 `dev_23` 上失败（`11/12`）。根因在于 `infer_task_requirements()` 将“2 天学习计划……写明自测题方向”误归类为 `quiz_generation`，`qwen3:8b` 随后严格按 `QuizGenerationPayload` 输出了语法完全合法、引用全部存在的 2 道题，`validate_result` 放行通过，因此**仅依赖结构/工具/校验失败（T1/T2/T3）的路由 v1 完全无法察觉此类错误**。
   - **同时曝光程序检查假阳性**：对照组 D 同样受限于该规则误分类，但 `deepseek-v4.1-flash-1017` 在两道题的题干里主动加入了“第1天复习目标自测 / 第2天复习目标自测”，恰好命中了严格检查对 `第1天`/`第2天` 的文本启发式规则（程序判定通过），但按人工标准其输出仍是练习题而非每日计划。这直接印证了**程序检查不能替代人工盲评**。
2. **云端参照 D 并非自动全胜（`dev_11_outline_transformer_modern` 过拒答与上下文裁剪权衡）**：
   - 在 `dev_11` 上，对照组 D 反而低于对照组 B/C（`insufficient_evidence`），经逐样本核查发现两个真实机制：(a) 为减少云端上传量，配置 `max_context_chunks_to_cloud=6`（低于本地的 `8` 块），恰将概述 `RoPE/RMSNorm/SwiGLU/GQA` 的 `course_study_guide_llm_core` 截出；(b) 云端大模型在缺少 GQA 片段时采取了更严格的忠实度拒绝策略，而本地 `qwen3:8b` 则在证据较薄处倾向结合参数化记忆补全提纲。这既验证了方案中“**云端参照不预设为最佳结果**”的假设，也为 PR4 引入 **`check_support` 引用支持性校验器**与排查小模型“引用有效但原文不支持”提供了直接动机。
3. **清晰的质量—费用—延迟三维权衡**：
   - 对照组 C（本地优先混合）在本子集上以 **¥0.00 费用与 0 字节外传**复现了 `11/12` 的程序通过率，证明“本地能做就本地做”可省去绝大部分常规 API 费用并保护资料隐私；
   - 对照组 D（纯云端）以每题约 `¥0.0163`（每通过题 `¥0.0178`）的较低成本，换取了中位耗时从 `74.32 s` 降至 `7.19 s`（**约 10.3× 提速**）。
   - 后续 PR4 将通过开发集全量 30 题错误分类修复 `dev_23` 意图优先级、引入 `check_support` 引用支持性校验与路由 v2（语义不支持 + 低置信检索触发），并冻结全部正式配置，在 PR5 的 60 题冻结测试集上检验路由 v1/v2 的真实边际增益。

---

## 8. 复现命令与后续阶段计划

完整复现指南见 [`docs/REPRODUCIBILITY.md`](https://github.com/Sj295/local-study-agent/blob/v0.3/docs/REPRODUCIBILITY.md)：

```bash
# 离线核心复现（无需任何 API 密钥）
uv sync --frozen
./scripts/start_local_model.sh
uv run python scripts/doctor.py
uv run python scripts/ingest.py --input data/sample
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/demo_pr3.py --mock
uv run pytest

# 启用阿里云百炼 .env 后复现 PR3 云端探针、升级验证与 12 题 A/B/C/D 对比
uv run python scripts/doctor.py --check-cloud
uv run python scripts/demo_pr3.py
uv run python scripts/eval.py --config configs/eval.yaml --group escalation
uv run python scripts/eval.py --config configs/eval.yaml --group cd
uv run streamlit run app.py
```

### 后续阶段计划（计划）

- **PR4（`v0.4`，计划）**：对 30 题开发集开展系统错误分类并修复 `dev_23` 意图优先级；实现 `check_support` 引用支持性校验器并完成约 100 条人工标注“断言—引用”对 precision/recall 评估；实现路由 v2（语义不支持 + 低置信检索触发）并在开发集对比 B / C-v1 / C-v2；冻结正式实验配置与配置哈希。
- **PR5（`v0.5`，计划）**：在 PR2 已冻结的 60 题测试集（SHA-256 `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`）上执行 A/B/C/D 主实验与三项消融（去修复 / 云端预算 0-1-2 / 路由 v1 vs v2），开展人工盲评与 ≥5 个代表性失败案例分析。
- **PR6（`v1.0`，计划）**：功能冻结、全新虚拟环境复现验证、录制 3–5 分钟完整 Demo 视频、定稿最终课程报告并提交最终 PR。

---

## 9. 参考资料

1. 课程仓库 2026 总要求与方向 08 说明：`CAI-testbooks/LLM-Course/LLM-Course-Assignments-2026`
2. Datawhale 开源课程教程（CC BY-NC-SA 4.0）：`datawhalechina/happy-llm`、`datawhalechina/all-in-rag`、`datawhalechina/hello-agents`
3. 中文开源教材（CC BY-NC-SA 4.0）：`ZiwayZhao/LLM-Fundamentals-zh`
4. 本地推理与嵌入模型：Ollama（`qwen3:8b`、`qwen3:4b`）、`BAAI/bge-small-zh-v1.5`
5. 云端协同模型与兼容接口：阿里云百炼 DashScope OpenAI 兼容模式（`deepseek-v4.1-flash-1017`）
