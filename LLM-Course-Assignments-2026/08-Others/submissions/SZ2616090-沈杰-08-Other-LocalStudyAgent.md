# 面向课程资料的本地优先智能体——基于小模型与云端协同的学习任务助手

- **提交人**：SZ2616090 沈杰
- **小组成员**：SZ2616090 沈杰、SZ2616089 韩越、SZ2616153 刘明浩
- **提交方向**：08-Other（自由选题 · 关键词 `LocalStudyAgent`）
- **报告性质**：**最终实验报告（PR 6/6 · 阶段 6：复现验证、最终定稿与课程提交 · `v1.0`）**
- **日期**：2026-12-20
- **独立公开代码仓库**：[https://github.com/Sj295/local-study-agent](https://github.com/Sj295/local-study-agent)
- **六阶段完整版本记录**：PR1 [`v0.1`](https://github.com/Sj295/local-study-agent/tree/v0.1)（`9d622ec`）→ PR2 [`v0.2`](https://github.com/Sj295/local-study-agent/tree/v0.2)（`e9d3f9a`）→ PR3 [`v0.3`](https://github.com/Sj295/local-study-agent/tree/v0.3)（`cca878d`）→ PR4 [`v0.4`](https://github.com/Sj295/local-study-agent/tree/v0.4)（`dcefad4`）→ PR5 [`v0.5`](https://github.com/Sj295/local-study-agent/tree/v0.5)（`582c1ad`）→ PR6 [`v1.0`](https://github.com/Sj295/local-study-agent/tree/v1.0)（commit [`123b775`](https://github.com/Sj295/local-study-agent/commit/123b7750b2d94e6fa374e910e365044d25d6eaa6)，最终发布）
- **排版 PDF 副本**：[`SZ2616090-沈杰-08-Other-LocalStudyAgent.pdf`](https://github.com/Sj295/local-study-agent/blob/v1.0/reports/SZ2616090-%E6%B2%88%E6%9D%B0-08-Other-LocalStudyAgent.pdf)（17 页 A4 精排版，内嵌全部 4 张图表与 6 张 Demo 截图）
- **选题报名 Issue**：`CAI-testbooks/LLM-Course#132`

> **研究严谨性与复现声明**：本项目全部 60 题冻结测试集主实验、三项消融实验与 20 题第 2 遍重复稳定性测试均严格锁定 PR4 冻结配置（[`configs/frozen_pr5.yaml`](https://github.com/Sj295/local-study-agent/blob/v1.0/configs/frozen_pr5.yaml)，总配置 SHA-256 `292b182f19715a4a5d267e645f4633170043a81ce8963c5345ffff4309f42049`，Prompt 模板包 SHA-256 `e5c4c79de1c0b2578ea5d7dee0fbea77ddffa9aa049b694bdc9649314ef36900`）与 PR2 冻结的 60 题未见测试集（[`benchmarks/test_tasks_60.json`](https://github.com/Sj295/local-study-agent/blob/v1.0/benchmarks/test_tasks_60.json)，SHA-256 `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`），全程零调参、零改 Prompt。PR6 保持核心功能严格冻结，仅修复在零 `.env` 隔离干净虚拟环境复现时暴露的 `freeze.py` 验签环境变量耦合缺陷（未改动任何模型、Prompt、检索、路由或实验配置）。全文严格区分“程序严格约束通过率”与“人工盲评端到端成功率”，严格区分“引用有效率（ID 可解析）”与“人工引用支持率（原文实质支撑断言）”，所有表格数据均可由仓库公开的逐样本原始 JSON 日志离线零密钥确定性重算。

---

## 1. 摘要

随着开源量化小模型在消费级笔记本电脑上逐步可用，如何在有限算力（如 16 GiB 统一内存 MacBook Pro）上构建兼具**数据隐私、低成本、可追溯引用与高任务完成度**的个人学习助手成为极具工程价值的实际问题。本项目设计并实现了一套**本地优先、受限工具驱动、带引用支持性校验与不可绕过预算账本**的课程资料学习智能体 **LocalStudyAgent**，围绕单一核心研究问题开展全流程工程实现与严格对照实验：

> **核心研究问题**：在相同课程资料、任务定义与受限工具条件下，受预算约束的云端升级机制能否提高本地小模型 Agent 的端到端任务成功率？提高质量需要付出多少 API 调用次数、费用与等待时间？

我们在 30 份明确开放许可的中文大模型课程语料（PDF / Markdown / TXT，2,548 个分块）与 60 题冻结未见测试集（6 类学习任务各 10 题，含 5 题资料外拒答与 5 题固定规则瞬时故障注入）上，对五种配置——**A（普通单轮 RAG）**、**B（纯本地多步 Agent）**、**C-v1（混合路由 v1）**、**C-v2（混合路由 v2 + `check_support`，主方案）** 与 **D（纯云端参照 Agent）**——完成了完整主实验、三项消融（去修复 60 题 / 预算上限 `0-1-2` 20 题 / 路由 v1 vs v2 60 题）、20 题第 2 遍重复稳定性测试，以及 **300 份匿名输出（852 条断言）的全量人工盲评**（PR5 全部 13 组实机实验累计云端调用 262 次、总费用仅 **`¥1.607514`**）。核心实证结论如下：

1. **多步受限工具与有界修复是本地小模型能力跃迁的首要工程支柱**：在完全离线（¥0.00）的同一本地模型 `qwen3:8b`（Q4_K_M）上，纯本地 Agent（B）相比单轮普通 RAG（A）将程序严格约束通过率由 `56.7%` 提升至 `95.0%`（`+38.3 pp`），并将**人工盲评端到端成功率由 `16.7% (10/60)` 提升至 `45.0% (27/60)`（`+28.3 pp`，近 3 倍）**，人工引用支持率由 `47.4%` 升至 `58.5%`，瞬时工具故障恢复由 `0/5` 升至程序 `5/5`（人工 `3/5`）。消融一进一步证明，去除有界修复/重试会使 B 组严格通过率骤降 **`-15.0 pp`（`95.0% → 80.0%`）**。
2. **仅靠表层结构校验的路由 v1 完全失效，引入语义校验的路由 v2（主方案 C-v2）达成 `+10.0 pp` 端到端成功与 `+18.1 pp` 引用支持提升**：由于本地 8B 叠加有界修复已达 100% 语法与引用 ID 合法，**C-v1** 在 60 题冻结集上触发 **0 次云端升级（`0.0 pp` 净提升）**；而主方案 **C-v2** 在保持 5 题拒答 `0` 次误升级的前提下自然触发 `15/60 (25.0%)` 任务升级（共 16 次云端调用：`9×v2_T4` + `7×v2_T5`，总费用仅 **`¥0.158508`**，均摊 `¥0.00264`/题），将**人工端到端成功率提升至 `55.0% (33/60)`（净增 `+10.0 pp`，零退化）**，**人工引用支持率提升至 `76.6% (128/167)`（净增 `+18.1 pp`，不支持断言由 44 减半至 22）**。
3. **质量—费用—延迟权衡明确量化**：对比纯云端参照 **D**（`63.3%` 端到端成功、`95.0%` 人工引用支持、174 次调用、`¥0.964174`、中位 `7.41 s`），主方案 **C-v2 以 D 组 `16.4%` 的 API 费用（省费 `83.6%`、省调用 `90.8%`）取得了其 `86.8% (33/38)` 的人工端到端成功率**；但代价是额外引入 175 次本地调用（其中 `check_support` 171 次，均摊 `17.07 s`/题），使中位端到端耗时由 `67.50 s` 升至 **`80.05 s`（`+18.6%`）**，P95 尾延迟由 `90.24 s` 升至 **`161.32 s`**。
4. **诚实揭示两大未达拟定研究目标的根本瓶颈**：即便纯云端参照 D 也仅达 `63.3%` 端到端成功（低于初期 80% 拟定研究目标），盲评揭示高文档级召回（`DocRecall_all ≈ 95.2%–95.8%`）掩盖了纯向量检索在中英混合长章节内的**块级/小节级漏召回**；同时 672 条测试集匹配断言的分布外校准证明，本地 8B `check_support` 虽维持仅 `2.0%` 误报率，但其不支持召回率由开发集 `65.8%` 降至 **`35.4%`**（95 例漏检），合理解释了自动支持率 `100.0%` 与人工引用支持率 `76.6%` 之间的差距。
5. **完整工程闭环与独立干净环境复现通过**：在零 `.env`、零 API 密钥的全新隔离虚拟环境中，按 README 从零完成全部 12 项安装、导入去重、本地问答/多步演示、PR5 离线图表重算与 **71/71 离线自动化测试**（累计云端费用 `¥0.000000`，原始样例 SHA-256 100% 未变），交付三页面本地 Streamlit 交互界面、6 张全流程实机 Demo 截图与完整复现材料。

---

## 2. 选题理由、课程要求对应与评分项证据表

### 2.1 选题理由与边界约束

高校学生在复习大模型、机器学习等课程时，往往面临“多份 PDF/Markdown 讲义分散、知识点交叉对比繁琐、直接使用云端大模型存在资料隐私与持续 API 费用顾虑、纯本地小模型又易出现幻觉引用和格式失控”的真实痛点。2026 年课程方向 `08-Other`（自由选题）要求围绕大模型核心技术打通**数据 → 模型 → 评估 → 部署**全流程，并明确提出创新点与基准比较。

本项目以 **RAG + 受限工具调用 Agent + 引用支持性校验 + 预算约束本地/云端混合路由** 为技术路线，主动在第一版划定清晰的工程范围边界：聚焦**单用户、中文课程资料、文本型 PDF/MD/TXT、单 Agent 顺序执行**；明确将扫描件 OCR、任意网页浏览、通用桌面操控、多 Agent 协作、LoRA 微调与原生 Mac 客户端排除在六次 PR 必交范围之外，以确保实验对照严谨、工程闭环扎实且完全可复现。

### 2.2 课程总要求与评分项证据对照表（满分 100 分）

| 评分维度（分值） | 课程核心要求 | 本项目最终交付证据（均可由公开仓库直接核验） | 对应阶段 |
| --- | --- | --- | --- |
| **过程性迭代（30 分）** | 持续提交阶段 PR、真实代码演进、问题发现与修复能力 | 6 次完整递增课程 PR（`#133`、`#135`、`#162`、`#170`、`#180`、本次最终 PR6）与 6 个 Git Tag（`v0.1`–`v1.0`）；完整留存 12 项真实开发与复现缺陷排查记录（含 PDF `/ToUnicode` 乱码防护、SQLite 级联修复、循环导入解耦、`dev_23` 意图优先级、PR4 C-v2 两轮修复 `26/30→29/30` 与 PR6 无 `.env` 冻结验签修复） | PR1–PR6 |
| **完整性与复现性（20 分）** | 代码可运行、文档清晰、依赖锁定、样例完备 | 公开仓库 `Sj295/local-study-agent`、`pyproject.toml` + `uv.lock` 锁定 78 个依赖包、6 份跨格式离线样例与 30 份开源语料及 SHA-256 清单、环境无关冻结验签 `freeze_config.py --verify`、**71/71 离线 `pytest` 单测**、PR6 全新隔离干净虚拟环境 12 项零密钥全通验证（[`pr6_clean_repro_verification.json`](https://github.com/Sj295/local-study-agent/blob/v1.0/reports/pr6_clean_repro_verification.json)） | PR1、PR6 |
| **技术深度与创新（30 分）** | 合理运用大模型核心技术、有实质改进与严格基准对照 | 显式有界状态机 + 5 类白名单受限工具 + 有界修复重试；不可绕过双层预算账本（预留/结算/超时保守入账）；开发集 223 条错误审计驱动的本地 NLI 校验器 `check_support`（100 条人工标注评测）与路由 v2（T4/T5）；60 题冻结集 A/B/C-v1/C-v2/D 五组主实验 + 三项消融 + 20 题重复测试 + 300 份输出人工盲评（852 条断言）+ 672 条分布外校准 | PR2–PR5 |
| **报告质量（15 分）** | 结构清晰、图表完整、数据一致、分析深入诚实 | 6 期递增报告至本 13 章节最终定稿（同步提供 Markdown 与精排版 PDF）、4 张由原始日志一键生成的中文高清图表、300 条盲评公开明细表与 100 条校验器标注表、6 例全维度失败深度分析、负结果根因剖析与明确偏差披露 | PR1–PR6 |
| **Demo 与展示（5 分）** | 交互体验、运行轨迹透明化与直观演示材料 | Streamlit 三页面本地透明界面（资料库 / 任务工作台 / 实验与调用记录，支持 `local`/`hybrid v1-v2`/`cloud` 切换、实时取消、不展示私有 CoT、Markdown 一键下载）及 6 张 1440×900 全流程实机演示高清截图（离线跨讲义比较 + `check_support` + 路由 v2 实机云端升级 + `¥0.00` 预算硬拦截 + SQLite 费用账本） | PR2、PR3、PR6 |

---

## 3. 相关工作与 2025 往年项目对照

### 3.1 技术背景与相关研究脉络

1. **检索增强生成（RAG）与引用可验证性**：标准 RAG 通过“检索—拼接—生成”缓解知识过时与幻觉，但现有研究表明仅要求模型输出引用编号（Citation Validity）并不等价于原文实质支撑断言（Citation Entailment / Faithfulness）。尤其在 7B–8B 量化本地模型上，模型常引用弱相关分块却凭预训练参数进行无据扩写。本项目通过显式区分“引用有效率”与“人工引用支持率”，并在 Agent 闭环中引入本地 `check_support` NLI 校验器与有界修复，定量测量了本地自校验的真实收益与漏检边界。
2. **受限工具调用与有界错误恢复 Agent**：相较于自由循环的 ReAct 框架，小参数量模型在开放动作空间中极易陷入参数越界、格式截断或死循环。本项目采用 Python 显式状态机 + Pydantic/GBNF JSON Schema 约束 + 5 类白名单只读/安全导出工具 + 硬步数/调用次数上限，将规划灵活性与工程确定性解耦。
3. **端云协同与路由（Model Routing / Cascading）**：级联路由（FrugalGPT、RouteLLM 等）通过先用小模型处理简单请求、仅对困难或低置信请求升级至强模型以降低 API 成本。现有路由多面向单轮问答且依赖训练有监督路由器；本项目面向**多步课程学习 Agent**，系统比较了纯结构可观察触发（路由 v1：T1–T3）与语义支持性+检索置信度触发（路由 v2：T4–T5）在严格单任务/总预算账本约束下的实测权衡。

### 3.2 与 2025 往年课程项目的对照及本项目贡献定位

我们在选题阶段抽查了课程仓库 2025 年 4 份代表性提交作为定位参照（未复现其实验结果）：

| 2025 参考项目 | 方向与核心做法 | 对本项目的启发与差异化定位 |
| --- | --- | --- |
| **医疗 RAG（SX2516078 李威）** | Qwen2.5-7B 本地模型 + 医疗知识库向量检索 + 来源展示 | 证实 7B–8B 本地模型结合 RAG 的基础可行性，但停留在单轮问答；本项目以此为对照组 A，重点量化升级为多步受限 Agent 与混合协同后的真实增量与延迟代价 |
| **金融 RAG（SZ2515029 许晋诚）** | 本地向量库 + Qwen API + 检索方式对比与引用溯源 | 说明仅做资料问答并接入外部 API 难以形成方法差异；本项目强调离线优先、最小片段上传隐私边界、不可绕过预算账本与路由 v1/v2 消融对照 |
| **数据分析代理（SX2508019 叶思雨）** | CSV 上传 → 工具分析 → 可下载分析报告 | 借鉴其“用户目标 → 受限工具执行 → 可下载结构化成果”的完整产品闭环，并加入安全导出目录隔离与原始资料只读不变量 |
| **具身智能体（SX2516063 魏文玺）** | 仿真环境动作执行、环境反馈与任务评估 | 面向物理/仿真动作空间，与文档型学习助手定位不同，故本项目归属方向 `08-Other` 自由选题 |

**本项目贡献定位（工程与实验贡献）**：本项目不夸大宣称提出全新底层算法，而是扎实地在**统一开源语料、锁定配置与冻结 60 题未见任务集**上，完成了一套离线优先可复现学习 Agent 系统的完整实现，并通过 300 份人工盲评与三项消融，首次量化揭示了“普通 RAG → 纯本地多步 Agent → 结构路由 v1 → 语义校验路由 v2 → 纯云端 Agent”在端到端成功率、引用支持率、API 费用与本地延迟上的完整权衡曲线，以及块级检索漏召回与小模型自校验漏检两大核心瓶颈。

---

## 4. 语料数据、许可审计与评测基准设计

### 4.1 开放许可中文课程语料（30 份，2,548 分块）

本项目严守版权与数据合规底线，绝不上传任何无授权讲义原文。正式语料库共收录 **30 份**（约 3.33 MB，按冻结参数 `c450_o60` 共切分为 **2,548 个分块**）明确开放许可的中文大模型权威开源教程、教材及自编导引，全部通过 `scripts/fetch_corpus.py` 锁定上游 commit SHA 并在 [`data/manifests/corpus_manifest.json`](https://github.com/Sj295/local-study-agent/blob/v1.0/data/manifests/corpus_manifest.json) 与 [`data/manifests/LICENSES_AND_ATTRIBUTION.md`](https://github.com/Sj295/local-study-agent/blob/v1.0/data/manifests/LICENSES_AND_ATTRIBUTION.md) 中登记 SHA-256 哈希：

| 上游来源仓库 | 固定 Commit SHA | 文档数 | 文件格式 | 许可协议 | 覆盖课程主题 |
| --- | --- | ---: | --- | --- | --- |
| `datawhalechina/happy-llm` | `1e0b3a1e6f89` | 7 | Markdown | CC BY-NC-SA 4.0 | NLP 基础、Transformer、PLM、LLM、训练实践、应用、强化学习 GRPO |
| `datawhalechina/all-in-rag` | `df20779771ce` | 11 | Markdown | CC BY-NC-SA 4.0 | RAG 流程、加载、分块、嵌入、向量库、索引优化、混合检索、重排、评估、Agentic RAG |
| `datawhalechina/hello-agents` | `c52b39dc875c` | 7 | Markdown | CC BY-NC-SA 4.0 | 智能体基础、LLM 基础、经典范式、记忆与检索、上下文工程、MCP/A2A 协议、评估 |
| `ZiwayZhao/LLM-Fundamentals-zh` | `77b65c7a9d24` | 4 | PDF | CC BY-NC-SA 4.0 | 第 4 章现代 Transformer、第 6 章推理优化、第 11 章后训练对齐、第 13 章评估 |
| 自编 `course_study_guide_llm_core.txt` | local | 1 | TXT | CC BY 4.0 | 注意力机制、RAG、PEFT 与 Agent 核心要点导引 |

**真实数据审计与解析防护（PR1）**：初期试测 `ZJU-LLMs/Foundations-of-LLMs` 分章 PDF 时，发现其旧版 LaTeX CJK Type1 CID 字体缺失 `/ToUnicode` CMap 映射表，导致 `pypdf` 提取后超 70% 正文落入藏文/天城文等异常 Unicode 区块。据此我们在 `ingest/parsers.py` 中新增了 **`GarbledPDFEncodingError`**（异常字符比例 > 20% 即拒收）与 **`ScannedPDFError`**（页均有效字符 < 25 即拒收扫描件），并更换为 XeLaTeX 编译且文本层完整的 `ZiwayZhao/LLM-Fundamentals-zh` 分章 PDF。同时，分块器强制调用 `BAAI/bge-small-zh-v1.5` 真实分词器核验每块 `token_count ≤ 480`（严守模型 512 token 上限），杜绝静默截断。

**公开离线样例集（`data/sample/`）**：收录上述语料中的 **6 份跨格式子集**（1 份 22 页 PDF + 4 份 Markdown + 1 份 TXT，共 464 个 `c450_o60` 分块），其中前 3 份讲义均从不同维度讲授 Transformer 注意力机制，克隆仓库后无需外网即可验证多格式导入、去重与跨讲义任务。

### 4.2 四级评测基准体系与冻结隔离纪律

| 数据集 | 路径 | 样本规模 | SHA-256（前 16 位） | 使用阶段与防泄露规则 |
| --- | --- | ---: | --- | --- |
| 本地模型探测集 | `benchmarks/model_probe_20.json` | 20 题（8 短问答/6 计划/6 工具） | — | PR1 4B vs 8B 本地能力、结构合法率与延迟基线 |
| 开发集（Dev） | `benchmarks/dev_tasks_30.json` | 30 题（6 类 × 5，含 5 拒答） | `177e7f8a587b3f30` | PR1–PR4 分块/top-k、错误审计、意图修复与路由阈值标定 |
| 支持性标注集 | `benchmarks/support_eval_dev_100.json` | 100 条真实断言—引用对 | `78efb43fb80382b6` | PR4 `check_support` `single`/`batch` 选型（零合成造假） |
| **冻结测试集（Test）** | `benchmarks/test_tasks_60.json` | **60 题（6 类 × 10）** | `9b7ce7385eb8ca51` | **PR2 冻结并写入 `pytest` 锁定；PR2–PR4 零触碰；仅 PR5 一次性主实验与消融使用** |

- **六类任务均衡分布**：`factual_qa`（事实问答）、`cross_doc_compare`（跨文档比较）、`review_outline`（复习提纲）、`quiz_generation`（练习生成）、`constrained_plan`（带天数约束复习计划）、`refusal_or_recovery`（60 题测试集中明确拆分为 **5 道语料外拒答** + **5 道固定规则瞬时工具故障注入**：3 题 `search_documents` 超时 + 2 题 `read_chunks` 临时 I/O 错误）。
- **泛化边界透明声明**：开发集（30 题）与冻结测试集（60 题）共享同一 30 份课程知识库，但 90 个问题文本、目标与约束组合 100% 零重叠；因此本实验严格衡量“同一课程资料库上的未见学习任务泛化能力”，不声称跨领域泛化。

---

## 5. 系统架构、本地模型选型与端到端交互 Demo 展示

### 5.1 消费级硬件探测与本地模型选型（PR1）

全部本地推理均在 **Apple MacBook Pro（M1 Pro 8 核 CPU，16 GiB 统一内存，macOS 26.2 arm64）** + **Ollama `0.40.16`（Metal GPU，监听 `127.0.0.1:11435`，`OLLAMA_NO_CLOUD=1`）** 上单模型串行执行（固定 `num_ctx=4096`、`temperature=0.0`、`seed=42`、`think=false`）。在复用前期 10 题同条件对照（`reports/MODEL_COMPARISON.md`）并完成 20 题标准化基线探测（`reports/probe_20_qwen3_8b.json` 与 `probe_20_qwen3_4b.json`）后，对比如下：

| 评测维度（20 题标准化基线探测） | **`qwen3:8b`（Q4_K_M，选定主模型）** | `qwen3:4b`（Q4_K_M，保留为快速基线） |
| --- | ---: | ---: |
| 固定模型 Digest（前 16 位） | `500a1f067a9f7826` | `359d7dd4bcdab3d8` |
| 模型驻留内存 / 典型吞吐 | 约 `4.73 GiB` / 约 `23 tok/s` | 约 `2.96 GiB` / 约 `41–42 tok/s` |
| 结构合法率（Schema Valid） | **20/20 (100.0%)** | 20/20 (100.0%) |
| 程序检查通过率（短问答 8 + 计划 6 + 工具 6） | **20/20 (100.0%)** | 18/20 (90.0%) |
| 热运行中位延迟 / 工具选择中位延迟 | **`4.86 s`** / `3.21 s` | `4.49 s` / `12.32 s`（冗长参数拖慢） |

基于 `qwen3:8b` 在 16 GiB 统一内存下既具 20/20 全通过稳定性又无内存交换压力，项目确定 **`qwen3:8b`（Q4_K_M）为主模型**，保留 `qwen3:4b` 为可一键热切换的轻量配置（`configs/fast_4b.yaml`）；同时落实内存纪律：嵌入批处理完成后立即调用 `embedder.unload()`，Ollama 批次结束后发送 `keep_alive=0` 卸载权重，并对 `127.0.0.1` 禁用环境变量代理（`trust_env=False`）。

### 5.2 系统分层架构与单向依赖

项目严格维护无环单向依赖（详见 [`docs/ARCHITECTURE.md`](https://github.com/Sj295/local-study-agent/blob/v1.0/docs/ARCHITECTURE.md)）：

```text
Streamlit UI (app.py) / CLI Scripts (scripts/ask.py, demo_pr2..4.py, eval.py, eval_pr5.py, doctor.py, freeze_config.py)
                                    │
                                    ▼
                     agent/ (状态机编排、普通 RAG、check_support 与路由 v1/v2)
                        │                    │                     │
                        ▼                    ▼                     ▼
                tools/ (5 类白名单)     models/ (本地/云端适配)  retrieval/ (BGE + NumPy 索引)
                  └─ FaultInjector        └─► budget.py (账本)     └─► storage/ (SQLiteStore)
  ingest/ (PDF/MD/TXT 解析、乱码防护、分词防截断分块) ──► retrieval/ & storage/
  freeze.py (环境无关静态哈希验签) ──► config.load_static_config() & agent/ & tools/
```

云端模型仅接入单一 OpenAI 兼容服务商——**阿里云百炼 DashScope 兼容接口**，绑定固定快照 **`deepseek-v4.1-flash-1017`**（`enable_thinking=false`、`response_format={"type": "json_object"}`、`temperature=0.0`、`seed=42`），并登记 `2026-12-08` 忙时保守标准单价（输入 ¥2.00/百万 tokens，输出 ¥8.00/百万 tokens），彻底杜绝浮动别名与低估计费。

### 5.3 端到端交互 Demo 实机展示（6 张 1440×900 宽屏截图）

本地 Streamlit 界面提供**资料库、任务工作台、实验与调用记录**三页面，默认运行于完全本地离线模式（`local`），支持实时取消后台任务、透明展示状态机步骤与上传片段边界，且绝不展示或依赖私有思考链。以下 6 张实机截图完整串联 PR6 演示闭环（**资料导入 → 跨资料本地任务与支持性校验 → 结构化结果与导出溯源 → 路由 v2 实机云端升级 → ¥0.00 预算硬拦截 → SQLite 轨迹与费用账本**）：

**场景 1：多格式资料库导入、SHA-256 去重与 PDF 逐页分块定位**（6 份公开 PDF/MD/TXT 讲义均登记来源、开源许可与哈希前缀；展开 `llm_fund_ch04_transformer__c0000` 可直接定位至《大语言模型基础》第 4 章第 1 页与精确 token 数）：

![Demo 1：资料库多格式导入与 PDF 分页定位](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/screenshots/pr6_demo_01_library.png)

**场景 2：完全本地多步 Agent 跨讲义比较任务与 `check_support` 支持性校验**（在 `local` 默认离线模式下输入跨文档比较任务“比较已导入讲义对 Transformer 注意力机制的解释重点，标明来源”，7/7 步工具全部成功、覆盖 3 份讲义 6 条有效引用、`check_support` 3/3 断言全部 `supported`、云端调用 0 次、费用 `¥0.000000`）：

![Demo 2：跨讲义本地 Agent 步骤轨迹与 check_support 校验](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/screenshots/pr6_demo_02_crossdoc_steps.png)

**场景 3：结构化跨讲义成果、安全 Markdown 导出下载与可定位原文引用证据**（成果结构清晰区分自注意力、掩码自注意力与多头注意力；一键下载专用目录 `runs/exports/task_4984dd127eb9.md`（7,784 字节），并可逐条展开引用分块核对原文、章节段落与相似度）：

![Demo 3：跨讲义结果、Markdown 安全导出与可定位原文证据](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/screenshots/pr6_demo_03_result_export_citations.png)

**场景 4：混合协同 · 路由 v2（`v2_T4`）实机云端升级、最小片段上传披露与云端再校验**（切换至 `hybrid` + `路由 v2`，触发 `v2_T4_support_unsupported` 后仅将当前步骤 6 个必要分块 / 3,829 字符发送至 `deepseek-v4.1-flash-1017` 并明示上传分块 ID，经 `validate_result` 与 `check_support` 双重再校验后导出 4,032 字节 Markdown，总云端费用仅 **`¥0.006210`**）：

![Demo 4：路由 v2 T4 实机云端升级与最小上传范围展示](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/screenshots/pr6_demo_04_hybrid_v2_escalation.png)

**场景 5：单任务预算上限 `¥0.00` 零网络硬拦截**（在同任务与 `hybrid + 路由 v2` 下将侧边栏单任务预算调为 `0.00` 元，触发 `v2_T4` 时在网络层前被直接拦截：`是否升级=否`、上传片段数 `0`、云端调用 `0`、费用 `¥0.000000`，界面明示“本次任务未向云端发送任何网络请求”）：

![Demo 5：预算上限 ¥0.00 零网络硬拦截验证](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/screenshots/pr6_demo_05_budget_zero_guard.png)

**场景 6：实验与调用记录（SQLite 持久轨迹、会话预算账本与费用审计）**（持久化汇总全部任务数、事件数、云端调用次数、路由升级次数与累计费用，支持展开单任务 8 步执行轨迹、下载历史导出文件及查阅 PR1–PR5 评测摘要）：

![Demo 6：实验与调用记录与 SQLite 费用账本](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/screenshots/pr6_demo_06_logs_and_ledger.png)

---

## 6. 受限工具执行、引用支持性校验与预算约束云端路由

### 6.1 显式状态机、五类白名单工具与不可绕过预算账本

- **显式状态流转**：`received → planning → validating_plan → executing_tools → checking_evidence → generating → validating_result → checking_support → repairing → escalating → exporting → completed / insufficient_evidence / failed / cancelled`。硬约束 `max_steps=8`、`max_retries_per_step=1`、`max_model_calls=12`、`max_cloud_calls=2`（`hybrid`），任意状态边界均检查 `cancel_check()`。
- **五类受限工具白名单（`tools/registry.py`）**：`search_documents`、`read_chunks`、`validate_result`、`check_support`、`export_markdown`。全部经严格 Pydantic 参数校验；`export_markdown` 经 `resolve_safe_export_path()` 拦截 `..`、绝对路径、`~`、子目录与空字节，仅允许写入 `runs/exports/`；`FaultInjector` 可按调用次数确定性注入瞬时超时或临时 I/O 错误，工具重试耗尽时直接 `failed`，**绝不误报为资料不足，也绝不升级云端伪造检索结果**。
- **不可绕过双层预算账本（`src/local_study_agent/budget.py`）**：`CloudOpenAIAdapter._post_chat()` 将 `BudgetLedger.reserve()` 硬编码在构造 `httpx.Client` 与读取密钥之前——云端关闭或预算为 `¥0.00` 时 0 次网络请求；调用前按最坏输入/输出 token 原子预留，响应后按真实 `usage` 结算，超时按保守预留费用入账且不盲目重试；所有异常与 `safe_dict()` 均做密钥脱敏。

### 6.2 开发集错误审计、`check_support` 选型与路由 v1 / v2 演进（PR3–PR4）

1. **开发集全量错误审计与 BM25 取舍（PR4）**：在 PR3 12 题开发集对比中，路由 v1（T1–T3）虽能完成 5/5 专项升级验证，但对结构合法却语义/意图偏离的样本（如 `dev_23`）出现漏检。PR4 逐字核验了 PR1–PR3 开发集全部 223 条真实“断言—引用”对（`reports/pr4_dev_error_analysis.json`），发现对照组 B 虽已有 100% 引用有效率与 93.3% 累计文档召回，但 **13/30 题（占 B 组全部审计问题实例的 72.2%）存在“引用 ID 存在但原文不支持断言”**（含参数扩写、错引弱相关块、公式/事实反转与跨文档误归因）。基于“仅当检索漏召回是主要失败原因时才引入 BM25”的原则，PR4 决定**不引入可选 BM25 混合检索**，集中修复 `dev_23` 意图优先级（30/30 开发集意图全对齐）并构建引用支持性校验与路由 v2。
2. **`check_support` 100 条真实人工标注评测**：从上述开发集真实输出抽取 100 条自然发生的“断言—引用”对（`supported=50 / unsupported=38 / uncertain=12`，零人工造假，审阅表见 [`reports/PR4_SUPPORT_ANNOTATION_REVIEW.md`](https://github.com/Sj295/local-study-agent/blob/v1.0/reports/PR4_SUPPORT_ANNOTATION_REVIEW.md)），同条件对比 `single` 与 `batch` 模式后选定 **`single` 模式**（每任务最多 3 条关键断言）：

| `check_support` 评测指标（开发集 100 条，正类=`unsupported`） | **`single` 模式（选定）** | `batch` 模式 | 选型依据 |
| --- | ---: | ---: | --- |
| `unsupported` Precision / Recall / F1 | **0.8333 / 0.6579 / 0.7353** | 0.7037 / 0.5000 / 0.5846 | `single` F1 领先 `+15.1 pp` |
| 三分类精确准确率 | **0.7500** | 0.6600 | 判别更稳健 |
| **`supported` 样本误报率（False Alarm）** | **0.0% (0/50)** | 6.0% (3/50) | 零误伤正确断言，避免无效云端开销 |
| 单条中位耗时 | `4.99 s` | `4.15 s` | 延迟代价可控 |

3. **路由 v1 与路由 v2 触发器对照**：
   - **路由 v1（PR3）**：`v1_T1_structured_output_invalid`（结构化 JSON 修复后仍无效）、`v1_T2_tool_call_or_arg_failed`（越权工具或非法参数修复后仍失败）、`v1_T3_validation_failed`（无效引用/数量/天数/来源或截断修复后仍失败）。
   - **路由 v2（PR4，继承 v1 并通过 `router_version` 配置一键切换）**：新增 **`v2_T4_support_unsupported`**（`check_support` 检出 `unsupported` 且经一次本地改写/修复复检仍不支持，仅上传 ≤6 个分块并经云端再校验）与 **`v2_T5_low_retrieval_confidence`**（严格在 `checking_evidence` 确认非拒答之后、仅针对综合类任务、按开发集 P20 标定 `top1 < 0.65` 且本地改写检索一次后仍低，预算拒绝时平滑回退本地生成）。
4. **开发集两轮对比与配置冻结**：在 30 题开发集上，C-v2 第一轮运行诚实暴露出“8 步上限截断第 3 条检索词”与“部分细节缺失误丢弃结构化正文”两项缺陷（严格通过率一度降至 `26/30`）；修复后全量重测，B / C-v1 / C-v2 严格通过率均达 `29/30 (96.7%)`，C-v2 以 5 次云端调用（`¥0.056466`）将事后 `check_support` 干净任务率由 `87.5%` 推至 `100.0%`。随后 PR4 生成并锁死 `configs/frozen_pr5.yaml` 与 `configs/frozen_experiment_manifest.json`，零漂移进入 PR5 正式测试。

---

## 7. 冻结实验设置、盲评方法与指标定义

### 7.1 零漂移冻结配置（PR4 冻结 → PR5 执行 → PR6 保持不变）

- **冻结哈希**：总配置 SHA-256 `292b182f19715a4a5d267e645f4633170043a81ce8963c5345ffff4309f42049`；7 组 Prompt 模板包 SHA-256 `e5c4c79de1c0b2578ea5d7dee0fbea77ddffa9aa049b694bdc9649314ef36900`；60 题测试集 SHA-256 `9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03`。
- **五组主实验对照（60 题全量）**：A（普通 RAG，单轮检索生成；在检索适配层施加与 Agent 同等单次瞬时故障，不改动已冻结 `rag.py`）、B（纯本地 Agent）、C-v1（混合路由 v1）、C-v2（混合路由 v2 + `check_support`，主方案）、D（纯云端参照 Agent，共享全部工具与步骤上限）。
- **三项消融与重复性设计**：
  - **消融一（60 题全量）**：B 去除有界修复与重试（`enable_repair=false`）。
  - **消融二（预固定 20 题分层子集）**：C-v2 单任务云端调用上限 `0 / 1 / 2`（20 题子集在运行前预先写入 `configs/eval_pr5.yaml`，全覆盖六类任务 `3/3/3/3/4/4`，含 2 拒答 + 2 故障恢复）。
  - **消融三（60 题全量）**：同预算上限（2 次 / ¥0.50）下 C-v1 vs C-v2 路由对比。
  - **重复稳定性测试（预固定 20 题子集）**：`temperature=0.0, seed=42` 下五组独立运行第 2 遍（Run 1 vs Run 2）。

### 7.2 300 份输出去标识化人工盲评与偏差披露

- **盲评机制**：`src/local_study_agent/evaluation/blind_grading.py` 使用固定随机种子 `20261216` 将 60 题 × 5 组共 **300 份输出**打乱编号为 `BLIND_001`–`BLIND_300`，彻底剥离组别、模式、路由、模型、云端调用数、费用与耗时字段（离线单测断言零字段泄露），附上对应语料分块原文（共 **852 条**待核验断言，0 条缺失分块），并按内容哈希去重得 197 份唯一输出以确保字节相同样本 100% 判定一致；初稿在严格盲态下由项目提交人复核确认后正式解盲（完整公开记录见 [`reports/PR5_BLIND_GRADING_REVIEW.md`](https://github.com/Sj295/local-study-agent/blob/v1.0/reports/PR5_BLIND_GRADING_REVIEW.md) 与 [`reports/pr5/blind_eval_unblinded.json`](https://github.com/Sj295/local-study-agent/blob/v1.0/reports/pr5/blind_eval_unblinded.json)）。
- **偏差诚实声明**：尽管盲评严格隔离了组别与解盲密钥，但评阅与复核仍在项目组内部完成，且单轮 RAG 段落与 Agent 结构化输出在排版风格上存在天然可辨识度，无法完全排除内部评阅者的熟悉度偏差；为此我们公开全部 300 条判定理由与 852 条断言核验理由以接受第三方复查。

### 7.3 指标定义

- **程序严格约束通过率** vs **人工盲评端到端成功率**：前者仅校验非截断、引用存在、题量/天数/最少来源与拒答状态；后者要求同时完成全部必需步骤、满足约束、无关键事实/公式错误且核心断言有充分原文证据支撑（超时与失败均计入分母 60）。
- **引用有效率** vs **人工引用支持率**：前者为可解析回语料分块的引用数占比；后者为人工逐条比对分块原文后判定实质支持的断言占比（另报应引用核心断言覆盖率）。
- **离线成功率（B）** / **本地独立人工成功率**（C 中零云端请求且人工端到端成功占比）/ **云端升级率** / **端到端中位与 P95 耗时**（冷启动单独探针测量，不污染稳态分布）/ **总 API 费用、每任务费用与每人工成功任务费用**（本地推理记为无 API 费用，不称为零资源成本）。

---

## 8. 60 题冻结测试集主实验、三项消融与重复性结果

> 本节全部指标均可由公开原始日志 [`reports/pr5/`](https://github.com/Sj295/local-study-agent/tree/v1.0/reports/pr5) 通过 `uv run python scripts/eval_pr5.py --recompute --charts` 在零密钥、零模型调用条件下确定性重算。

### 8.1 60 题冻结测试集主实验总表（A / B / C-v1 / C-v2 / D）

| 核心指标（60 题冻结测试集） | **A：普通 RAG** | **B：纯本地 Agent** | **C-v1：路由 v1** | **C-v2：路由 v2（主方案）** | **D：云端参照** |
| --- | ---: | ---: | ---: | ---: | ---: |
| 检索 `DocRecall@5` / 全步 `DocRecall_all` | 0.7485 / 0.7485 | 0.8561 / 0.9515 | 0.8561 / 0.9515 | 0.8561 / 0.9515 | 0.8833 / **0.9576** |
| 证据关键词全步 `KwRecall_all` | 0.7667 | 0.9364 | 0.9364 | 0.9364 | 0.9182 |
| 程序基础检查通过率 | 44/60 (73.3%) | 57/60 (95.0%) | 57/60 (95.0%) | 57/60 (95.0%) | 59/60 (98.3%) |
| **程序严格约束通过率**（非故障 55 题） | 34/60 (56.7%) *(34/55)* | 57/60 (95.0%) *(52/55)* | 57/60 (95.0%) *(52/55)* | 57/60 (95.0%) *(52/55)* | 58/60 (96.7%) *(53/55)* |
| **人工盲评端到端成功率（核心）** | **10/60 (16.7%)** | **27/60 (45.0%)** | **27/60 (45.0%)** | **33/60 (55.0%)** | **38/60 (63.3%)** |
| 人工事实无误率 / 人工约束满足率 | 76.7% / 45.0% | 73.3% / 93.3% | 73.3% / 93.3% | **81.7% / 93.3%** | 95.0% / 96.7% |
| 拒答成功（5 题）/ 故障恢复成功（5 题，人工） | 5/5 / 0/5 | 5/5 / 3/5 *(程序 5/5)* | 5/5 / 3/5 *(程序 5/5)* | 5/5 / 3/5 *(程序 5/5)* | 5/5 / **5/5** |
| 引用有效率（程序：有效/总引用） | 100.0% (98/98) | 100.0% (208/208) | 100.0% (208/208) | 100.0% (202/202) | 100.0% (239/239) |
| **人工盲评引用支持率（支持/审查断言）** | **74/156 (47.4%)** | **96/164 (58.5%)** | **96/164 (58.5%)** | **128/167 (76.6%)** | **191/201 (95.0%)** |
| 人工审查不支持 / 存疑断言数 | 63 / 19 | 44 / 24 | 44 / 24 | **22 / 17** | 3 / 7 |
| 应引用核心断言覆盖率 | 130/157 (82.8%) | 301/306 (98.4%) | 301/306 (98.4%) | 299/304 (98.4%) | 343/348 (98.6%) |
| 事后 `check_support` 通过率（自动估计，非人工） | 88/122 (clean 48.9%) | 113/133 (clean 71.2%) | 113/133 (clean 71.2%) | 134/134 (clean 100.0%) | 148/150 (clean 98.2%) |
| 工具调用正确率 / 重试 / 修复 / 导出 | — / 0 / 0 / 0 | 100% (352/352) / 5 / 4 / 60 | 100% (352/352) / 5 / 4 / 60 | 100% (413/413) / 5 / 15 / 60 | 100% (335/335) / 5 / 0 / 60 |
| 离线成功率（B）/ 本地独立人工成功率 | 16.7% | **45.0%** | 45.0% (27/60) | **41.7% (25/60)** | 0.0% |
| 云端升级率 / 总云端调用 / 触发分布 | 0.0% / 0 / 无 | 0.0% / 0 / 无 | **0.0% / 0 / 无** | **25.0% (15/60) / 16** (`9×T4, 7×T5`) | 100.0% / 174 / 纯云端 |
| 本地模型调用（非校验 + `check_support`） | 55 (55 + 0) | 176 (176 + 0) | 176 (176 + 0) | **351 (180 + 171)** | 0 |
| 累计 Token（本地 P / C｜云端 P / C） | 83.2k / 10.9k｜0 / 0 | 300.7k / 54.0k｜0 / 0 | 300.7k / 54.0k｜0 / 0 | 466.2k / 67.1k｜34.7k / 11.1k | 0 / 0｜290.3k / 47.9k |
| **冷启动耗时**（单独记录） | 5.61 s | 3.96 s | 3.28 s | 2.18 s | —（无本地模型） |
| **端到端中位 / 均值 / P95 耗时** | 15.87 / 14.92 / 22.28 s | 70.36 / 67.96 / 93.75 s | 67.50 / 66.68 / 90.24 s | **80.05 / 84.76 / 161.32 s** | **7.41 / 7.08 / 9.54 s** |
| **总 API 费用 / 每任务 / 每人工成功任务** | ¥0.00 / ¥0.00 / ¥0.00 | ¥0.00 / ¥0.00 / ¥0.00 | ¥0.00 / ¥0.00 / ¥0.00 | **¥0.158508 / ¥0.002642 / ¥0.004803** | ¥0.964174 / ¥0.016070 / ¥0.025373 |

![图 1：60 题冻结测试集主实验 — 成功率与引用质量对比](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/charts/pr5_main_success_and_citation.png)

### 8.2 六类任务分项表现与质量—延迟—费用权衡

| 任务类别（每类 10 题，格式：人工成功 / 程序通过） | **A：普通 RAG** | **B：纯本地 Agent** | **C-v1：路由 v1** | **C-v2：路由 v2** | **D：云端参照** | 核心分析 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `factual_qa`（事实问答） | 3 / 10 | 7 / 9 | 7 / 9 | **8 / 9** | 8 / 10 | C-v2 追平纯云端 D（`test_08` 纯本地 `check_support` 修复翻盘，¥0.00） |
| `cross_doc_compare`（跨文档比较） | 0 / 1 | 2 / 10 | 2 / 10 | **3 / 10** | 5 / 9 | 最难类别：C-v2 攻克 `test_19`（反超 D），多题受块级检索漏节限制 |
| `review_outline`（复习提纲） | 2 / 9 | 3 / 9 | 3 / 9 | **4 / 9** | 3 / 10 | C-v2 在 `test_29` 凭 T4 升级获 6/6 全支持，唯一类别反超纯云端 D |
| `quiz_generation`（练习生成） | 0 / 0 | 5 / 10 | 5 / 10 | **6 / 10** | 7 / 10 | 多步结构化 Schema 使 B 组从 0% 跃升至 50%，C-v2 再增至 60% |
| `constrained_plan`（带约束计划） | 0 / 9 | 2 / 9 | 2 / 9 | **4 / 9** | 5 / 9 | C-v2 凭 T4/T5 在 `test_41`/`46` 翻倍（2→4），逼近纯云端 D |
| `refusal_or_recovery`（5 拒答 + 5 故障） | 5 / 5 | 8 / 10 | 8 / 10 | 8 / 10 | **10 / 10** | 五组拒答全 5/5；本地 5 故障全恢复但 `test_57`/`60` 因公式/引用失分 |

![图 2：六类任务分项表现热力图](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/charts/pr5_category_heatmap.png)

![图 3：端到端延迟与云端 API 总费用权衡](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/charts/pr5_cost_latency_pareto.png)

### 8.3 `check_support` 672 条测试集分布外校准

将五组事后统一 `check_support`（`single` 模式，`qwen3:8b`）与 300 份人工盲评逐条对齐，得到 **672 条未见测试集“断言—引用”对**的分布外校准矩阵（正类=`unsupported`）：

| 人工盲评 \ `check_support` 判定（672 条） | 判定 `supported` | 判定 `unsupported` | 合计 |
| --- | ---: | ---: | ---: |
| 人工 `supported` | **442** | **9**（误报率仅 `2.0%`） | 451 |
| 人工 `unsupported` | **95（FN 漏检）** | **52（TP）** | 147 |
| 人工 `uncertain`（部分支持） | 59 | 15（FP） | 74 |
| **合计** | 596 | 76 | 672 |

测试集实测 **`Unsupported Precision = 0.6842`、`Recall = 0.3537`、`F1 = 0.4664`、`Supported False Alarm = 0.0200 (9/451)`**（对照开发集 100 条：`P=0.8333 / R=0.6579 / F1=0.7353 / False Alarm=0.0%`）。本地 8B 自校验在未见任务上保持了极低误报（仅 2.0%，有效守护预算），但对复杂答案中夹带的隐蔽数值/公式错与常识扩写存在 `64.6%` 漏检率，直接解释了 C-v2 自动支持率 `100.0%` 与真实人工支持率 `76.6%` 的落差。

### 8.4 三项消融实验与 20 题重复稳定性测试

1. **消融一（B 去除有界修复/重试，60 题全量，¥0.00）**：关闭 `enable_repair` 后，程序严格通过率从 **`57/60 (95.0%)` 骤降至 `48/60 (80.0%)`（`-15.0 pp`）**——全部 5 道瞬时故障题从 `5/5` 跌至 `0/5`（且 `0` 例误报资料不足），4 道跨文档比较题（`test_14`–`17`）全部失败；而完整 B 保留修复仅增加 **`+3.58 s`** 中位耗时（`66.78 s → 70.36 s`）。
2. **消融二（C-v2 云端预算上限 `0 / 1 / 2`，预固定 20 题分层子集）**：

| 配置（20 题子集：18 可答 + 2 拒答） | 云端上限 | 实际云端调用 / 升级题 | 预算拦截次数 | 支持性通过率（18 题） | 人工端到端（20 题） | 云端费用 | 中位 / P95 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B 基线（无 `check_support`） | 0 | 0 / 0 | 0 | 11/18 (61.1%) *(事后)* | 11/20 (55.0%) | ¥0.000000 | 71.14 / 93.75 s |
| **C-v2（`cap=0`，预算阻断）** | **0** | **0 / 0** | **9** (`request_cap_reached`) | 12/18 (66.7%) *(在线)* | *(纯本地修复 `test_08`)* | **¥0.000000** | 91.38 / 154.02 s |
| **C-v2（`cap=1`）** | **1** | **7 / 7** | 0 | **18/18 (100.0%)** *(在线)* | — | ¥0.075974 | **79.97** / 168.75 s |
| **C-v2（`cap=2`，主方案切片）** | **2** | **8 / 7** | 0 | **18/18 (100.0%)** *(在线)* | **17/20 (85.0%)** | ¥0.083238 | 82.25 / 173.94 s |

`cap=0` 实证了 9 次升级在网络层前被 `request_cap_reached` 零外网拦截；`cap=0 → 1` 为核心性价比拐点（仅花 `¥0.0760` 即把在线支持性通过率从 `66.7%` 推至 `100.0%`，且因 T5 跳过本地慢生成中位延迟反降 `11.41 s`）；`cap=1 → 2` 以 `+¥0.0073` 精准兜底 `test_19` 的二次修复。

3. **消融三（路由 v1 vs 路由 v2 同预算对照，60 题全量）**：同预算（2 次 / ¥0.50）下，C-v2 相对 C-v1 净增 **`+10.0 pp` 人工端到端成功**（`45.0% → 55.0%`，零退化）、**`+18.1 pp` 人工引用支持率**（`58.5% → 76.6%`）；在发生改动的 17 题中（15 题云端升级 + 2 题纯本地修复），6 题直接从失败翻盘为端到端成功（`test_08` 纯本地 0 费用翻盘；`test_19`/`29`/`31`/`41`/`46` 经 T4/T5 升级翻盘，其中前 4 题反超纯云端 D），另有 7 题云端已将断言修为 100% 忠实原文、仅受限于上游检索缺节。

![图 4：三项消融实验与云端升级触发分布](https://raw.githubusercontent.com/Sj295/local-study-agent/v1.0/reports/charts/pr5_ablations_and_triggers.png)

4. **20 题第 2 遍重复稳定性测试（Run 1 vs Run 2）**：A / B / C-v1 纯本地路径两遍运行 **100.0% (20/20)** 状态与通过率完全一致；C-v2 状态与通过率 **100.0% (20/20)** 一致（仅 `test_19` 云端调用 `2 → 1`，费用差 `-¥0.007680`）；纯云端 D 组降至 **95.0% (19/20)**，因 `test_35` 遭遇真实 TLS 网络传输异常（`SSLV3_ALERT_BAD_RECORD_MAC`）显式失败并按保守预算 `¥0.026142` 入账，直观凸显本地优先架构在弱网环境下的稳定性价值。

---

## 9. 代表性失败案例深度分析与系统局限性

### 9.1 六大维度代表性失败案例（均取自 PR5 冻结原始日志）

1. **检索维度 · 块级漏召回导致的五组全员误拒答（`test_42_plan_2day_modern_llm_inference`）**：A / B / C-v1 / C-v2 / D 全部误输出 `insufficient_evidence`。日志显示 B/C/D 实际已命中两份目标文档（`DocRecall_all=1.0`, `top1=0.6715`），但纯稠密向量模型 `bge-small-zh-v1.5` 对包含多个英文缩写（RoPE/SwiGLU/GQA/Prefill/Decode/FlashAttention）的长查询仅召回章节导语与习题外围块，未命中概念正文小节。这推翻了 PR4 仅凭高文档召回（`93.3%`）放弃 BM25 的假设，证明**文档级高召回严重掩盖长章节内的块级漏召回**。
2. **规划维度 · 跨文档多源查询漏检（`test_15_compare_vector_vs_traditional_db`，Group D）**：纯云端参照 D 在 60 题中仅有的 2 例程序失败之一。D 组规划查询集中命中向量数据库讲义 4 个高分分块，未对第二份限定文档 `rag_ch03_index_optimization` 补检，违反 `min_sources >= 2`。
3. **引用与公式/算术维度 · 故障恢复后丢求和号与倍数误算（`test_57` & `test_11`）**：本地 8B 在 `test_57` 中从检索超时成功重试恢复，但 RRF 公式丢失多路求和符号 `Σ`；在 `test_11` 中将 Mistral-7B GQA（`N_q=32, N_kv=8`）KV Cache 压缩比误算为“缩小 32 倍”（正确为 4 倍），暴露量化 8B 在 `think=false` 模式下公式与算术推理的脆弱性（云端 D 组两题全对）。
4. **语义校验维度 · `check_support` 假阴性漏检（`test_12_compare_encoder_decoder_only`，C-v2）**：C-v2 输出的 4 条架构对比断言在盲评中被全判 `unsupported`（参数化扩写且误称 Encoder-Decoder 结合 MLM），但本地 8B 自校验全部放行未触发 `v2_T4`。这说明小模型自校验适合作为高保守、低误报（2.0%）的轻量前哨，无法单独堵住自身偏好型常识扩写。
5. **路由与尾延迟维度 · 串行校验—修复—升级长尾放大（`test_44_plan_3day_rag_retrieval_opt`）**：C-v1 全集 0 升级；C-v2 虽经 `v2_T4` 将本题支持断言由 `1/3` 升至 `2/3`，但串行链路累计执行 11 次本地调用 + 1 次云端调用，单题耗时达 **`168.2 s`**（拉高 P95 至 `161.3 s`），且因上游检索缺失重排序/压缩讲义，云端严守“不编造缺失资料”底线仍未能端到端成功。
6. **预算与云端稳定性维度 · 三级预算拦截与外部网络抖动（`test_19` 消融二 & `test_35` 重复测试 D）**：`test_19` 直观呈现 `cap=0` 两次 `request_cap_reached` 零请求拦截 → `cap=1` T5 单次升级 → `cap=2` T5+T4 二次修复至 4/4 全支持；`test_35` 的真实 TLS 异常则证明强依赖外部 API 的纯云端路径面临不可控网络失败风险。

### 9.2 系统局限性与未来改进路线

- **明确边界与诚实局限**：(1) 不支持扫描件 OCR、公式图像识别与表格版面还原；(2) 单用户单机同步架构，中文 8B 串行执行叠加 `check_support` 导致中位延迟达 `80 s`、P95 达 `161 s`；(3) 评测均基于同一 30 份大模型课程语料库，未验证跨学科泛化；(4) 人工盲评虽严格匿名去标识化，但仍由项目组内部完成，已公开全量明细供第三方复核；(5) PR6 独立干净环境复现仅在本机隔离目录完成，未开展跨机他人复现。
- **未来三大针对性改进方向**：(1) 引入 **BM25 + 向量混合检索与概念拆分子查询**，根治中英混合长章节的块级漏召回瓶颈；(2) 引入**轻量异构交叉编码器 / NLI 校验模型（如 `bge-reranker` / DeBERTa NLI）及公式/数值规则检查**，打破同源 8B 自校验 `35.4%` 召回天花板并大幅压缩 `check_support` 耗时；(3) 在 `doc_scope` 含多文档且 `min_sources >= 2` 时加入确定性文档覆盖检查，防止规划漏源。

---

## 10. 六阶段完整迭代记录与真实问题修复台账

| 阶段 | 版本 Tag / Commit | 日期 | 核心交付 | 真实发现并修复的工程问题 | 离线单测 |
| :---: | --- | :---: | --- | --- | ---: |
| **PR1** | `v0.1` (`9d622ec`) | 2026-12-07 | 工程骨架、30 份语料、20 题 4B/8B 探测、分块/top-k 对照、对照组 A（普通 RAG） | (1) 发现旧版 PDF 缺失 `/ToUnicode` 乱码并增 `GarbledPDFEncodingError`/`ScannedPDFError`；(2) 修复系统代理致本地 Ollama 400（`trust_env=False`）；(3) 修复 GBNF Schema 跳过默认字段（`json_schema_extra.required`） | 17/17 |
| **PR2** | `v0.2` (`e9d3f9a`) | 2026-12-07 | 显式状态机、4 类白名单工具、有界修复与故障恢复、安全导出、可取消 UI、A/B 对比（29/30 vs 24/30）、**冻结 60 题测试集** | (4) 修复 SQLite `INSERT OR REPLACE` 触发外键 `ON DELETE CASCADE` 误删 `steps`；(5) 压缩 `AgentPlan` 字段与调高 `num_predict=768` 消除规划截断；(6) 改为均衡分块预览修复 3 例误拒答（`27/30→29/30`） | 43/43 |
| **PR3** | `v0.3` (`cca878d`) | 2026-12-08 | 单一云端兼容 API（`deepseek-v4.1-flash-1017`）、不可绕过预算账本、路由 v1（T1–T3）、三模式编排、5 例升级验证、12 题 A/B/C/D 对比 | (7) 抽离独立 `budget.py` 彻底消除 `agent/ ↔ models/` 循环导入；(8) 及时迁移误入 `.env.example` 的实测密钥并清理还原；(9) 修正 `esc_05` 文档范围并全量干净重跑 5 例达 5/5 | 57/57 |
| **PR4** | `v0.4` (`dcefad4`) | 2026-12-14 | 开发集 223 条错误审计、`check_support`（100 条人工标注评测）、路由 v2（T4/T5）、30 题 B/C-v1/C-v2 对比、**冻结 PR5 配置** | (10) 修复 `dev_23` 意图优先级冲突（30/30 全匹配）；(11) 保留并修复 C-v2 第一轮暴露的“8 步上限截断第 3 条检索词”与“部分细节缺失误丢弃完整正文”缺陷（`26/30→29/30`） | 67/67 |
| **PR5** | `v0.5` (`582c1ad`) | 2026-12-17 | 零漂移 60 题主实验、三项消融、20 题重复测试、300 份人工盲评、672 条分布外校准、6 例失败分析、4 张图表 | 全程严守冻结零漂移，诚实保留高文档召回掩盖块级漏召回与 8B 自校验漏检两大负结果发现 | 70/70 |
| **PR6** | **`v1.0`** ([`123b775`](https://github.com/Sj295/local-study-agent/commit/123b7750b2d94e6fa374e910e365044d25d6eaa6)) | 2026-12-20 | 功能冻结、全新隔离干净虚拟环境无密钥复现验证、6 张 1440×900 端到端 Demo 截图、仓库首页优化、最终报告（MD + PDF）与课程最终 PR | **(12) 干净无 `.env` 复现中捕获真实阻断缺陷**：`freeze.py` 将运行期 `api_key_configured` 混入冻结哈希导致无密钥环境验签与 3 项单测失败；新增 `config.load_static_config()` 实现环境无关静态验签且完全兼容 PR4/PR5 冻结清单，补加回归单测 | **71/71** |

---

## 11. 隔离干净环境复现验证、命令契约与全项目资源开销

### 11.1 PR6 独立干净虚拟环境零密钥复现验证（2026-12-20）

我们在本机创建了完全隔离的临时目录（仅导出 Git 受控文件，**无 `.env`、无 `CLOUD_API_KEY`、无既有 `.venv`、无既有 `runs/`、独立空白 BGE 缓存目录**），按 README 从零执行全部 12 项离线步骤，验证结束后已彻底删除该临时目录（原始审计日志见 [`reports/pr6_clean_repro_verification.json`](https://github.com/Sj295/local-study-agent/blob/v1.0/reports/pr6_clean_repro_verification.json)）。**边界声明：本次仅完成本机隔离干净虚拟环境验证，未进行跨机他人复现。**

| 序号 | 复现命令（零 `.env` / 零密钥） | 退出码 | 耗时 | 实测验证结论 |
| :---: | --- | :---: | ---: | --- |
| 1 | `uv sync --frozen` | `0` | `0.76 s` | 全新 `.venv` 精确安装全部 78 个锁定包 |
| 2 | `scripts/freeze_config.py --verify` | `0` | `2.79 s` | `Frozen PR5 Config Verification: OK`（修复后无密钥与环境变量干扰均通过） |
| 3 | `scripts/demo_pr3.py --mock` | `0` | `2.97 s` | 路由 v1 升级、¥0.00 零网络拦截与超时保守入账通过 |
| 4 | `scripts/demo_pr4.py --mock` | `0` | `0.88 s` | 路由 v2 T4/T5 升级、低置信改写与 ¥0.00 拦截通过 |
| 5 | `scripts/eval_pr5.py --recompute --charts` | `0` | `2.58 s` | 离线零模型调用确定性重算 PR5 全部指标与 4 张高清中文图表 |
| 6 | `pytest -q` | `0` | `12.72 s` | **71/71 离线自动化测试全部通过** |
| 7 | `scripts/doctor.py` | `0` | `0.33 s` | Ollama `qwen3:8b` digest 匹配、`key_configured=False`、冻结验签通过 |
| 8 | `scripts/ingest.py --input data/sample`（首导） | `0` | `111.43 s` | 经 `hf-mirror.com` 全新拉取 `bge-small-zh-v1.5`，导入 6 份 PDF/MD/TXT（464 块） |
| 9 | `scripts/ingest.py --input data/sample`（去重） | `0` | `0.26 s` | SHA-256 哈希去重命中 6/6，跳过重复 0 新增 |
| 10 | `scripts/ask.py --query "缩放点积注意力..."` | `0` | `59.39 s` | 纯本地对照组 B 6 步完成、有效引用 1/1、导出 `2,274` 字节 Markdown |
| 11 | `scripts/ask.py --mode rag --query "..."` | `0` | `26.13 s` | 纯本地对照组 A 单次 RAG 完成、有效引用 1/1 |
| 12 | `scripts/demo_pr2.py` | `0` | `275.82 s` | 4 类多步本地任务与 `search_documents` 超时故障重试恢复 4/4 完成 |

- **不变式核验**：干净数据库共记录 6 文档 / 464 分块 / 6 任务 / 69 事件，累计云端 API 费用 **`¥0.000000`**，在 `runs/exports/` 安全导出 11 份有效 Markdown；运行前后 `data/sample/` 全部 6 份原始文件 SHA-256 **100% 未变**。

### 11.2 核心命令契约与全项目累计资源开销

完整命令契约与常见问题排查见 [`docs/REPRODUCIBILITY.md`](https://github.com/Sj295/local-study-agent/blob/v1.0/docs/REPRODUCIBILITY.md)：

```bash
# 离线零密钥核心验证链路
uv sync --frozen && ./scripts/start_local_model.sh
uv run python scripts/doctor.py && uv run python scripts/freeze_config.py --verify
uv run python scripts/ingest.py --input data/sample
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run python scripts/eval_pr5.py --recompute --charts && uv run pytest
uv run streamlit run app.py
```

| 阶段 | 本地算力使用（Apple M1 Pro 16 GiB，无 API 费用） | 云端 API 调用 | 实测云端费用 |
| --- | --- | ---: | ---: |
| PR1–PR2 (`v0.1`–`v0.2`) | 4B/8B 20 题探测、分块对照、开发集 A/B 与故障恢复 | 0 次 | ¥0.000000 |
| PR3–PR4 (`v0.3`–`v0.4`) | 开发集错误审计、100 条校验器评测、路由 v1/v2 验证与开发集两轮对比 | 约 58 次 | 约 ¥0.337 |
| **PR5 (`v0.5`)** | 60 题 5 组主实验 + 三项消融 + 20 题重复测试 + 事后校准（共 13 组，约 8 小时本地串行） | **262 次** | **¥1.607514** |
| **PR6 (`v1.0`)** | 隔离干净虚拟环境 12 项离线验证 + Streamlit 6 场景实机 Demo（含 1 次 `v2_T4` 升级） | 1 次 | ¥0.006210 |
| **六阶段全项目累计** | 消费级单机本地 Ollama `qwen3:8b`/`4b` + CPU `bge-small-zh-v1.5` | **约 321 次** | **约 ¥1.95（预算上限 ¥50.00 的 3.9%）** |

---

## 12. 贡献说明

本项目由三位课程小组成员协作完成，**三位成员整体贡献基本一致**，所有代码实现、实验原始日志、人工标注/盲评明细及最终报告内容均经小组成员共同理解与逐项核验：

| 成员学号与姓名 | 角色定位 | 贡献占比 | 核心负责内容 |
| --- | --- | ---: | --- |
| **SZ2616090 沈杰** | 核心编排、路由与提交统筹 | **34%** | 整体架构规划；显式状态机（`state_machine.py`）、五类受限工具与故障注入执行器、不可绕过预算账本（`budget.py`）、路由 v1/v2（`router.py`）与配置冻结验签（`freeze.py`）；PR5 60 题冻结主实验/消融执行与盲评复核、PR6 干净环境复现修复、最终报告统稿与课程仓库 PR1–PR6 提交 |
| **SZ2616089 韩越** | 语料数据、基准构建与盲评分析 | **33%** | 30 份开源课程语料许可审计、PDF `/ToUnicode` 乱码排查与防护、`data/manifests/` 哈希清单构建；20 题模型探测集、30 题开发集、60 题冻结测试集（`benchmarks/test_tasks_60.json`）与 100 条 `check_support` 真实人工核验标注；开发集 223 条断言错误审计、PR5 300 份盲评核验、6 例失败案例深度剖析与报告实验分析撰写 |
| **SZ2616153 刘明浩** | 检索管道、校验界面与测试复现 | **33%** | PDF/MD/TXT 解析清洗与分词防截断分块（`ingest/`）、BGE 嵌入卸载与 NumPy+SQLite 持久化检索（`retrieval/`、`storage/`）；对照组 A（普通 RAG）与 `check_support` 校验器模块实现；Streamlit 三页面本地透明交互界面（`app.py`）、71 项离线 `pytest` 单元测试体系、4 张中文结果图表、Demo 演示材料与复现文档定稿 |

---

## 13. 参考资料

1. 2026《大模型原理与技术》课程总要求与方向 08 综合作业说明：`https://github.com/CAI-testbooks/LLM-Course/tree/main/LLM-Course-Assignments-2026`
2. 2025 课程往年参考报告：`CAI-testbooks/LLM-Course/LLM-Course-Assignments-2025`（SX2516078 李威、SZ2515029 许晋诚、SX2508019 叶思雨、SX2516063 魏文玺）
3. Datawhale 开源中文教程（CC BY-NC-SA 4.0）：`datawhalechina/happy-llm`、`datawhalechina/all-in-rag`、`datawhalechina/hello-agents`
4. 中文开源教材（CC BY-NC-SA 4.0）：`ZiwayZhao/LLM-Fundamentals-zh`
5. 本地推理与嵌入模型：Ollama（`qwen3:8b`、`qwen3:4b`，`https://docs.ollama.com`）、`BAAI/bge-small-zh-v1.5`（`https://huggingface.co/BAAI/bge-small-zh-v1.5`）
6. 云端协同接口与模型：阿里云百炼 DashScope OpenAI 兼容接口（`deepseek-v4.1-flash-1017`，价格表日期 `2026-12-08`）
7. 相关文献参考：Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020); Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (ICLR 2023); Chen et al., *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance* (2023); Gao et al., *Enabling Large Language Models to Generate Text with Citations* (EMNLP 2023)
