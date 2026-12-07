# 面向课程资料的本地优先智能体——基于小模型与云端协同的学习任务助手

- **提交人**：SZ2616090 沈杰
- **小组成员**：SZ2616090 沈杰、SZ2616089 韩越、SZ2616153 刘明浩
- **提交方向**：08-Other（自由选题 · 关键词 `LocalStudyAgent`）
- **报告性质**：**阶段报告（PR 1/6 · 阶段 1：工程骨架、本地模型基线、资料库与普通 RAG 对照组 A）**
- **日期**：2026-12-07
- **独立代码仓库**：[https://github.com/Sj295/local-study-agent](https://github.com/Sj295/local-study-agent)
- **本阶段版本**：[`v0.1`](https://github.com/Sj295/local-study-agent/tree/v0.1)（commit [`9d622ec`](https://github.com/Sj295/local-study-agent/commit/9d622ecbc3a0d1a482b3c276c4326bcdd692f314)）

> **阶段边界声明**：本阶段（PR1 / `v0.1`）交付工程骨架、本地模型基线、多格式可追溯资料库与**对照组 A（单次检索 + 结构化生成的普通 RAG）**，**尚未实现多步工具调用 Agent 与云端协同路由**（分别规划在 PR2 与 PR3）。文中尚未开展的 PR2–PR6 内容均明确标为“计划”，所有数值均来自本机真实运行日志。

---

## 1. 摘要

本项目面向单用户中文课程资料学习场景，研究“本地小模型 + 检索增强生成 + 校验反馈与预算约束云端协同”的工程与实验问题。核心研究问题为：在相同资料、任务和工具条件下，受预算约束的云端升级机制能否提高本地小模型任务成功率，以及提升质量所需的 API 调用次数、费用与等待时间。

在阶段 1（`v0.1`）中，我们完成了以下工作：
1. 搭建 Python 3.12 + `uv.lock` 锁定依赖的工程骨架，实现配置热切换、无密钥离线运行、SQLite 元数据/事件持久化与 NumPy 向量索引持久化，并通过 17 项 `pytest` 自动化测试。
2. 构建 30 份明确开放许可的中文大模型课程语料（含 PDF / Markdown / TXT 三种格式）及 SHA-256 清单；在数据审计中发现旧版 LaTeX CJK PDF 缺少 `/ToUnicode` 映射导致的乱码问题，新增 `GarbledPDFEncodingError` 与 `ScannedPDFError` 防护，改用 XeLaTeX 文本层完整的中文开源教材 PDF。
3. 复用已有 10 题 4B/8B 对照并补齐 20 题本地模型基线探测：在 Apple M1 Pro（16 GiB 统一内存）上，`qwen3:8b`（Q4_K_M）达到 20/20 结构合法、20/20 程序检查通过、热运行中位延迟 4.86 s、模型驻留 4.73 GiB，确定其为主模型，保留 `qwen3:4b`（18/20，工具选择因冗长输出中位耗时 12.32 s）作为快速基线。
4. 构建 30 题开发集（覆盖六类任务各 5 题）与 60 题冻结测试集规范；在 30 份语料上完成 3 组分块 × 3 组 top-k 的有界检索对照，并运行对照组 A（普通 RAG，`qwen3:8b`，`c450_o60`，`top_k=5`）：文档级 `DocRecall@5 = 81.0%`、证据词级 `KwRecall@5 = 92.0%`、引用有效率 `100.0%`（45/45）、拒答准确率 `100.0%`（5/5）、程序检查通过 `27/30（90.0%）`。进一步人工抽查揭示了普通 RAG 在多主题召回、题目结构约束和“有效引用 ID 但原文不支持断言”上的典型局限，为 PR2（多步 Agent）与 PR4（引用支持性校验）提供了实证依据。

---

## 2. 选题理由、课程要求对应与相关工作对照

### 2.1 选题理由与课程要求对应

方向 08 要求包含大模型核心技术并覆盖数据、模型、评估、部署全流程。本项目采用 **RAG + 受限工具调用 Agent + 预算约束本地/云端路由** 路线，聚焦普通学习者笔记本电脑（Mac M1 Pro 16 GiB）上的真实资源边界，强调可复现、可审计、可测量的系统工程与实验对照。

| 课程要求 / 分值 | 整体交付规划 | 阶段 1（PR1）已交付证据 |
| --- | --- | --- |
| 过程性迭代（30 分） | 6 次阶段 PR、版本 tag、问题修复记录 | PR1（`v0.1`）、PDF 乱码与代理干扰排查记录、Schema 必填约束修复 |
| 完整性与复现性（20 分） | 公开仓库、`uv.lock`、样例数据、命令契约 | `Sj295/local-study-agent`、`uv.lock`、6 份离线样例、`doctor/ingest/ask/eval/pytest` |
| 技术深度与创新（30 分） | 状态机 Agent、错误恢复、引用支持校验、预算路由与消融 | 本地模型 20 题基线、30 份语料分块/top-k 对照、对照组 A（普通 RAG）基线 |
| 报告质量（15 分） | 数据审计、实验表、失败分析、限制与复现 | 本阶段报告（含 4 类实测失败模式分析与复现文档） |
| Demo 与展示（5 分） | 本地界面与完整录屏 | Streamlit 三页面界面（资料库、任务工作台、实验与调用记录）已可运行 |

### 2.2 与 2025 往年项目的对照

参考仓库中 2025 年相关提交（未复现其实验结果）：
- **医疗 RAG（SX2516078 李威）**与**金融 RAG（SZ2515029 许晋诚）**展示了本地小模型与向量检索、引用溯源的基本可行性，但也说明仅做普通问答加云端 API 不足以构成差异化贡献。
- **数据分析代理（SX2508019 叶思雨）**体现了“输入任务 → 工具执行 → 产物导出”的清晰闭环。
- **具身智能体（SX2516063 魏文玺）**聚焦仿真环境动作反馈，与文档学习助手定位不同，因此本项目归属方向 08 自由选题。

本项目的拟定工程与实验贡献在于：在统一课程资料库与冻结任务集上，系统实现并测量“本地小模型单次 RAG（A）→ 纯本地校验修复 Agent（B）→ 预算约束混合协同 Agent（C，含路由 v1/v2 与引用支持性校验）→ 云端参照（D）”的质量、引用支持率、延迟与费用权衡。

---

## 3. 语料数据、许可审计与评测设计

### 3.1 开放许可中文课程语料（30 份）

本项目不上传任何无授权课程讲义。正式语料共 **30 份**（约 3.33 MB），全部来自明确开放许可的开源教程与中文教材及 1 份自编纯文本导引，通过 `scripts/fetch_corpus.py` 固定上游 commit 并记录 SHA-256（清单见 `data/manifests/corpus_manifest.json`）：

| 上游来源 | 固定 Commit | 份数 | 格式 | 许可协议 | 覆盖主题 |
| --- | --- | ---: | --- | --- | --- |
| `datawhalechina/happy-llm` | `1e0b3a1e6f89` | 7 | Markdown | CC BY-NC-SA 4.0 | NLP 基础、Transformer、PLM、LLM、训练实践、应用、强化学习 GRPO |
| `datawhalechina/all-in-rag` | `df20779771ce` | 11 | Markdown | CC BY-NC-SA 4.0 | RAG 流程、加载、分块、嵌入、向量库、索引优化、混合检索、重构、进阶、评估、Agentic RAG |
| `datawhalechina/hello-agents` | `c52b39dc875c` | 7 | Markdown | CC BY-NC-SA 4.0 | 智能体基础、LLM 基础、经典范式、记忆与检索、上下文工程、MCP/A2A 协议、性能评估 |
| `ZiwayZhao/LLM-Fundamentals-zh` | `77b65c7a9d24` | 4 | PDF | CC BY-NC-SA 4.0 | 第 4 章现代 Transformer、第 6 章推理优化、第 11 章后训练对齐、第 13 章评估 |
| 项目自编导引 `course_study_guide_llm_core.txt` | local | 1 | TXT | CC BY 4.0 | 注意力机制、RAG、PEFT 与 Agent 核心要点 |

公开样例目录 `data/sample/` 收录上述语料中的 **6 份跨格式子集**（约 0.77 MB，含 1 份 22 页 PDF、4 份 Markdown、1 份 TXT），其中 3 份讲义分别从不同视角解释了 Transformer 注意力机制，克隆后无需外网即可完成导入与检索验证。

### 3.2 数据审计发现：PDF 字体编码排查与防护

在 PR1 语料审计过程中，我们最初下载并试测了 `ZJU-LLMs/Foundations-of-LLMs` 的分章 PDF，发现其旧版 LaTeX CJK Type1 CID 字体缺少 `/ToUnicode` CMap 表，`pypdf` 提取后超过 70% 正文落入异常 Unicode 区块（如藏文/天城文乱码）。针对该真实问题，我们完成了两项改进：
1. 在 `src/local_study_agent/ingest/parsers.py` 新增 `GarbledPDFEncodingError` 异常字符占比检测（阈值 > 20%）与 `ScannedPDFError` 扫描件检测（按页均有效字符数拦截），杜绝静默入库脏数据；
2. 正式语料替换为 XeLaTeX 编译、Unicode 文本层完整的 `ZiwayZhao/LLM-Fundamentals-zh` 分章 PDF（第 4、6、11、13 章）。

### 3.3 开发集与冻结测试集规范

- **30 题开发集（`benchmarks/dev_tasks_30.json`）**：按 `factual_qa`、`cross_doc_compare`、`review_outline`、`quiz_generation`、`constrained_plan`、`refusal_or_recovery` 六类各 5 题构建，包含参考文档 ID、必需证据词、必需回答要点、拒答标记与人工评分准则。
- **60 题冻结测试集设计规范（`benchmarks/TEST_SPEC.md`）**：明确六类各 10 题的结构、故障注入区分规则（区分工具临时故障与资料缺失）及防泄露原则；冻结测试集文件与 SHA-256 哈希**计划在 PR2 构建并冻结**。

---

## 4. 系统架构与工程实现（v0.1）

### 4.1 核心模块与技术栈

- **运行环境**：Python 3.12（实测 `3.12.14`）、`uv` 锁定 78 个依赖包（`uv.lock`）、`pytest 9.2.0`。
- **文档导入（`ingest/`）**：支持 PDF（逐页记录 `第N页`）、Markdown（保留标题层级与段落序号）、TXT；按文件 SHA-256 去重；分块阶段调用 `BAAI/bge-small-zh-v1.5` 真实分词器校验 `token_count <= 480`（≤ 模型 512 上限），在样例库 495 个分块上实测最大长度 393 tokens，无静默截断。
- **本地检索与持久化（`retrieval/` + `storage/`）**：本地 `BAAI/bge-small-zh-v1.5`（512 维，带官方中文查询指令前缀、L2 归一化，支持批量计算后卸载）；元数据/分块/任务/事件存入 SQLite（`runs/library.db`），向量索引持久化为 NumPy `.npy` + `.json`（`runs/index/`），程序重启后直接复用。
- **模型适配（`models/ollama.py`）**：统一提供 `generate_plan`、`select_tool`、`generate_result` 三个操作；通过 Pydantic JSON Schema 约束结构化输出，显式检测 `done_reason == "length"` 截断；对本地回环地址 `127.0.0.1` 自动禁用环境变量 HTTP 代理（修复本机代理导致 `/api/tags` 返回 400 的问题）。
- **对照组 A（`agent/rag.py`）**：单次检索 + 结构化生成，校验所有 `cited_chunk_ids` 是否真实存在于检索片段中，自动分离无效引用，并在检索得分低于阈值或模型判定证据不足时显式提示“资料不足”。
- **本地三页面界面（`app.py`）**：基于 Streamlit 实现资料库、任务工作台（明确标注当前为 PR1 普通 RAG 对照组 A 与完全本地离线模式）、实验与调用记录三页，支持配置热切换（`default.yaml` / `fast_4b.yaml`）。

### 4.2 自动化测试验证

执行 `uv run pytest -v` 全部 **17/17 通过**（耗时 0.83 s，纯离线无需密钥），覆盖：
- 配置切换与密钥防泄露（`safe_dict()` 绝不输出 `CLOUD_API_KEY`）；
- SHA-256 重复导入（同路径及异名同内容）跳过；
- 真实 22 页 PDF 页码定位、空文档拒绝、空白扫描件 PDF 明确报错、PDF 乱码编码检测；
- 超长文本严格受 `max_chunk_tokens` 约束且无尾部静默丢失；
- 索引重启复用、文档范围过滤、引用 ID 反查与虚假引用 ID 拦截、截断标记检测、语料清单与评测集完整性校验。

---

## 5. 本地模型基线实验

### 5.1 硬件与固定模型配置

- **硬件**：Apple MacBook Pro，M1 Pro（8 核 CPU），16 GiB 统一内存，macOS 26.2，Ollama `0.40.16`（Metal GPU，端口 `127.0.0.1:11435`）。
- **固定参数**：`num_ctx=4096`、`temperature=0.0`、`seed=42`、`think=false`，单模型串行运行，每批次完成后通过 `keep_alive=0` 卸载。
- **固定 Digest**：
  - `qwen3:8b`（Q4_K_M）：`500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`
  - `qwen3:4b`（Q4_K_M）：`359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`

### 5.2 20 题本地模型基线探测结果（8B vs 4B）

在复用前期 10 题同条件对照（`reports/MODEL_COMPARISON.md`，程序检查 8B 为 9/10、4B 为 6/10）的基础上，本阶段补齐了 **20 题标准化基线探测**（`benchmarks/model_probe_20.json`：8 题短问答含 2 题拒答、6 题结构化计划、6 题原生工具选择），完整逐项记录保存在 `reports/probe_20_qwen3_8b.json` 与 `reports/probe_20_qwen3_4b.json`：

| 指标 | `qwen3:8b`（拟定主模型） | `qwen3:4b`（快速基线） |
| --- | ---: | ---: |
| 结构合法率（Schema Valid） | **20/20 (100.0%)** | 20/20 (100.0%) |
| 程序检查通过（总计 20 题） | **20/20 (100.0%)** | 18/20 (90.0%) |
| — 短问答 + 拒答（8 题） | **8/8**（中位 5.04 s） | 6/8（中位 2.89 s） |
| — 结构化计划（6 题） | **6/6**（中位 13.71 s） | 6/6（中位 6.35 s） |
| — 原生工具选择（6 题） | **6/6**（中位 **2.84 s**） | 6/6（中位 12.32 s） |
| 长度截断数（`done_reason=length`） | 0 | 0 |
| 首次冷启动耗时（含加载） | 7.41 s（加载 2.80 s） | 4.43 s（加载 1.53 s） |
| 热运行中位延迟 / P95 延迟 | **4.86 s** / 16.33 s | 6.20 s / 16.58 s |
| 解码速度中位数 | 22.10 token/s | 39.64 token/s |
| 模型驻留内存（Ollama `/api/ps`） | 4.73 GiB | 2.96 GiB |

**分析与迭代修复记录**：
1. 首次运行 20 题探测时，因 `GroundedAnswerPayload` 的 `cited_chunk_ids` 带有默认空列表，Pydantic 生成的 JSON Schema 未将其列入 `required`，导致 `qwen3:8b` 在短问答上输出空引用列表（初跑 14/20）。为该 Schema 显式补充 `required` 字段并在提示词中明确引用格式后，复测达到 20/20。
2. 4B 模型解码速度虽快 1.8 倍，但在原生工具选择上仍会伴随冗长文本输出，导致工具选择中位耗时高达 12.32 s（反而慢于 8B 的 2.84 s）；此外 4B 在 `qa_06_metrics_pp` 中将“10 个百分点”误写作“10.00%”，在 `qa_05_lora_rank` 中遗漏“冻结”要点。
3. **选型结论**：确定 `qwen3:8b`（Q4_K_M）作为默认主模型，`qwen3:4b` 保留为快速/低内存配置（`configs/fast_4b.yaml`）用于后续对照。需说明上述 20 题为简单基线探测，不代表真实多步 Agent 成功率。

---

## 6. 开发集检索对照与对照组 A（普通 RAG）评估

### 6.1 有界检索参数对照（30 份语料 × 30 题开发集）

在 `configs/eval.yaml` 下比较 3 组分块长度与 3 组 `top-k`（完整日志见 `reports/eval_dev_group_a.json`，25 题可答样本计算召回，5 题拒答样本观测相似度分离度）：

| 分块配置 | 总分块数 | 建库耗时 | DocRecall@3 | DocRecall@5 | DocRecall@8 | KwRecall@5 | 可答 Top-1 均值 | 拒答 Top-1 均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c360_o60`（360 字 / 重叠 60） | 3,196 | 32.75 s | 0.7433 | 0.7967 | 0.8867 | 0.8800 | 0.7214 | 0.5575 |
| **`c450_o60`（450 字 / 重叠 60）** | **2,548** | **27.16 s** | **0.7533** | **0.8100** | **0.8500** | **0.9200** | **0.7156** | **0.5527** |
| `c600_o80`（600 字 / 重叠 80） | 1,990 | 26.80 s | 0.7700 | 0.8500 | 0.8700 | 0.9200 | 0.7129 | 0.5423 |

`c450_o60` 落在 300–500 字目标区间内，相比 `c360_o60` 提升 4 个百分点证据词召回且分块数减少 20%，与 `c600_o80` 在 `KwRecall@5` 持平（92.0%）且单块噪声更小，故 PR1 选定 `c450_o60` + `top_k=5` 作为对照组 A 默认配置。另观察到可答与拒答样本的 Top-1 余弦相似度均值相差约 `0.163`（0.7156 vs 0.5527），为 PR4 检索置信度阈值标定提供了实证基线。

### 6.2 对照组 A（普通 RAG，`qwen3:8b`）开发集结果

在 30 题开发集上单次运行对照组 A（纯本地离线，API 费用 0 元；注意此处为程序检查指标，不替代 PR5 人工盲评端到端成功率）：

| 任务类别 | 题数 | 文档级 DocRecall@5 | 程序检查通过 |
| --- | ---: | ---: | ---: |
| `factual_qa`（事实问答） | 5 | 1.0000 | 5/5 |
| `cross_doc_compare`（跨文档比较） | 5 | 0.8000 | 5/5 |
| `review_outline`（复习提纲） | 5 | 0.8000 | 5/5 |
| `quiz_generation`（练习题生成） | 5 | 0.9000 | 3/5 |
| `constrained_plan`（带约束复习计划） | 5 | 0.5500 | 4/5 |
| `refusal_or_recovery`（资料不足拒答） | 5 | — | 5/5 |
| **总计 / 均值** | **30** | **0.8100** | **27/30 (90.0%)** |

- **引用有效率**：**100.0%**（45 条引用全部解析回真实检索分块，0 条虚假编号）。
- **拒答准确率**：**100.0%**（5/5 语料外问题均正确返回“资料不足”且未编造事实）。
- **截断数**：0/30。
- **端到端耗时**：中位数 **15.58 s**，P95 **21.25 s**（不含冷加载，纯本地 M1 Pro 推理）。

### 6.3 关键失败模式与对后续 PR 的实证启发

对逐题输出进行人工抽查后，发现 4 类极具价值的基线局限：
1. **有效引用 ID ≠ 原文实质支持（`dev_11_outline_transformer_modern`）**：该题单次检索漏召回 `llm_fund_ch04_transformer.pdf`（`DocRecall@5=0.0`），但模型凭借参数记忆补充了 RMSNorm 说明，并附上了相邻的合法分块 ID `[course_study_guide_llm_core__c0001]`（该分块仅含 RoPE，不含 RMSNorm）。虽然引用有效率和程序检查均通过，但人工核查立即暴露出“无依据附带引用”——这直接验证了 PR4 引入 `check_support` 引用支持性校验的必要性。
2. **多主题任务的单次检索召回瓶颈（`dev_21`/`dev_22`/`dev_23`）**：多天复习计划需覆盖 2–4 个不同章节，单次 `top_k=5` 检索导致 `constrained_plan` 类别的 `DocRecall@5` 降至 55.0%（最低 `dev_22` 仅 0.25）——这直接驱动 PR2 通过多步 Agent 拆解子查询并多次检索。
3. **通用问答 Schema 无法保证出题格式约束（`dev_16`/`dev_20`）**：在练习题生成任务中，普通 RAG 虽然命中相关文档，却退化为陈述性知识点摘要，缺少显式的“题干 / 答案 / 解析”结构——PR2 将为出题与计划任务引入专用结构化 Schema 和 `validate_result` 有界修复。
4. **关键词匹配对中文表达敏感（`dev_21`）**：模型输出“第一天 / 第二天”而非“第1天 / 第2天”，导致严格字符串匹配记为 0；PR2 起将结合结构化字段校验与人工评审。

---

## 7. 复现方式与资源开销

完整命令与故障排查见代码仓库 [`docs/REPRODUCIBILITY.md`](https://github.com/Sj295/local-study-agent/blob/v0.1/docs/REPRODUCIBILITY.md)，核心复现步骤如下（无需任何云端 API 密钥）：

```bash
uv sync --frozen
./scripts/start_local_model.sh
uv run python scripts/doctor.py
uv run python scripts/ingest.py --input data/sample
uv run python scripts/ask.py --query "缩放点积注意力为什么要除以根号 d_k？"
uv run streamlit run app.py
uv run pytest
uv run python scripts/probe_20.py --model qwen3:8b
uv run python scripts/eval.py --config configs/eval.yaml
```

- **算力与费用**：本阶段全部实验在本地 MacBook Pro（M1 Pro 16 GiB）完成，云端 API 调用次数 `0`，API 费用 `0.00 元`（注意：本地推理仍消耗约 4.73 GiB 驻留内存与数分钟计算时间，不称为零资源成本）。

---

## 8. 遗留问题与后续阶段计划（计划）

- **本阶段遗留问题**：
  1. 对照组 A 为单次 RAG，在多文档跨主题检索与出题/计划结构约束上存在明显短板；
  2. 尚未引入多步工具执行与故障恢复机制；
  3. 60 题冻结测试集尚处于规范阶段（`benchmarks/TEST_SPEC.md`），尚未构建与冻结。
- **PR2（`v0.2`，计划）**：实现显式状态机、受限工具集（`search_documents`、`read_chunks`、`validate_result`、`export_markdown`）、有界错误修复与 Markdown 导出（对照组 B），并构建冻结 60 题测试集与 SHA-256。
- **PR3（`v0.3`，计划）**：接入单一云端兼容 API 适配器、预算账本与路由 v1（对照组 C/D），开展可控冒烟测试。
- **PR4（`v0.4`，计划）**：基于开发集错误分类实现 `check_support` 引用支持性校验器（含人工标注 precision/recall 评估）与路由 v2，冻结正式实验配置。
- **PR5–PR6（`v0.5` / `v1.0`，计划）**：在 60 题冻结测试集运行主实验与消融实验、人工盲评与失败分析、干净环境复现验证、录制 Demo 视频并定稿最终报告。

---

## 9. 参考资料

1. 课程仓库 2026 总要求与方向 08 说明：`CAI-testbooks/LLM-Course/LLM-Course-Assignments-2026`
2. Datawhale 开源课程教程（CC BY-NC-SA 4.0）：`datawhalechina/happy-llm`、`datawhalechina/all-in-rag`、`datawhalechina/hello-agents`
3. 中文开源教材（CC BY-NC-SA 4.0）：`ZiwayZhao/LLM-Fundamentals-zh`
4. 本地推理与嵌入模型：Ollama（`qwen3:8b`、`qwen3:4b`）、`BAAI/bge-small-zh-v1.5`
