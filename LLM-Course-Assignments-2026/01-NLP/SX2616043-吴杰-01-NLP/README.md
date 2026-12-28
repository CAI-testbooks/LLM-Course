# 基于 RAG 的心电专科领域中文问答系统

> 学生：吴杰　学号：SX2616043
> 课程作业：NLP（实验报告见 `SX2616043-吴杰-01-NLP.md`）

## 1. 项目简介

本项目实现一个**全中文提问、英文心电知识库检索、中文回答**的检索增强生成（RAG）问答系统：

```
中文提问
  → 中英术语扩展（中文专科词 → 英文检索词，仅作用于检索）
  → bge-m3 稠密检索（Chroma 余弦）+ BM25 稀疏检索 → RRF 融合（top_k=4）
  → DeepSeek 阅读英文临床心电资料
  → 中文回答，并给出【引用：#N】编号，可回溯到英文原文
```

主要特点：

- **跨语言检索**：中文 query 直接检索英文 chunk，不需要先翻译知识库；
- **中英术语扩展**：把“心跳慢”“房颤”“心包积液”等中文术语映射为 `bradycardia`、`atrial fibrillation`、`pericardial effusion` 等英文检索词，缓解中文 query 与英文病历之间的词汇鸿沟；扩展结果同时用于稠密检索与 BM25，可通过 `--no-expand` 关闭；
- **混合检索（RRF）**：术语扩展后的英文词同时送入 bge-m3 稠密通道与 BM25 稀疏通道，用 RRF（k=60）融合候选；BM25 补上了专有名词、综合征和检查术语的精确词面匹配，默认检索方式为 `hybrid`；
- **引用约束**：默认 Prompt 要求只引用回答中实际用到的来源片段，不把 4 条参考资料全部列上；减少“列全但用不到”的引用，提高引用精度，可通过 `--no-strict-citations` 关闭；
- **多轮检索上下文**：存在对话历史时，把上一轮用户问题与当前问题一起送入检索，单轮问题不受影响；可通过 `--no-history-query` 关闭；
- **引用可核验**：回答中的引用编号严格校验范围，并映射回真实英文 chunk（编号 / 源文件 / 记录序号 / chunk 序号 / 原文）；
- **严格拒答**：资料不足时按固定文本拒答，禁止编造；
- **八组对比实验**：Baseline（无检索）/ RAG-v1 / RAG-v2（验证集调参）/ RAG-QE（术语扩展）/ RAG-H（混合检索 + 术语扩展）/ RAG-HC（混合检索 + 术语扩展 + 引用约束）/ RAG-HM（hybrid + 术语扩展 + 引用约束 + 多轮检索上下文）/ Ablation（bge-small-zh）；
- **评测集隔离**：四份评测集只读用于评估，绝不写入向量库。

### 技术架构

| 模块 | 选型 | 说明 |
|---|---|---|
| 生成模型 | DeepSeek API（`deepseek-flash[1M]`） | 上下文 1,048,576 tokens；本机 2GB 显存无法本地加载生成权重，故走 API。支持 OpenAI 兼容与 Anthropic 兼容两种端点 |
| 主检索 Embedding | BAAI/bge-m3（1024 维） | 归一化后余弦检索，独立集合 `ecg_m3` |
| 查询扩展 | 人工整理的 70+ 组心电术语对照 | `query_expand.py`，最长匹配扫描，不调用额外模型或 API |
| 检索融合 | dense（bge-m3）+ sparse（BM25） | RRF（k=60）融合，候选池 20；`--mode dense` 可切回纯向量 |
| 引用约束 | 严格引用版 Prompt | 只列回答实际使用的片段；`--no-strict-citations` 恢复旧版要求 |
| 多轮检索 | 上一轮用户问题 + 当前问题 | 仅拼接到检索 query，不进入生成 Prompt；单轮不受影响；`--no-history-query` 可关闭 |
| 消融 Embedding | BAAI/bge-small-zh-v1.5（512 维） | 独立目录与集合 `ecg_bge_small_zh`，禁止与主索引混用 |
| 向量库 | Chroma（PersistentClient） | 主/消融分别持久化到 `chroma_db/ecg_bge_m3`、`chroma_db/ecg_bge_small_zh` |
| 分块 | bge-m3 tokenizer 计数 | chunk_size=512 tokens，overlap=80 tokens |
| 界面 | Gradio（全中文） | 队列并发上限 1，模型只加载一次 |


## 2. 环境依赖与安装

- Python 3.11（Windows 11 实测）
- 依赖版本见 `requirements.txt`（版本已按实测环境锁定，未使用 latest）

```bash
# 建议新建独立虚拟环境（路径按自己的机器填写）
python -m venv <你的虚拟环境目录>/rag_nlp
<你的虚拟环境目录>/rag_nlp/Scripts/python.exe -m pip install -U pip

# CPU 机器：使用 CPU 版 torch，避免下载数 GB 的 CUDA 依赖
<你的虚拟环境目录>/rag_nlp/Scripts/python.exe -m pip install -r requirements.txt ^
    --extra-index-url https://download.pytorch.org/whl/cpu
```

说明：

- 本项目未启用 4bit 量化（本地无 GLM/DeepSeek 权重），因此 `bitsandbytes` 只保留在依赖清单中，**不会在 CPU 上声称启用 4bit**；
- `rank_bm25` 用于 hybrid 检索（dense+BM25 RRF 融合，现为默认检索方式）；
- 若使用 CPU，`bitsandbytes` 对推理没有加速作用，可忽略其警告。

## 3. 模型下载与本地放置

代码会优先使用**项目同级的 `models/` 目录**（可用环境变量 `RAG_MODEL_DIR` 覆盖），找不到时才回退到 HuggingFace 模型 ID。模型权重**不得提交到仓库**。

需要的模型：

| 模型 | 大小（实测） | 本地目录 |
|---|---|---|
| BAAI/bge-m3 | 2165.9 MB（`pytorch_model.bin`）+ tokenizer 等 | `models/bge-m3/` |
| BAAI/bge-small-zh-v1.5 | 91.4 MB（`model.safetensors`） | `models/bge-small-zh-v1.5/` |

放置后的目录应包含：`config.json`、`modules.json`、`1_Pooling/config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`sentencepiece.bpe.model`（bge-m3）以及权重文件。

下载方式（任选其一，需保证网络可访问镜像）：

```bash
# 方式一：ModelScope（国内网络更稳定，本项目实测使用）
curl -L -o models/bge-m3/pytorch_model.bin \
  https://modelscope.cn/models/BAAI/bge-m3/resolve/master/pytorch_model.bin

# 方式二：HuggingFace 镜像
set HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download BAAI/bge-m3 --local-dir models/bge-m3
```

> 生成模型通过 DeepSeek API 调用，支持两种协议，任选其一：

```powershell
# 方式一：OpenAI 兼容端点
$env:DEEPSEEK_API_KEY = "你的密钥"
$env:DEEPSEEK_MODEL_ID = "deepseek-flash[1M]"   # 可选，默认读取 DEEPSEEK_MODEL_ID / ANTHROPIC_MODEL

# 方式二：Anthropic 兼容端点
$env:RAG_LLM_PROVIDER = "anthropic"
$env:ANTHROPIC_AUTH_TOKEN = "你的密钥"
$env:ANTHROPIC_BASE_URL = "https://api.deepseek.com/anthropic"
$env:ANTHROPIC_MODEL = "deepseek-flash[1M]"
```

`rag_chat.create_llm_client()` 在 `RAG_LLM_PROVIDER=auto`（默认）时会根据已设置的密钥自动选择后端。Anthropic 端点默认关闭思维链（`RAG_THINKING=disabled`），以减少延迟并避免推理 token 挤占输出预算。

## 4. 数据来源与课程对标说明

- 本项目采用 **ECG-Expert-QA 心电专科数据**（课程提供的 6 份 JSON，位于 `data/`），**不对标/不等同于 CMedQA 数据集本身**；在实验设计上**对标课程给出的 CMedQA 医疗问答基准**（即“检索 + 生成 + 引用”的医疗问答评测范式）。
- 数据来源按课程提供；数据包中未附带原始论文与许可证信息。
- 数据文件为课程发放，未做任何移动、重命名或修改。

### 数据目录结构

```
RAG/
├─ data/                                   # 原始数据（只读，未修改）
│  ├─ Long text diagnosis.json             # 知识库
│  ├─ Cross modal diagnosis (...).json     # 知识库
│  ├─ Cardiology Knowledge (...).json      # 评测集
│  ├─ ECG Knowledge (...).json             # 评测集
│  ├─ Complex diagnosis (...).json         # 评测集
│  └─ Medical inquiry (...).json           # 评测集（真实多轮）
├─ chroma_db/
│  ├─ ecg_bge_m3/          # 主索引（manifest + 回退数据）
│  └─ ecg_bge_small_zh/    # 消融索引（manifest + 回退数据）
├─ cache/                  # 翻译缓存 / judge 缓存 / BM25 缓存
├─ results/                # 评估结果
│  ├─ evaluation_results.csv
│  ├─ evaluation_details.jsonl
│  ├─ summary.md
│  ├─ experiment_config.json
│  ├─ validation_tuning.json
│  ├─ data_audit.json
│  └─ figures/             # 曲线图与 Demo 截图
├─ models/                 # 权重（位于项目同级，不提交）
├─ config.py               # 全局配置（相对路径）
├─ data_preprocess.py
├─ query_expand.py         # 中英心电术语扩展（检索 query 专用）
├─ rag_chat.py
├─ app.py
├─ evaluate.py
├─ plot_results.py         # 由已有结果文件重绘图表（不重算指标）
├─ tools/                  # 验证集重跑 / RAG-v2 合并 / Demo 截图脚本
├─ requirements.txt
├─ README.md
└─ SX2616043-吴杰-01-NLP.md
```

## 5. 索引构建

```bash
python data_preprocess.py --help
python data_preprocess.py --audit-only            # 只做数据审计
python data_preprocess.py --group main            # 主索引 bge-m3
python data_preprocess.py --group ablation        # 消融索引 bge-small-zh
python data_preprocess.py --group both            # 两个都建
python data_preprocess.py --group main --rebuild  # 强制重建

# CPU 机器可拆成多个进程并行编码（向量先落盘，每 500 条打一次断点）
python data_preprocess.py --group main --shards 2 --shard-index 0 --threads 4
python data_preprocess.py --group main --shards 2 --shard-index 1 --threads 4
python data_preprocess.py --group main --merge-shards   # 合并分片并写入 Chroma
```

- manifest（`chroma_db/<组>/manifest.json`）记录源文件 sha256、分块参数、embedding 模型、生成时间与 chunk 数；**manifest 未变化时直接跳过重建**；
- 构建时同时保存 `chunks.pkl` 与 `embeddings.npy`（分片模式为 `emb_shards/`）。若当前 chromadb 版本无法重新打开已持久化的 HNSW 段，`Retriever` 会自动回退到这两份文件做精确余弦检索，保证换机器/换版本后仍可运行；
- 分块使用 bge-m3 tokenizer 真实计数（`chunk_size=512`、`overlap=80`），每个 chunk 保存 `chunk_id / source_file / source_index / chunk_index / field_type / start_char / end_char / token_count`；
- 数据量或 chunk 数异常（例如 chunk < 1000、超过 512 token）会**中止并报错**，不会静默成功。

## 6. 问答接口与 Demo

可复用接口（`rag_chat.py`）：

```python
from rag_chat import ECGRAGChat
chat = ECGRAGChat(group="main", top_k=4)  # 默认：hybrid 检索 + 术语扩展 + 引用约束 + 多轮检索上下文
result = chat.answer(question="这份心电图提示左心室肥厚，意味着什么？", history=[], use_rag=True,
                     group="main", use_query_expansion=True)
# result: {answer, sources, cited, warnings, refused, prompt_tokens_est, usage, query_expansion, ...}
```

命令行：

```bash
python rag_chat.py --question "心电图ST段抬高提示什么？"
python rag_chat.py --question "..." --no-rag          # 基线：直接回答
python rag_chat.py --question "..." --no-expand       # 关闭术语扩展，用于对照
python rag_chat.py --question "..." --mode dense      # 切回纯向量检索（默认 hybrid）
python rag_chat.py --question "..." --no-strict-citations  # 关闭引用约束（恢复旧版引用要求）
python rag_chat.py --question "..." --no-history-query     # 多轮问询只检索最新问题
python rag_chat.py --question "..." --retrieval-only  # 只看检索结果（打印英文 chunk 与 metadata）
python rag_chat.py                                    # 进入多轮交互
```

Web 界面（本机运行，无公网 Demo 链接）：

```bash
python app.py
# 打开 http://127.0.0.1:7860

# 若 7860 被系统保留端口占用，可换端口
python app.py --server-port 7861
```

界面包含：聊天窗口、中文输入框与发送按钮、多轮对话状态、清空对话、可展开的引用来源（编号 / 源文件 / 记录序号 / chunk 序号 / 英文原文；hybrid 模式显示 RRF 融合分），引用区同时显示检索模式和本轮命中的术语扩展（中文术语 → 英文检索词），并在显著位置显示“本系统仅用于课程教学与研究演示，不构成医疗诊断或治疗建议。”

## 7. 评估与对比实验

```bash
python evaluate.py --help
python evaluate.py --limit 5                                    # 小样本 smoke（每组 4 源 × 5 = 20 条）
python evaluate.py                                              # 验证集调参 + 八组测试集（每组 4 源 × 30/8）
python evaluate.py --reuse-val                                  # 复用已有 results/validation_tuning.json，不重跑验证集
python evaluate.py --groups baseline,rag_v1,ablation            # 只跑部分组
python plot_results.py                                          # 由已有真实结果文件重绘图表
```

- **分组**：Baseline（无检索）、RAG-v1（bge-m3 + dense + k=4）、RAG-v2（验证集调参后）、RAG-QE（dense k=4 + 中英术语扩展）、RAG-H（dense+BM25 RRF k=4 + 中英术语扩展）、RAG-HC（hybrid k=4 + 术语扩展 + 引用约束）、RAG-HM（hybrid k=4 + 术语扩展 + 引用约束 + 多轮检索上下文）、Ablation（bge-small-zh + 相同模板/相同 k）；
- **划分**：按数据源分层、固定 seed（默认 20261120）抽样，验证集只用于调参，测试集只报告最终结果；
- **翻译**：英文问题用固定 Prompt 翻成中文 query，结果缓存到 `cache/translate/`；阶段内看不到金标与检索结果；
- **多轮**：`Medical inquiry` 为真实多轮数据，按轮次顺序评估，每轮只使用此前历史；
- **指标**：准确率（固定 LLM judge，temperature=0）、引用 F1（silver/proxy 自动代理指标，micro P/R/F1）、幻觉率、拒答率、违规回答率；
- **输出**：`results/evaluation_results.csv`、`evaluation_details.jsonl`、`summary.md`、`experiment_config.json`，以及由真实指标生成的 matplotlib 曲线图（`plot_results.py` 可基于已落盘结果独立重绘）。

本次评估（测试集每组 20 条，验证集 36 条；生成与 judge 均为 `deepseek-flash[1M]`）：

| 组别 | 样本数 | 准确率 | 引用 F1 | 幻觉率 | 拒答率 |
|---|---|---|---|---|---|
| Baseline（直接回答） | 20 | 90.00% | N/A | 10.00% | 0.00% |
| RAG-v1（bge-m3 + dense k=4） | 20 | 5.00% | 0.8889 | 0.00% | 75.00% |
| RAG-v2（k=4 dense） | 20 | 10.00% | 0.8572 | 33.33% | 70.00% |
| RAG-QE（dense k=4 + 术语扩展） | 20 | 20.00% | 0.8421 | 28.57% | 65.00% |
| RAG-H（hybrid k=4 + 术语扩展） | 20 | 20.00% | 0.7500 | 11.11% | 55.00% |
| RAG-HC（hybrid k=4 + 术语扩展 + 引用约束） | 20 | 20.00% | 0.8276 | 12.50% | 60.00% |
| RAG-HM（hybrid k=4 + 术语扩展 + 引用约束 + 多轮检索上下文） | 20 | **25.00%** | 0.6923 | 14.29% | 65.00% |
| Ablation（bge-small-zh） | 20 | 10.00% | 0.6666 | 20.00% | 75.00% |

知识库只有个案病历，评测集里大量是通用心电知识，严格拒答模板下 RAG 组拒答率很高。这是本项目的主要发现：瓶颈在知识库覆盖，而不是检索管道或 top_k。术语扩展把 RAG-QE 的准确率从 RAG-v1 的 5% 提到 20%、拒答率从 75% 降到 65%；在此基础上，RAG-H 用 dense+BM25 的 RRF 混合检索把拒答率进一步降到 55%、幻觉率从 28.57% 降到 11.11%，引用召回从 0.8889 升到 0.9231，准确率保持 20%；代价是引用片段更多、引用精度从 0.8000 降到 0.6316（F1 0.7500）。RAG-HC 在生成 Prompt 中加入引用约束后，引用精度回升到 0.7500、F1 升到 0.8276（召回保持 0.9231），违规率从 15% 降到 10%；准确率仍为 20%，拒答率为 60%。RAG-HM 进一步启用多轮检索上下文，准确率提到 25%（5/20）、违规率降到 5%（1/20）；代价是拒答率升到 65%、引用 F1 降到 0.6923。详细分析见实验报告 §4、§5。

## 8. 硬件与运行说明

实测环境：

| 项 | 值 |
|---|---|
| CPU | Intel Core i5-11320H（4 核 8 线程） |
| 内存 | 16 GB |
| GPU | NVIDIA GeForce MX450，显存 2 GB（CUDA 11.2 驱动） |
| 设备与量化 | Embedding 在 CPU 运行；生成走 DeepSeek 官方 API，本地不加载权重、不启用 4bit |

> 2GB 显存不足以本地加载生成模型权重，本项目改用 DeepSeek API；向量编码在 CPU 完成。若需要完全本地部署，建议使用 12GB 以上显存。

## 9. 已知限制

1. 生成侧依赖 DeepSeek API，离线环境不可用；
2. CPU 编码速度有限：bge-m3 单进程 fp32 实测约 0.76 chunk/s（33,762 chunk 需约 12 小时），本项目用 2 分片 × 4 线程 + 断点续跑，墙钟约 7 小时（48,277 s，起速约 1.0 chunk/s、持续满载后降到 0.75 chunk/s）；bge-small-zh-v1.5 约 19.6 chunk/s（1,724.7 s）；
3. 评测集英文金标为长文本，准确率由 LLM judge 判定，存在自评偏差；
4. 引用 F1 使用 silver/proxy 口径（judge 判定 chunk 是否支持金标），并非人工金标；
5. 多轮检索只拼接上一轮用户问题，不包含助手回答和更早轮次；拼接上文也可能引入无关信息（测试中“我需要手术吗”一题因此由作答变为拒答）；
6. 知识库与评测集来自同一批心电记录的不同表述，已做精确/近似重合检查，但语义层面仍可能存在弱重叠；
7. 术语扩展依赖人工整理的对照表，未收录的口语表达不会触发扩展；扩展词也可能把检索引向“提到该术语但并非回答问题”的病历，需要在生成侧继续用引用约束；
8. 混合检索的 BM25 通道依赖扩展产生的英文词；管理、治疗等泛词可能带来“词面匹配但并非支持答案”的片段，RAG-H 的引用精度因此低于纯 dense 的 RAG-QE；RAG-HC 的引用约束把精度从 0.6316 提回 0.7500，但仍低于纯 dense 的 0.8000。

## 10. 复现流程

```bash
# 1. 准备环境
python -m venv <你的虚拟环境目录>/rag_nlp
<你的虚拟环境目录>/rag_nlp/Scripts/python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# 2. 放置模型到 models/bge-m3 与 models/bge-small-zh-v1.5
# 3. 配置密钥
set DEEPSEEK_API_KEY=你的密钥

# 4. 数据审计 + 建索引
python data_preprocess.py --audit-only
python data_preprocess.py --group both

# 5. 检索冒烟
python rag_chat.py --question "心电图提示左心室肥厚意味着什么？" --retrieval-only

# 6. 小样本评估
python evaluate.py --limit 5

# 7. 启动界面
python app.py
```
