# 增材制造领域问答系统（本地 RAG）

面向增材制造（Additive Manufacturing）领域的中文问答系统：本地论文与公开资料入库 → 向量检索 → 本地大模型生成带引用的回答。

全流程本地运行，不依赖在线大模型 API。

## 1. 功能

- 覆盖全领域工艺：FDM/FFF、SLA/DLP/LCD、SLS、SLM/LPBF、DED/WAAM、粘结剂喷射、材料、缺陷、后处理、设计与仿真
- **工艺标签可配置**：改 `amrag/processes.json` 即可增删工艺、关键词和检索式，无需改代码
- **双数据通道**：本地 PDF/TXT/MD 文档 + 在线采集（Hugging Face 数据集、OpenAlex 论文摘要）
- 中英文提问，跨语言检索（中文问题可命中英文论文）
- 答案附带引用来源（文件名 / DOI / 段落号 / 相似度距离），界面可展开查看原文片段
- 证据不足时明确拒答，不编造实验数值和工艺参数
- Ollama 本地运行 Qwen（生成）+ BGE-M3（向量）+ Streamlit 网页界面

## 2. 目录结构

```
增材制造领域问答系统/
├─ app.py                  Streamlit 问答界面
├─ ingest.py               知识库构建脚本（本地文档 + 在线采集）
├─ requirements.txt
├─ .env.example            配置模板（复制为 .env）
├─ documents/              本地文档目录，按工艺分子目录
│  ├─ FDM/*.pdf            ← 目录名会作为工艺标签
│  └─ SLA/*.pdf
├─ data/                   预留目录
├─ chroma_db/              向量库（sqlite，自动生成，不入版本控制）
└─ amrag/
   ├─ config.py            读取 .env 与工艺配置
   ├─ processes.json       工艺标签 + 关键词 + 检索式（可自由增删）
   ├─ ollama_client.py     Ollama /api/embed 与 /api/chat 封装
   ├─ online_sources.py    Hugging Face + OpenAlex 采集
   ├─ local_docs.py        本地文档解析、清洗、切块
   ├─ store.py             向量存储与检索（sqlite + numpy）
   └─ rag.py               检索结果拼装 + 生成回答
```

## 3. 技术选型说明

### 为什么不用 ChromaDB

项目初期使用 ChromaDB 作为向量库，在实际环境（Windows 11 + Python 3.12）中遇到两个无法绕过的问题：

| 版本 | 问题 |
|---|---|
| ChromaDB 1.5.9（Rust 后端） | 写入成功但 HNSW 索引不落盘，进程退出后索引丢失，再次打开报 `Error loading hnsw index` |
| ChromaDB 0.5.23（hnswlib） | 与 pyarrow、pypdf 的 C 扩展在同一进程内组合会触发段错误 `0xC0000005` |

因此改为自实现向量存储（`amrag/store.py`）：

- **存储**：sqlite，一张表保存 `id / document / metadata / vector(float32 blob)`
- **检索**：进程内把向量加载为 numpy 矩阵（已 L2 归一化），查询时 `matrix @ query` 一次点积完成全量余弦相似度计算，`np.argsort` 取 top-k
- **性能**：1212 条 × 1024 维约 5 MB，单次检索耗时几毫秒；数据量到十万级仍可接受

这个方案没有 C 扩展依赖，不会有索引损坏或段错误，而且检索结果是精确的（暴力检索），不存在 HNSW 近似误差。对外接口与 ChromaDB 版完全一致（`add_documents` / `search_documents` / `get_collection().count()`），业务代码无需改动。

### 为什么 PDF 解析要放在子进程

pypdf 与向量库相关的 C 扩展在同一进程内共存时会触发段错误。`ingest.py` 因此通过 `subprocess` 调用 `python -m amrag.local_docs <out.json>` 完成解析，解析进程退出后再由主进程写库，避免内存中的 C 扩展冲突。

### 依赖版本约束

`numpy<2` 与 `datasets<4` 是必要的上限约束：

- `numpy 2.x` 与部分 C 扩展 ABI 不兼容，运行时会报 `pyarrow requires NumPy 2.0 or newer` 或直接段错误
- `datasets 4.x` 强制要求 `pyarrow>=21`，而 `pyarrow>=21` 又强制要求 `numpy>=2`，三者形成死循环

当前验证通过的组合：`numpy 1.26.4` + `pyarrow 17.0.0` + `datasets 3.6.0`。

## 4. 安装 Ollama

1. 下载安装：https://ollama.com/download

2. 拉取模型：

```powershell
ollama pull bge-m3          # 向量模型，约 1.2 GB，必需
ollama pull qwen2.5:3b      # 生成模型，约 1.9 GB
# 显存充足可换 qwen2.5:7b（约 4.7 GB），质量更好但更慢
ollama list
```

3. 修改 `.env` 中的 `LLM_MODEL` 与已拉取的模型名一致（默认 `qwen2.5:3b`）。

Ollama 默认监听 `http://localhost:11434`，需保持后台运行。

> **GPU 驱动要求**：Ollama 的 CUDA kernel 需要较新的 NVIDIA 驱动。驱动过旧（如 546.30）会报 `CUDA error: device kernel image is invalid`。升级到 621.24 后正常。若暂时无法升级，可设置环境变量 `OLLAMA_LLM_LIBRARY=cpu` 强制 CPU 推理，速度约为 GPU 的 1/10。

## 5. 创建环境

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

若 PowerShell 禁止激活脚本：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

> 安装后若 `streamlit` 命令不可用，用 `python -m streamlit run app.py` 代替，或直接用 `.\.venv\Scripts\python.exe -m streamlit run app.py`。

## 6. 构建知识库

### 6.1 本地文档（推荐，质量最高）

把 PDF/TXT/MD 放进 `documents/`，按工艺分子目录——**目录名会直接作为工艺标签**：

```
documents/
├─ FDM/
│  ├─ FDM翘曲与残余应力综述.pdf
│  └─ FDM工艺参数优化综述.pdf
└─ SLA/
   └─ SLA工艺与系统综述.pdf
```

```powershell
python ingest.py --local                          # 导入 documents/ 全部文档
python ingest.py --local --process FDM            # 只导入 FDM
python ingest.py --local --documents D:\papers    # 指定其他目录
```

处理流程：PDF 文本提取 → 清洗（合并断行、过滤字体解码乱码）→ 截掉文末参考文献 → 按 900 字符切块、150 字符重叠 → 向量化入库。

### 6.2 在线采集

```powershell
python ingest.py --hf --hf-limit 300                        # Hugging Face 数据集（流式）
python ingest.py --openalex --process FDM --openalex-per-query 20   # OpenAlex 论文摘要
python ingest.py --all                                      # 全部来源
python ingest.py --list-processes                           # 查看工艺标签
```

参数：

- `--hf-limit`：每个数据集配置最多读取多少条
- `--openalex-per-query`：每个检索式最多获取多少篇论文
- `--process`：只采集指定工艺，可重复，默认全部

### 6.3 说明

- 重复导入按内容哈希 `upsert`，不会堆积重复数据
- 本地文档解析与在线采集可以分开执行，也可以 `--all` 一次完成
- OpenAlex 免费 API 有限流，触发时返回 429 并给出 `Retry-After`，代码会自动退避重试（3s 起，最多 5 次）；若配额耗尽需等待或更换网络

## 7. 启动问答界面

```powershell
python -m streamlit run app.py
```

浏览器打开 `http://localhost:8501`。侧边栏可切换工艺范围、调整检索条数、查看知识库记录数和 Ollama 连接状态。

示例问题：

- FDM 打印过程中翘曲的主要原因是什么？
- SLA 后固化对树脂力学性能有什么影响？
- LPBF 中孔隙缺陷如何形成、如何抑制？
- How does powder recycling affect SLS part quality?

## 8. 增删工艺

编辑 `amrag/processes.json`：

```json
{
  "key": "WAAM",
  "name": "电弧增材制造",
  "priority": 90,
  "keywords": ["waam", "wire arc additive", "电弧增材"],
  "queries": ["wire arc additive manufacturing residual stress microstructure"]
}
```

| 字段 | 作用 |
|---|---|
| `key` | 唯一标识，写入元数据，也是 `--process` 和界面下拉框的取值 |
| `name` | 界面显示名，也支持在 `--process` 中直接填写 |
| `priority` | 关键词命中数相同时的判定优先级（越大越优先） |
| `keywords` | 给采集内容打标签（小写子串匹配） |
| `queries` | OpenAlex 检索式 |

改完重新运行 `ingest.py` 即可生效。

## 9. 当前状态与已知限制

| 项目 | 状态 |
|---|---|
| 知识库规模 | 1212 段（10 篇 FDM/SLA 综述论文） |
| 检索距离（FDM 翘曲类问题） | 0.29–0.39，首条命中对应主题综述 |
| 单次问答耗时 | 首次约 19 秒（含模型加载），之后 3–5 秒 |
| 生成模型 | Qwen2.5-3B，尚未微调 |
| 多轮对话 | **未实现**，每轮独立检索 |
| 长上下文（>32k） | **未实现**，当前拼接 top-k 片段 |
| 评估指标 | **未实现**（准确率、引用 F1、幻觉率） |

## 10. 常见问题

**无法连接 Ollama**
确认服务在运行：`ollama list`；浏览器访问 `http://localhost:11434/api/tags`。

**`CUDA error: device kernel image is invalid`**
NVIDIA 驱动过旧，升级驱动；或用 `OLLAMA_LLM_LIBRARY=cpu` 强制 CPU。

**`pyarrow requires NumPy 2.0 or newer`**
依赖版本冲突，执行 `pip install "numpy<2" "pyarrow<18" "datasets<4"`。

**导入中途崩溃，退出码 `-1073741819`**
`0xC0000005` 段错误，通常是 C 扩展冲突。确认 `store.py` 已改为 sqlite 实现（不 import chromadb），且本地文档解析走子进程。

**检索结果不相关**
先看知识库规模是否过小；用 `search_documents` 单独测检索距离，正常应在 0.2–0.4。距离普遍 >0.5 说明语料与问题不匹配。

**PDF 提取出乱码（`gid00035` 这类）**
缺少 `fonttools`，执行 `pip install fonttools`。

**扫描版 PDF 提取不到文本**
需要 OCR，当前不支持。可先用其他工具转成文字版 PDF。

## 11. 数据来源

- Hugging Face Datasets streaming：https://huggingface.co/docs/datasets/stream
- OpenAlex API：https://docs.openalex.org/
- Ollama：https://ollama.com/
- BGE-M3：https://huggingface.co/BAAI/bge-m3

本项目的本地文档来自公开综述论文，用于课程作业研究。正式发布时需注明原始论文出处与许可。

## 12. 说明

这是一个可运行的 RAG 工程骨架。当前版本侧重"本地文档 + 可靠检索 + 引用可溯源"，尚未实现多轮对话、长上下文、微调与量化评估，这些是后续迭代方向。若要用于研究或发表，仍需制定语料纳入标准、人工抽样审核、重复检测、答案溯源与许可审查。
