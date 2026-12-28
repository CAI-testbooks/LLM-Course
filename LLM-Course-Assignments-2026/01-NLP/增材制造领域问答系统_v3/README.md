# 增材制造领域问答系统（本地 RAG）

面向增材制造（Additive Manufacturing）领域的中文问答系统：本地论文与公开资料入库 → 向量检索 → 本地大模型生成带引用的回答。

全流程本地运行，不依赖在线大模型 API。

## 1. 功能

- 覆盖全领域工艺：FDM/FFF、SLA/DLP/LCD、SLS、SLM/LPBF、DED/WAAM、粘结剂喷射、材料、缺陷、后处理、设计与仿真
- **工艺标签可配置**：改 `amrag/processes.json` 即可增删工艺、关键词和检索式，无需改代码
- **双数据通道**：本地 PDF/TXT/MD 文档 + 在线采集（Hugging Face 数据集、OpenAlex 论文摘要）
- 中英文提问，跨语言检索（中文问题可命中英文论文）
- **多轮追问改写**：把"那 SLA 呢"这类省略追问补全成完整问题再检索，并自动收窄工艺范围
- **会话状态**：显式记住当前工艺、当前话题和用户提出的排除项，问句里不再出现工艺名时也能延续话题
- 答案附带引用来源（文件名 / DOI / 段落号 / 相似度距离），界面可展开查看原文片段
- 证据不足时明确拒答，不编造实验数值和工艺参数：最近一条资料距离超过 `MAX_DISTANCE`（默认 0.55）直接拒答，不送模型
- **引用校验**：答案里的 `[n]` 会与实际送入的资料条数核对，出现越界编号或完全无引用时在界面告警
- **固定回答结构**：强制输出「结论 / 机理 / 影响因素 / 局限」四行，机理与影响因素每条必带资料编号，无出处的结论不许写
- **混合检索**：BM25（中文 2-gram）与向量检索做 RRF 融合，术语精确匹配更稳；MMR + 同源条数上限做去冗余
- **检索式扩展**：中文问题额外生成英文学术检索式，解决"中文问句喂给 BM25、英文语料命中不到词项"的问题
- Ollama 本地运行 Qwen（生成）+ BGE-M3（向量）+ Streamlit 网页界面

## 2. 目录结构

```
增材制造领域问答系统/
├─ app.py                  Streamlit 问答界面
├─ ingest.py               知识库构建脚本（本地文档 + 在线采集）
├─ eval.py                 评估脚本（检索指标 + 生成指标）
├─ eval_cases.json         评估用例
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
   ├─ store.py             向量存储与混合检索（sqlite + numpy + BM25）
   ├─ bm25.py              轻量 BM25 词法检索（中文 2-gram）
   ├─ keywords.py          工艺关键词匹配（英文按词边界）
   ├─ expand.py            检索式扩展（中→英学术检索式）
   ├─ citations.py         引用编号越界校验
   ├─ rewrite.py           多轮追问改写（省略问题补全）
   ├─ session.py           会话状态（工艺/话题/排除项的延续）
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

### 为什么按片段打工艺标签

早先按文档打标：`documents/SLA/` 下所有片段一律是 SLA。问题是综述里既有光固化收缩，也有 SLM 对比段落、陶瓷树脂和金属粉末介绍，整篇一个标签，于是"SLA 翘曲"检索照样会把讲金属设备的段落捞回来。

现在 `amrag/local_docs.py` 逐片段判定：

1. 目录指定的工艺在本段正文里出现 → 用目录工艺（`documents/SLA` 下的内容不因个别段落没提"光固化"就被改判）
2. 目录工艺没出现、但出现了别的结构性工艺 → 改判为该工艺（SLA 综述里的 SLM 对比段落不再被 SLA 检索命中）
3. 正文没提任何结构性工艺 → 继承目录工艺

`Material / Defect / Post / Design` 属于主题标签，只作附加标签，不参与主标签竞争。哪些工艺算"结构性"由 `processes.json` 的 `structural` 字段决定。

### 为什么要做检索式扩展

语料是英文论文，而 BM25 是词法检索。中文问句送进 BM25，tokenize 出来全是中文 2-gram，在英文语料上命中不到任何词项——混合检索等于退化成纯向量检索。

后果很具体：问"为什么 SLA 容易翘曲"，向量返回的是 `mask projection 曝光速度`、`hatch spacing 重叠` 这类"主题相邻"的段落，一段都没提 warping。而语料里其实有 35 段含 warping/shrinkage/distortion 的 SLA 内容，只是它们的向量距离在 0.43–0.61，比那些"整体主题最像"的段落（0.33）远得多。

`amrag/expand.py` 让模型把问题改写成 2 条英文学术检索式，与中文原问题一起送进检索。光靠 RRF 还不够——三路向量榜会把 BM25 的一票稀释掉，所以对"任一查询的 BM25 前 3 名"额外加一票（`_LEXICAL_BONUS`），并允许这类段落放宽距离阈值。

效果（18 条用例、14 个要点）：

| | 关闭扩展 | 开启扩展 |
|---|---|---|
| 要点检索到位 | 9/14 | **13/14** |
| 要点写进答案 | 8/14 | **12/14** |
| 要点带引用 | 8/14 | **12/14** |
| 要点覆盖 | 76.2% | **95.2%** |
| MRR | 0.824 | **0.931** |

代价是每条多一次模型调用（约 0.5 秒），且阈值与逐条筛选的语义分成了两层：拒答看"最相关的一条够不够近"，逐条筛选允许词法强命中放宽。

### 为什么要显式的会话状态

多轮对话里最该被记住的三件事是：当前在聊哪个工艺、当前话题是什么、用户说过不要涉及什么。这些东西如果每轮都让模型从 history 里重新推断，会有两个问题：

1. history 只带最近 3 轮，问到第 5 轮时第 1 轮的工艺名早被截掉了；
2. 工艺名是可以直接匹配的确定性信息，交给 3B 模型推断等于人为引入随机性。

所以 `amrag/session.py` 把状态显式存下来（`{process, focus, exclude, turns}`），改写时作为"早于历史、优先采信"的上下文注入，检索时作为工艺兜底。

状态兜底有一个必须遵守的前提：**只在问句确实像"延续"时才沿用**。判断条件是问句短（≤12 字）或带"那/呢/它/还有"这类衔接词，且没有提到别的结构性工艺。否则"SLA 翘曲…"之后接"那金属激光打印呢"，会被错误拉回 SLA——这个 bug 就是评估集跑出来的。

另一个坑：排除项（"不要涉及设备成本"）**不能**放进改写提示。它属于"回答时别说什么"，对"把问题补全"没有帮助，小模型会把状态回显成输出导致改写失败。排除项只在生成阶段作为约束注入，同时从检索语句里剥离——否则"设备成本"会被当成检索意图，把无关资料捞进来。

### 为什么要固定回答结构

生成模型是 3B 的小模型，用"请先给结论再讲机理"这种自然语言要求约束不住它：实测原始答案经常写成该工艺的通用介绍，机理段落和影响因素段落内容重复，还通篇"[1] 提到……"的转述腔。

改成强制四行标签后（`结论 / 机理 / 影响因素 / 局限`），配合一段只示范句式的格式示范，三个问题同时消失：

| | 改前 | 改后 |
|---|---|---|
| 四行格式完整率 | — | 16/16 |
| 段落重复 | 机理与影响因素几乎逐句相同 | 机理讲"为什么"，影响因素讲"哪些参数会改变它" |
| 引用标注 | 偶尔整条漏标 | 每条结论都带编号 |

小模型对"示例"的敏感度远高于对"规则"的敏感度，这也是为什么格式示范比再多写三条规则更有效。

**但示范本身有个坑**：最初示范用的就是增材制造的例子（层间收缩、翘曲），并标注了"禁止照抄其中任何结论"，3B 模型照样整段照抄——答案看起来有结论、有机理、有引用，实际与检索到的资料毫无关系，距离和引用校验都发现不了。现在的做法是把示范换成完全无关的领域（充电/电芯），一旦被照抄，内容会荒谬到一眼可辨；`eval.py` 还会逐条比对答案与示范的最长公共子串，超过 16 字就计入"照抄格式示范"。

### 为什么切块是 450 字符而不是 900

900 字符的块常混进两三个论点，向量被平均掉，"为什么"这类问题命中率明显偏低。降到 450（重叠 100）后同一问题的首条距离从 0.353 降到 0.333，且 top-3 能覆盖到不同来源。代价是段数翻倍（3421 → 7938），建库时间和 BM25 索引构建时间相应增加（后者 0.6 秒，只在首次查询时发生）。

改过 `CHUNK_SIZE` 或打标规则后必须用 `python ingest.py --local --reset` 重建：入库是按内容哈希 upsert 的，旧块不会被覆盖，只会和新块一起堆在库里。

如果只改了 `processes.json` 的 `keywords`（切块和文本都没变），不用重建索引，跑一次重打标即可，它只重写 metadata、不碰向量，几秒钟完成：

```powershell
python ingest.py --retag
```

输出会对比重算前后的主标签分布。注意关键词是在进程启动时读入的，所以必须在**独立进程**里跑（直接执行上面的命令就是），不要在同进程里改了 JSON 再调用。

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
python ingest.py --local --reset                  # 清空后重建（改过切块参数时用）
python ingest.py --retag                          # 只重算工艺标签，不重新向量化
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

## 8. 评估

`eval.py` + `eval_cases.json` 用一批固定用例做回归检查，避免"改一个坏另一个"。

```powershell
python eval.py                        # 只测检索，不调生成模型，约 3 秒
python eval.py --mode full            # 检索 + 生成 + 引用校验，约 30 秒
python eval.py --id sla-warp-ellipsis # 单条用例
python eval.py --no-hybrid --no-mmr   # 关掉混合检索与去冗余做对比
python eval.py --threshold 0.45       # 试不同阈值
```

用例字段：

| 字段 | 作用 |
|---|---|
| `turns` | 历史用户发言，按顺序还原成对话；用于多轮追问用例 |
| `query` | 本轮问题，可以是被省略的短句 |
| `process` | 检索时的工艺范围，`全部` 表示不限定 |
| `accept_docs` | 可接受的来源文档（文件名片段），任一命中即算对 |
| `reject_docs` | 不该出现的来源文档，命中即算跨工艺泄漏 |
| `must_say` / `must_not_say` | 答案必须覆盖 / 禁止出现的表述 |
| `points` | 结构化要点，每条给中英双语 `keys`，用来看要点卡在哪一层 |
| `should_reject` | 领域外问题，应当拒答 |

当前基线（18 条用例，7938 段语料）：

| 指标 | 结果 |
|---|---|
| Hit@5 | 100%（48 条可判定用例） |
| MRR | 0.815 |
| 跨工艺泄漏 | 2 条（均为多轮追问） |
| 拒答正确 | 4/6 |
| 引用有效 | 47/50 |
| 四行格式完整 | 50/50 |
| 照抄格式示范 | 0 条 |
| 要点检索到位 | 29/37 |
| 要点写进答案 | 30/37 |
| 要点带有效引用 | 28/37 |
| 要点覆盖 | 92.9% |
| 改写规则回退 | 0 条 |
| 检索耗时 | 0.37s／条；含生成 2.07s／条 |

要点的三层指标是判断"该不该微调生成模型"的依据：`检索到位 < 写进答案` 说明瓶颈在检索；`写进答案 < 带引用` 说明瓶颈在引用标注。加入检索式扩展前是 10 → 9 → 8，检索层丢了 4 个要点；加完后是 13 → 12 → 12，剩下的差距主要在生成层。

`--no-expand` 可以关掉检索式扩展做对比，要点召回会从 13/14 掉到 9/14。

扩到 54 条用例后的失败分布（37 个要点）：

| 类型 | 数量 | 典型例子 |
|---|---|---|
| 检索层缺失 | 8 | `slm-density` 找不到 energy density；`multi-turn-layer-thickness` 工艺被误判成 SLA |
| 资料有但没写 | 3 | `sla-warp` 的光固化收缩、`sls-recycling` 的力学性能 |
| 资料没有却写了 | 4 | `slm-porosity` 的抑制手段（模型用常识补） |
| 写了但无有效引用 | 2 | `sla-overcuring` 的过固化 |

两类拒答失败值得单独注意：`CNC 铣削的刀具磨损怎么监测`（距离 0.406）和`注塑成型的保压时间应该怎么设定`（0.413）都低于 0.50 阈值。原因是语料里的综述确实会拿 CNC、注塑做对比，向量距离天然很近。**这类"相邻工艺"问题靠距离阈值区分不了**，需要意图分类。

注意 `points.keys` 要给中英双语：语料以英文论文为主，只写中文关键词会把"检索已命中"误判成"没命中"。

`--no-state` 可以关掉会话状态做对比：MRR 从 1.000 掉到 0.972，说明状态确实在起作用（`anaphora-sizing` 这类"它会影响尺寸精度吗"的指代追问，没有状态时会偏到 SLS/FDM 的资料上）。

阈值 0.50 就是由这套用例标定的：相关命中在 0.22–0.44，领域外问题在 0.53–0.57。语料扩充后应重跑 `eval.py` 重新校准，不要沿用旧值。

需要注意这套用例判的是"有没有命中正确的论文"，不判"有没有命中正确的段落"，所以 Hit@5 已经接近上限，继续提升要靠更严格的用例（要求答案包含某个具体论点）。

## 9. 增删工艺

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

## 10. 当前状态与已知限制

| 项目 | 状态 |
|---|---|
| 知识库规模 | 7938 段（28 篇 FDM/SLA/SLS/金属增材综述，450 字符切块） |
| 检索距离（FDM/SLA 翘曲类问题） | 0.33–0.36，首条命中对应主题综述 |
| 单次问答耗时 | 首次约 19 秒（含模型加载），之后 3–5 秒 |
| 生成模型 | Qwen2.5-3B，尚未微调 |
| 多轮对话 | **部分实现**：省略追问经 `amrag/rewrite.py` 改写后检索，历史仍不进入生成上下文 |
| 长上下文（>32k） | **未实现**，当前拼接 top-k 片段 |
| 评估指标 | 已有 `eval.py` 基线（18 条用例），覆盖检索命中、跨工艺泄漏、拒答、引用、要点覆盖；尚无人工标注的相关性分级与幻觉率 |

## 11. 常见问题

**无法连接 Ollama**
确认服务在运行：`ollama list`；浏览器访问 `http://localhost:11434/api/tags`。

**`CUDA error: device kernel image is invalid`**
NVIDIA 驱动过旧，升级驱动；或用 `OLLAMA_LLM_LIBRARY=cpu` 强制 CPU。

**`pyarrow requires NumPy 2.0 or newer`**
依赖版本冲突，执行 `pip install "numpy<2" "pyarrow<18" "datasets<4"`。

**导入中途崩溃，退出码 `-1073741819`**
`0xC0000005` 段错误，通常是 C 扩展冲突。确认 `store.py` 已改为 sqlite 实现（不 import chromadb），且本地文档解析走子进程。

**检索结果不相关**
先看知识库规模是否过小；用 `search_documents` 单独测检索距离，正常应在 0.25–0.4。距离普遍 >0.5 说明语料与问题不匹配。若改过 `CHUNK_SIZE` 却没重建，新旧块会重复共存并互相抢排名，用 `python ingest.py --local --reset` 重建。

**检索结果混入其他工艺**
检查侧边栏"工艺范围"，以及该文档的 `process_all` 标签；若某个片段被误标，多半是关键词子串误命中（英文关键词必须按词边界匹配，见 `amrag/keywords.py`）。

**PDF 提取出乱码（`gid00035` 这类）**
缺少 `fonttools`，执行 `pip install fonttools`。

**扫描版 PDF 提取不到文本**
需要 OCR，当前不支持。可先用其他工具转成文字版 PDF。

## 12. 数据来源

- Hugging Face Datasets streaming：https://huggingface.co/docs/datasets/stream
- OpenAlex API：https://docs.openalex.org/
- Ollama：https://ollama.com/
- BGE-M3：https://huggingface.co/BAAI/bge-m3

本项目的本地文档来自公开综述论文，用于课程作业研究。正式发布时需注明原始论文出处与许可。

## 13. 说明

这是一个可运行的 RAG 工程骨架。当前版本侧重"本地文档 + 可靠检索 + 引用可溯源"，多轮对话只做到了"追问改写"一层（历史不送入生成），长上下文、微调与量化评估仍未实现，这些是后续迭代方向。若要用于研究或发表，仍需制定语料纳入标准、人工抽样审核、重复检测、答案溯源与许可审查。
