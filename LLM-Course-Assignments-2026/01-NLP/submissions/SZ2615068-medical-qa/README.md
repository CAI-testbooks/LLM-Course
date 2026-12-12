# 医疗领域 RAG 问答系统

## 作者与方向

- 学号　SZ2615068
- 姓名　冒鑫焱
- 作业方向　01-NLP（自然语言处理）
- 项目与领域　医疗领域 RAG 问答系统，围绕成人高血压、糖尿病、心血管风险和模拟门诊开展中文多轮问答。

## 代码与 Demo

- 目标代码仓库　[CAI-testbooks/LLM-Course](https://github.com/CAI-testbooks/LLM-Course)，目标分支为 `main`。
- 提交代码仓库　[mao04-min/LLM-Course](https://github.com/mao04-min/LLM-Course)，作业分支为 `nlp/sz2615068-medical-qa`。
- 独立项目仓库　[mao04-min/medical-rag-qa](https://github.com/mao04-min/medical-rag-qa)
- 课程 PR　[CAI-testbooks/LLM-Course #136](https://github.com/CAI-testbooks/LLM-Course/pull/136) · [查看代码改动](https://github.com/CAI-testbooks/LLM-Course/pull/136/files)
- 本次代码目录　[LLM-Course-Assignments-2026/01-NLP/submissions/SZ2615068-medical-qa/](https://github.com/mao04-min/LLM-Course/tree/nlp/sz2615068-medical-qa/LLM-Course-Assignments-2026/01-NLP/submissions/SZ2615068-medical-qa)
- Demo　按 README 启动模型和 FastAPI 后，在本机访问 [http://127.0.0.1:8000](http://127.0.0.1:8000/)。[运行说明](./README.md#在本机运行)
- Demo 截图　[中文文献查阅](./results/library-demo.png) · [连续追问](./results/iteration-demo.png) · [一次提问分项引用](./results/iteration-multi.png) · [模拟门诊原文定位](./results/fusion-demo.png)
- 报告　[SZ2615068-冒鑫焱-01-NLP.md](../SZ2615068-冒鑫焱-01-NLP.md)
- 迭代日志　[SZ2615068-冒鑫焱-01-NLP-迭代日志.md](../SZ2615068-冒鑫焱-01-NLP-迭代日志.md)
- 附录　[评测题集](./eval/) · [逐题结果与实验曲线](./results/)

本次为 2026 年 NLP 综合作业的进度更新，通过个人 Fork 向课程仓库提交。独立仓库提供完整代码、复现步骤和实验报告。

## 数据、方法与评估

- 问答数据　从 cMedQA2、华佗知识图谱问答和华佗医学百科问答读入 1,258,864 条训练记录，清洗去重后入库 **1,065,049 对**。3 万对向量检索样本不重复计入总量。[建库统计](./results/questions.json)
- 引用资料　[141 份不同来源](./sources/README.md)包含 3 份国家卫生健康委文件和 138 篇世界卫生组织中文实况报道。支持 60 条精选要点和 4,317 个原文段落的检索。模拟门诊另有 2 份教学制度，共 11 段。
- 检索与模型　使用 SQLite FTS5 匹配相似问法，结合字符 TF-IDF、BM25 与 Qwen3-0.6B 选择依据。研究问答只辅助检索，健康教育陈述和原文摘录可追溯到发布机构。原始问答、网页缓存、数据库和模型权重保留在本机。
- 多轮对话　保存最近 12 轮提问与引用记录。精选要点模式每轮最多处理 3 个子问题，分别列出结论、补充说明与出处。文献模式支持选择标题并连续追问。证据不足时澄清或拒答，个人诊断与调药交由医生评估。
- 长文验证　网页接口实际提交 34,267 tokens，正确选中控盐追问的出处。另将同一任务的证据置于开头、中间和末尾，三次各输入 34,226 tokens，均命中。[接口记录](./results/iteration-long.json) · [位置测试](./results/iteration-positions.json)
- 对话表现　5 组共 20 轮补充对话同时选对回答方式和引用的轮数从 9 增至 19，其中追问从 7/15 增至 14/15。另有 18 轮文献查阅题，全部匹配预期文献与章节。这些小样本只反映课程任务表现。[逐轮结果](./results/iteration-final.json) · [文献验证](./results/library-check.json)
- 检索局限　同一组 100 道 cMedQA2 官方测试题中，TF-IDF 正确候选排在第一位的题数从 59 降到 57。该对照比较 6,000 对与 30,000 对向量样本，不衡量百万问答索引上的开放问答正确率。

![查阅世卫组织中文资料并在同一主题下追问](./results/library-demo.png)

### 可以这样试

| 想验证的能力 | 在页面里依次输入 |
|---|---|
| 文献查阅 | 切换到“世卫组织中文资料”，问“哮喘是什么？” → “它有哪些症状？” → 点右侧来源链接核对 |
| 省略主题继续问 | “成年人一天能吃多少盐？” → “那生抽也得算进去吗？” → “包装上的钠怎么换算？” → “还有呢？” |
| 一次问两点 | “血压测量时袖带怎么绑，手臂放多高？” → 分别点两条回答旁的编号 |
| 切换咨询人群 | “我爸在家怎么测血压？” → “换成小朋友呢？” → “回到我爸，复诊带什么？” |
| 模拟门诊 | 切换到“模拟医院服务制度”，问“预约可以提前多久？” → “那取消呢？” |

通过主题筛选和“换一组”可浏览 8 个主题下的 60 个示例。建议问题会随回答更新。切换资料库或点击“重新对话”会清空当前提问和引用历史。

### 融合与数据来源

健康教育模式采用向量检索、BM25 字符匹配与 Qwen 证据选择。模拟门诊模式保留 WorkBuddy 项目 `e765e21` 中的 D01、D07 两份教学文档，以及章节、行号和字符区间，供页面定位原文。5,200 条模板变体未计入医疗语料规模。[模拟制度](./service_corpus.json) · [混合检索](./hybrid.py) · [健康教育资料及出处](./evidence.js)

## 在本机运行

实测环境为 Windows x64、Python 3.12、RTX 5060 Laptop GPU（8 GB）、llama.cpp b13043 Vulkan。工作目录为本 README 所在目录。首次运行需要下载约 610 MiB 模型文件、运行器、cMedQA2 原始压缩包、华佗两个子库和公开资料。建议预留 6 GB 磁盘空间。需要 curl、Python 3.12 和带 FTS5 trigram 的 SQLite。默认仅本机访问。**从旧版升级时，请先停止网页服务，重新运行第 1 步的建库命令，再启动网页。** 旧库不含新增要点，系统会检查资料版本。

1. 在 PowerShell 中准备 Python 环境和索引。

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python -m pip install -r requirements.txt
   .\.venv\Scripts\python corpus.py
   .\.venv\Scripts\python qa_library.py
   .\.venv\Scripts\python build_references.py
   ```

2. 在同一目录的另一个 PowerShell 中启动模型，保持窗口运行。脚本会核验模型和运行器的 SHA-256。

   ```powershell
   .\start-model.ps1
   ```

3. 在第一个窗口启动网页服务，再打开 [本机 Demo](http://127.0.0.1:8000/)。

   ```powershell
   .\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```

建库完成后，“成人慢病与健康教育”旁会显示 1,065,049 对问答、141 份资料与 60 条精选要点。下拉选择“世卫组织中文资料”可浏览 138 篇实况报道。若只看到精选要点，请检查后两个建库步骤是否成功，并重启网页服务。

先问“我爸有高血压，平时吃饭要注意什么？”，再问“那酱油也算吗？”。点引用编号可查看资料名、章节和原文链接。网页可展开“附加长文资料”，每轮的“查看本轮处理”会显示模型服务实际接收的 token 数。两个服务窗口可用 Ctrl+C 关闭。

双击 `index.html` 可以运行保留的离线交互样例。课程的模型推理和实验通过 FastAPI 或命令行入口完成。离线模式仅演示证据浏览和基础关键词匹配，不运行 Qwen。

### 已有 llama.cpp 或其他操作系统

实测模型为 `Qwen/Qwen3-0.6B-GGUF` 的 Q8_0 文件。其他平台可使用相同构建版本的 llama-server，指定 `-m <模型路径> --alias medical-qwen --port 18461 -c 40960 -np 1 -ngl 99 -fa on --reasoning off --no-context-shift`。后端可通过 `QA_BASE_URL`、`QA_MODEL` 更改模型地址和别名。长文实验另用 llama.cpp 的 `/tokenize` 和 `/detokenize` 接口。[官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)

## 数据、训练与推理

| 脚本 | 写入本机缓存 | 内容与核验方法 |
|---|---|---|
| [corpus.py](./corpus.py) | `medical.sqlite` | cMedQA2 训练正例中选取 30,000 对，按 320 字符、32 字符重叠分块，和 60 条精选要点拟合字符一元、二元 TF-IDF。保留稀疏向量以计算余弦相似度 |
| [qa_library.py](./qa_library.py) | `questions.sqlite` | 合并三个来源的训练问答，规范化题面、跨库去重并剔除保留集同题。SQLite FTS5 为问题建立三字符索引，答案留在本机，不传给模型或网页 |
| [build_references.py](./build_references.py) | `references.sqlite` | 按[来源清单](./sources/who.json)提取正文、章节和日期，合并短列表并核对段落 SHA-256，生成[可点击资料目录](./sources/README.md) |

[下载脚本](./download_library.py)固定华佗数据版本并校验文件。世卫组织可能修订网页，发现正文指纹变化时，脚本保留旧库并在 `.cache/changed-references.json` 写入待核对清单。复现时需使用相同版本的资料。请遵守 [cMedQA2 研究用途说明](https://github.com/zhangsheng93/cMedQA2)、[华佗数据说明](https://github.com/FreedomIntelligence/Huatuo-26M)及各发布机构的使用条款。

- **推理**：`rag.py` 和 `dialogue.py` 为网页和命令行提供相同的推理逻辑。优化版解析前文对象和人群、补充省略的主题、扩展同义词、筛选并排序指南段落。Qwen 从候选段落编号或拒答项中作出选择。系统显示预先与指南对应的陈述，因此回答内容、章节和链接能一起核查。社区问答的原始内容和模型二进制只在本机缓存中保存。
- **命令行示例**：`python rag.py "那酱油也算吗？" --history "我爸平时吃饭要注意什么"`。加 `--background-file 文件.txt` 传入 UTF-8 资料。输出中可见检索到的编号、实际模型输入长度和采用的引用。
- **可选 LoRA**：另设 Python 环境，安装与显卡兼容的 PyTorch 2.6+、`transformers==4.52.4 peft==0.15.2 accelerate==1.7.0`，先建好库，再执行 `python train_lora.py --model Qwen/Qwen3-0.6B --samples 128 --seed 2026`。脚本使用训练集正负候选进行监督学习，遮蔽提示词损失，保存适配器到 `.cache/lora`、合并权重到 `.cache/merged`。本次报告实测采用原始量化权重；LoRA 脚本为可选实验。

## 复现实验

建库并启动两个服务后，在项目目录运行以下命令。PowerShell 中的 `$py` 指向第 1 步的虚拟环境。Node.js 18 以上版本可运行额外的浏览器脚本自检。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py evaluate_iteration.py
& $py check_library.py
& $py evaluate.py --suite cmedqa
& $py long_context.py
& $py long_context.py --api-url http://127.0.0.1:8000
& $py -m pip install matplotlib==3.10.3
& $py plot_results.py --iteration
& $py -m unittest -q test_dialogue
node check.cjs
```

要重测扩充前的同题表现，请单独检出旧项目，避免替换当前工作目录或数据库。已有的 [对照结果](./results/iteration-before.json) 可直接用于绘图。

```powershell
git clone https://github.com/mao04-min/medical-rag-qa.git ../medical-rag-baseline
git -C ../medical-rag-baseline checkout --detach 220c4ba37068cd4b6346f992ab7eb96c2860150e
& $py ../medical-rag-baseline/corpus.py
& $py evaluate_iteration.py --previous ../medical-rag-baseline
```

### 本次迭代

| 文件 | 可核查内容 |
|---|---|
| [统一迭代日志](../SZ2615068-冒鑫焱-01-NLP-迭代日志.md) · [报告](../SZ2615068-冒鑫焱-01-NLP.md) | 数据选择、关键改动、错误和局限 |
| [全量问答统计](./results/questions.json) · [文献统计](./results/references.json) · [向量子集](./results/corpus.json) | 数据来源、过滤数量、索引大小与去重口径 |
| [60 轮开发题](./eval/conversations.json) · [24 轮口语题](./eval/transfer.json) · [20 轮补充题](./eval/additional.json) | 各组顺序回放，追问沿用模型实际选中的证据 |
| [原融合版](./results/iteration-before.json) · [当前版本](./results/iteration-final.json) · [对照图](./results/iteration-followups.png) | 行为与引用、误拒和逐轮预测 |
| [文献查阅题](./eval/literature.json) · [验证记录](./results/library-check.json) | 18 轮文献与章节核验，另检查三个问答来源是否参与检索 |
| [cMedQA2 候选排序](./results/cmedqa-expanded.json) · [对比曲线](./results/iteration-comparison.png) | 固定测试题排名和初次口语测试结果 |

`evaluate_iteration.py` 生成 `iteration-final.json`。中间版本的 [首次结果](./results/iteration-after.json) 和 [修正后记录](./results/iteration-replay.json) 保留供核对。7 项 Python 单元测试和 Node 脚本自检均可脱离模型运行。

### 历史实验

下表保留旧版 6,000 对问答的实测结果。复现历史数据请在上面的旧版目录中按原 README 操作。在当前目录运行旧策略的 `evaluate.py --suite dialogues` 或 `--suite fusion` 将使用新索引，并保存为 `replay-*.json`。

| 文件 | 可核查内容 |
|---|---|
| [语料统计](results/corpus-v1.json) | 训练/测试划分、清洗后条数、切块数及索引规模 |
| [开发题](eval/cases.json) · [开发结果](results/development.json) | 基线、首次优化和修正后的版本，包括首次优化的退化 |
| [验收题](eval/heldout.json) · [逐题输出](results/dialogues.json) | 同一冻结题集上的行为、引用、正确性和实际输入长度 |
| [发布版回归](results/release-regression.json) | 在验收后补充口语儿童称谓，再用同一批题检查影响 |
| [cMedQA2 结果](results/cmedqa.json) | 随机种子、官方测试题编号和每个正确候选的首个排名 |
| [长文结果](results/long_context.json) | 真实背景、证据位置、实际输入长度、预测编号和耗时 |
| [实验图](results/comparison.png) | 官方数据候选召回曲线与端到端问答指标 |
| [同题融合对照](results/fusion-guide.json) | 34 道指南回归题，上一发布版和融合版均为 31/34 |
| [服务制度验证](results/fusion-service.json) | 12 道功能回归，覆盖原文选择、越界拒答及追问 |
| [融合版长文](results/fusion-long.json) | 经 FastAPI 提交长文和历史，记录首次选择、复核和最终引用 |

原始压缩包、数据库、模型权重和运行器存放在 `.cache/`，可按上面的脚本重建。实验报告与迭代日志位于上一级 submissions 目录。[查看报告](../SZ2615068-冒鑫焱-01-NLP.md)

课程作业的更新沿用 [PR #136](https://github.com/CAI-testbooks/LLM-Course/pull/136)，无需另开 PR。
