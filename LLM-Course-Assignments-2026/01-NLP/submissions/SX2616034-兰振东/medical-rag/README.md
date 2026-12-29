# 医据：中文医疗领域 RAG 问答系统

作者：**SX2616034 兰振东**。课程方向：01-NLP。系统用于一般医疗知识学习，回答附可追溯原文；个人诊断、处方和用药调整请求会拒答。

组员：**BF2616002 鲍家坤**。

项目提供数据下载、清洗、向量数据库构建、可选 SFT/LoRA、推理、评估、长上下文验证和 FastAPI Web demo。全部实验结果来自实际执行回执；Colab GPU 和 LoRA 训练未计入本机已测结果。

## 本次实测

- 6,000 条官方训练集医疗 QA，覆盖 5,772 个不同问题。
- 23,881 份索引文档、23,976 个块，包括官方候选答案和 8 篇 WHO 中文事实清单。
- 固定 128 题 cMedQA2 测试子集：LSA Top-1 为 **28.13%**，BGE Top-1 为 **79.69%**。
- Qwen2.5-0.5B 实际接收 **33,796 tokens**，正确找回中间位置记录。65,536 为配置容量；一次针检验不等于全面长文本医疗评测。
- 问答、引用与拒答的完整结果见 [实验报告](SX2616034-兰振东-01-NLP.md) 和 `artifacts/`。

## 运行环境

本机验证环境：Windows 11、Python 3.12.7、16 GB 内存、Intel Iris Xe，无 NVIDIA GPU。使用 llama.cpp CPU 和 BGE ONNX int8。Python 3.10–3.12 推荐。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[onnx,dev]"
```

已有 Python 3.12 环境时，可使用 `requirements-cpu-lock.txt` 中的本机实际版本。可选模型和训练依赖：

```powershell
python -m pip install -e ".[models,train]"
```

## CPU 复现顺序

在项目根目录执行；Windows 推荐加 `-X utf8` 防止终端乱码。下载不需要付费模型 API。

```powershell
python -X utf8 -m scripts.download_data
python -X utf8 -m scripts.prepare_data --train-pairs 6000 --dev-size 64 --test-size 128
python -X utf8 -m scripts.download_models --encoder --runtime --llm --ranges
python -X utf8 -m scripts.build_index --config configs/baseline.json
python -X utf8 -m scripts.build_index --config configs/neural.json
python -X utf8 -m scripts.benchmark_retrieval --config configs/baseline.json --output artifacts/retrieval_lsa
python -X utf8 -m scripts.benchmark_retrieval --config configs/neural_dense.json --output artifacts/retrieval_bge_dense
python -X utf8 -m scripts.tune_retrieval
python -X utf8 -m scripts.benchmark_retrieval --config configs/tuned.json --output artifacts/retrieval_bge_tuned
```

原始数据仅下载到本地。cMedQA2 快照固定为 `85feb9278c3ae552c591205cbf3e828368c91f8f`，文件 SHA256 写入清单。WHO 页面会更新；保留本次缓存可进行相同数据复跑，重新下载应核对数据指纹。不能把分块数算成 QA 数。

网络缓慢时允许使用公开镜像，模型大文件仍按上游 SHA256 校验：

```powershell
python -X utf8 -m scripts.download_models --encoder --runtime --llm --ranges --hub https://hf-mirror.com
```

## 启动真实 LLM 和 Web demo

终端一启动 Qwen。0.5B 原生训练上下文为 32,768；下面通过 YaRN 扩展，扩展效果需实际验证。

```powershell
python -X utf8 -m scripts.start_llama --context 65536
```

终端二：

```powershell
python -X utf8 -m scripts.verify_long_context --config configs/local_llm.json
python -X utf8 -m scripts.serve --config configs/local_llm.json --port 8000
```

打开 [本地 Demo](http://127.0.0.1:8000)；接口说明位于 [FastAPI docs](http://127.0.0.1:8000/docs)。支持连续追问、补充 TXT/Markdown 材料、来源卡片和清空对话。模型服务不可用时返回错误，不会静默模拟 LLM 回答。

```powershell
python -X utf8 -m scripts.chat --config configs/local_llm.json "高血压患者一定会有明显症状吗？"
```

`configs/optimized.json` 使用明确标记的 **extractive diagnostic**，便于无模型调试；它不属于 LLM 实验结果。

默认引用模式由 Qwen 输出受 JSON Schema 约束的来源编号，再由程序逐字引用。保留 `NONE` 拒答选项。这是证据选择与确定性引用，不应称为自由文本医学推理。`configs/qa_baseline.json` 提供未约束自由生成对照。

## Colab 免费 T4

上传并打开 [Colab 附录](notebooks/SX2616034-兰振东-01-NLP-附录.ipynb)，选择 T4 GPU，再上传本作业代码 ZIP。Notebook 编译固定 llama.cpp 版本、下载固定 Qwen2.5-7B GGUF 分片，使用 Q8 KV 缓存和 64K YaRN 配置。它会重新建库、调参、测量实际长输入并展示 Web iframe。

**Notebook 输出为空，本次未在 Colab 执行。** 免费 GPU 是否可用由 Colab 决定；首次编译、下载和建库需要时间。代码同时保留 CPU 路径和未运行 GPU 路径的区分。

## 评估与可选训练

```powershell
python -X utf8 -m scripts.evaluate --config configs/qa_baseline.json --output artifacts/qa_baseline
python -X utf8 -m scripts.evaluate --config configs/qa_source_v3.json --output artifacts/qa_source_v3
python -X utf8 -m scripts.audit_verbatim --folder artifacts/qa_source_v3
python -X utf8 -m scripts.score_claim_audit --folder artifacts/qa_source_v3
python -X utf8 -m scripts.prepare_sft
# 在安装训练依赖、获得 CUDA GPU 后，任选执行；本次没有执行训练
python -X utf8 -m scripts.train_lora --model Qwen/Qwen2.5-1.5B-Instruct --qlora --epochs 1
python -X utf8 -m scripts.merge_lora --base-model Qwen/Qwen2.5-1.5B-Instruct
```

SFT 按问题 ID 分组切分，排除官方开发/测试问题和明显个体用药文本，训练损失只计算 assistant 响应 token。默认合成拒答示例为独立策略示例。

```powershell
python -X utf8 -m pytest
python -X utf8 -m ruff check .
python -X utf8 -m scripts.plot_results
python -X utf8 -m scripts.compile_report
```

指标定义：cMedQA2 Accuracy@1 等于 Hit@1；Hit@K 检查是否命中任一正确答案，Recall@K 计算全部正确答案被检索到的比例。WHO 功能集的准确率为指定关键事实匹配与拒答正确率。引用 F1 按文档及章节、可替代来源组计算。**黄金事实不一致率是代理指标，不是语义幻觉率。** 来源声明核查的方法和分母见报告。

基线重新执行后需要重新核查新回答，不能复用不匹配哈希的旧声明标签。`prepare_claim_audit.py` 只生成待标注包，`score_claim_audit.py` 核验全部显示回答的哈希后再汇总；不运行模型也可以对已保存输出核验。Colab 输出是新实验，应使用新目录保留。

## 目录与更新

```text
medical_rag/     数据、嵌入、SQLite-vec/FTS5、检索、上下文、推理、会话、指标、API
scripts/         下载、清洗、建库、调参、SFT/LoRA、推理、评估、部署、图表与报告
configs/         LSA、BGE、调参配置、自由生成、受约束引用及 7B 配置
benchmarks/      自建功能问题和官方划分抽样 ID；不分发完整原始问答
static/         Web 前端
notebooks/      Colab 附录
artifacts/      已执行指标、来源核查、数据指纹、图表及 Demo 截图
```

更新嵌入权重、模型路径或分块时，使用新的 `index_path` 重建索引；已有索引不会直接覆盖，`--force` 会保留旧目录。检索、阈值、prompt 可在 JSON 配置中更新。开发集选参数，测试集用于报告。新增实验应保留新配置、预测和指标，再通过真实 commit/PR 更新。

原始数据、完整逐题输出、模型权重和向量索引不提交到 GitHub，运行脚本可重新获取和构建。数据及模型权利说明见 [DATA_CARD.md](DATA_CARD.md)；AI 辅助说明见 [AI_DISCLOSURE.md](AI_DISCLOSURE.md)。

课程提交状态和 PR 描述见 [SUBMISSION_STATUS.md](SUBMISSION_STATUS.md) 与 [PR_DESCRIPTION.md](PR_DESCRIPTION.md)。提交代码仓库为 [RichardLanCode/LLM-Course](https://github.com/RichardLanCode/LLM-Course)，作业分支为 `assignment/01-nlp-sx2616034`。

课程提交：[PR #105](https://github.com/CAI-testbooks/LLM-Course/pull/105)，已创建，等待审核。
