# 中文医疗领域特定 RAG 问答系统（Medical Domain-Specific QA）

LLM-Course 2026 方向 01（NLP 综合作业）项目仓库。  
基于 **CMedQA** 中文医疗问答数据集，实现支持**长上下文（>32k tokens）**、**多轮对话**、**可解释引用溯源**与**不确定性拒答**的领域 RAG 问答系统，并采用「MVP 快速跑通 → 分阶段量化迭代」的路线持续优化。

---

## 1. 目录结构

```text
.
├── README.md                 # 环境配置、依赖安装与复现说明
├── .env.example              # 环境变量模板（复制为 .env 使用）
├── requirements.txt          # Python 依赖清单
├── configs/
│   └── config.yaml           # 模型、Embedding、检索与 RAG 全局配置
├── data/
│   └── samples/              # 轻量样例数据（raw/processed/vectorstore 不入库）
├── src/
│   ├── config.py             # 配置与环境变量加载器
│   ├── ingestion/            # 数据清洗、切分与元数据构建
│   ├── retrieval/            # Embedding、向量检索、BM25 与重排
│   ├── llm/                  # OpenAI 兼容 LLM 接入层（DeepSeek / 本地模型）
│   ├── rag/                  # RAG 核心编排服务
│   └── app/                  # Web Demo（MVP: Gradio → V4: FastAPI）
├── scripts/                  # 数据准备、评测、微调、Demo 启动脚本
├── tests/                    # 单元测试与冒烟测试
├── results/                  # 各版本实验评测输出与对比图表
└── report/                   # 最终实验报告
```

---

## 2. 环境配置与依赖安装

### 2.1 创建虚拟环境并安装依赖
建议使用 Python 3.10+（或兼容当前环境的 Python 3.9+）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2.2 配置环境变量
复制 `.env.example` 为 `.env`，并填入你的 DeepSeek API Key：

```bash
cp .env.example .env
# 编辑 .env，填写 DEEPSEEK_API_KEY
```

### 2.3 验证工程骨架
```bash
pytest -q
```

---

## 3. 全流程运行方式

1. **数据处理与建库**：
   ```bash
   python scripts/prepare_data.py
   # 常用参数: --kb-size 5000 --reset-index --skip-index
   ```
2. **启动 Web Demo（默认 FastAPI，兼容 Gradio）**：
   ```bash
   python scripts/run_demo.py                 # 默认 FastAPI: http://127.0.0.1:8000 (API 文档 /docs)
   python scripts/run_demo.py --framework gradio --port 7860
   ```
3. **Embedding 三路对比实验**：
   ```bash
   python scripts/compare_embeddings.py
   ```
4. **自动化评测**：
   ```bash
   python scripts/eval_rag.py --version v2-retrieval --in-domain-limit 30 --ood-limit 20 --output results/v2_retrieval.json
   ```
5. **长上下文压测**：
   ```bash
   python scripts/test_long_context.py --mode both
   ```
6. **LoRA 微调**：`python scripts/train_lora.py`

### 3.1 阶段实验指标对比（30 条领域内 + 20 条 OOD）

| 版本 | 字符 F1 (`accuracy_char_f1`) | 引用 F1 (`citation_f1`) | OOD 拒答率 | OOD 前置拦截率 | 幻觉率 | 平均延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0-baseline` | `0.1902` | `0.9633` | `100.0%` | `—` | `0.0%` | `1569.38 ms` |
| `v1-core` | `0.2199` | `0.9367` | `100.0%` | `75.0%` | `0.0%` | `1342.16 ms` |
| `v2-retrieval` | `0.2228` | `0.9689` | `100.0%` | `95.0%` | `0.0%` | `1493.53 ms` |
