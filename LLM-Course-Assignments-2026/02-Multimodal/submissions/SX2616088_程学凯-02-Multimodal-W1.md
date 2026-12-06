# 方向 02 · 多模态视觉语言助手 —— 第 1 周进度：选题、分工与数据准备

| 项目 | 内容 |
|---|---|
| 提交方式 | 小组共同完成，每周提交一份独立进度文档，同一周内一组只交一份 |
| 小组成员 | 黄帅、程学凯、谭益豪 |
| 每人贡献 | 黄帅：选题、基座；程学凯：ChartQA 下载、校验、清洗与切分；谭益豪：环境与数据接口预研 |
| 提交人 | SX2616088 程学凯 |
| 周次 | 第 1 周（阶段一 · 数据准备） |
| 进度截止 | 2026-12-01 |
| 小组代码仓库 | https://github.com/Yun-hshs/sglang-vlm-budget |
| 固定版本 | https://github.com/Yun-hshs/sglang-vlm-budget/tree/phase1-v1.0.0 |

---

## 1. 选题与报名

- **方向**：02 图形图像及多模态综合作业。
- **题目**：基于 Qwen2.5-VL 的图表与短视频问答助教助手。
- **主任务**：数值图表推理（ChartQA）；高清图、多图、短视频为系统输入功能，单独验收，不计入 ChartQA 分数。
- **技术选型理由**：Qwen2.5-VL-7B-Instruct 同时支持图像与原生视频输入，可在同一模型内处理图文与时序问答；ChartQA 覆盖标题、图例、单值读取与计数、差值、排序，便于做可量化的 LoRA 消融。

## 2. 每人贡献

| 成员 | 本周实际完成的工作 | 对应仓库证据 |
|---|---|---|
| 黄帅 | 选定方向 02 与题目，确定 Qwen2.5-VL-7B 基座和总体架构；提供 RTX 5090 GPU 服务器与实验环境 | `reports/final-report.md` §1–2、`configs/` |
| 程学凯 | 固定 ChartQA 镜像 revision，完成 5 个分片的下载与 SHA-256 校验；实现清洗对齐、切分去重和跨切分图像泄漏检查，产出数据审计记录 | `scripts/fetch_chartqa_smoke.sh`、`fetch_chartqa_ablation.sh`、`vl_assistant/data.py`、`reports/ablation/data-audit.json` |
| 谭益豪 | 搭建 Python 3.12 环境与依赖，核对数据加载和聊天模板接口，完成 W2 基座推理的预研准备 | `requirements-baseline.txt`、`tests/test_data.py`、`vl_assistant/__init__.py` |

## 3. 数据准备（本周核心工作）

### 3.1 数据源与版本固定

| 项目 | 内容 |
|---|---|
| 数据集 | HuggingFaceM4/ChartQA（原始出处 vis-nlp/ChartQA，Findings of ACL 2022） |
| 镜像 revision | `b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5` |
| 分片数量 | 5 个 Parquet 分片，逐一校验上游公布的 SHA-256 |
| 原始媒体 | 不随代码分发；数据留在本地，下载与再分发条件分别核实 |

下载与校验入口：

```bash
cd 02-Multimodal/phase1-assistant
bash scripts/fetch_chartqa_smoke.sh        # 冒烟：train 一片 + val + test
bash scripts/fetch_chartqa_ablation.sh     # 消融：完整切分
```

### 3.2 清洗与对齐规则

1. 检查问题与答案非空，过滤无效记录；
2. 检查图像可解码性，损坏图直接拒绝并记录原因；
3. 图像做 EXIF 方向校正与 RGB 转换，统一为 PNG；
4. 用规范化后的 PNG 内容哈希检测**完全相同的图片**，按图哈希与问答做重复检测；
5. 先保留全部测试题，再从验证池排除与测试图像重叠的候选；训练候选与整个官方验证集、测试集做同样的图像筛查，优先从训练集移除冲突项以保持官方测试集可比；
6. 导出样本保留原始分片名与行 ID，图像路径绑定内容哈希，送入模型前重新核验；
7. 保留数字、单位、百分号等影响语义的内容，按聊天模板构建会话，有参考解法时才纳入步骤标注。

### 3.3 切分统计

| 切分 | 源记录数 Human / Augmented | 实验使用 Human / Augmented | 用途 |
|---|---:|---:|---|
| Train | 7,398 / 20,901 | 128 / 128 | 固定种子抽样，两组 LoRA 复用同一批 |
| Val | 960 / 960 | 64 / 64 | 排除 2 条与测试图像重叠记录后的池中分层抽样 |
| Test | 1,250 / 1,250 | 1,250 / 1,250 | 保留全部题目，按验证选点后统一运行 |

冒烟阶段每个切分按上游分片与行顺序取两类各 4 条有效样本；审计计数包含因配额已满而跳过的行。

### 3.4 泄漏检查与审计结论

- 导出的三份清单之间**无完全相同的图像哈希**；
- 不同题目可共用同一张图，测试集中这类题目予以保留；
- 近重复图表、标注偏差、基座预训练是否接触过这些数据**均未核实**，作为局限写入正式报告；
- 数据审计记录：`reports/ablation/data-audit.json`、`reports/baseline-smoke/data-audit.json`。

## 4. 本周问题与处理

| 问题 | 处理方式 |
|---|---|
| 服务器无法访问 Hugging Face 端点 | 在可访问的机器下载三个分片，再复制到 `data/raw/`，脚本仍校验 SHA-256 |
| 跨切分图像重叠 | 先固定测试集，再从 val / train 移除重叠图像候选，不动官方 test |
| 数据规模与算力矛盾 | 训练只抽 128+128 条，评测仍跑全量 2,500 题，避免用缩小测试集换取分数 |

## 附：证据索引

- 数据下载：`scripts/fetch_chartqa_smoke.sh`、`scripts/fetch_chartqa_ablation.sh`
- 清洗对齐：`vl_assistant/data.py`
- 数据审计：`reports/ablation/data-audit.json`、`reports/baseline-smoke/data-audit.json`
- 数据处理测试：`tests/test_data.py`
