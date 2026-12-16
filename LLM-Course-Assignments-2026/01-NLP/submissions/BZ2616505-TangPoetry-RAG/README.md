# 基于RAG的唐诗原文与出处问答系统

TangPoetry-RAG 是南京航空航天大学《大模型原理与技术》2026年秋季学期课程综合实践项目（方向01-NLP）。

## 项目目标

构建面向唐诗原文、题名、作者署名和文献出处的中文领域特定RAG问答系统。系统以可追溯知识数据为基础，逐步实现文档构建、分块、Embedding、向量与混合检索、开源大模型问答、多轮长上下文、引用核验、不确定性拒答及Web Demo。

项目不把“文本相同”直接等同于“历史作品相同”，也不把数据源中的作者字段直接当作经过文献考证的真实作者结论。

## 当前工程状态（截至2026-12-16）

### V1.0：来源数据统一导入基线

已完成三个来源数据集的统一导入和基础数据治理。当前统计口径如下：

| 数据对象 | 记录数 | 含义 |
|---|---:|---|
| SourceDataset | 3 | OpenQTS、chinese-poetry B1、B2 |
| SourceRecord | 149,010 | 原始来源顶层记录 |
| SourceOccurrence | 149,208 | 从来源记录抽取的来源文本单元 |
| TextVersion | 298,416 | 原文及既有匹配规范化文本版本 |
| WorkCandidate | 107,180 | 算法生成的候选作品簇 |
| 五类JSONL合计 | 703,817 | 不是独立唐诗作品总数 |

来源记录、来源文本单元和候选簇是不同的数据对象，不能将记录数或候选簇数直接解释为已确认的作品数量。

### V1.1：知识规范化与结构化基线

已建立19个Draft 2020-12 JSON Schema，并完成V1.1 Schema Pack V0.2工程化封装，包含安装说明、契约校验器、Package Manifest和10项自动化单元测试。

当前已经生成4类V1.1 JSONL数据：

| 数据对象 | 记录数 |
|---|---:|
| CandidateMembership | 149,028 |
| NormalizationProfile | 3 |
| NormalizationRule | 5 |
| NormalizationResult | 149,208 |
| 合计 | 298,244 |

使用更新后的分层目录兼容校验器进行真实数据审计，结果为：

- V1.0数据文件加载：5/5；
- V1.1数据文件加载：4/19；
- V1.1记录检查：298,244；
- Schema检查：19；
- Errors：0；Warnings：0；Info：15；
- 状态：PASSED。

**PASSED仅表示本轮已生成的4类V1.1数据通过当前契约审计，不表示19类V1.1数据已经全部生成。** 其余15类数据对象仍待建设。

Schema Pack的10项单元测试全部通过；两个校验器通过Python语法检查。Package Manifest列出的27个文件均已进行SHA-256核验，校验器文件大小元数据已同步修正。

### M3.3.4：来源文本质量与候选引用只读审计

审计报告：`reports/quality/m3_3_4_source_quality_candidate_reference_20261215_205559.json`。

本次针对180条目标来源文本单元执行只读审计：

- 176条被分类为仅含标点，4条为空；
- 155条缺少题名；
- 180条均未发现Candidate指针；
- 目标记录对应的CandidateMembership为0；
- 候选范围内发现7条Membership记录，但均不属于这180条目标记录；
- 8类来源链路检查均为180/180通过。

该脚本没有修改原始来源数据或V1.0/V1.1 JSONL，没有自动创建Membership、合并作品或写入候选裁决。上述180条记录应进入根因复核，不得仅凭数量或相似文本强制补建作品关系。

### 当前尚未完成的功能

截至本版本，尚未完成全部V1.1结构化实体数据、RAGDocument构建、Embedding、向量数据库、检索与重排、开源LLM问答、多轮长上下文验证、不确定性拒答、实验对比及Web Demo。后续报告只将真实运行并留有证据的功能标记为已完成。

## 核心设计约束

1. **V1.0只读**：原始来源记录、来源载荷及既有文本版本不覆盖、不静默修订。
2. **候选与作品分离**：WorkCandidate是算法候选；只有经过证据支持和必要裁决后才建立WorkEntity。
3. **原文与规范化结果分离**：不同NormalizationProfile产生独立结果，保留输入输出哈希和转换轨迹。
4. **来源署名与历史作者身份分离**：保留AuthorName和来源署名，通过AttributionAssertion表达归属主张。
5. **作品与文本片段分离**：paragraph数量不等于诗歌数量；没有来源结构或文献依据时不自动拆分。
6. **结论与证据分离**：题名、作者、作品身份及版本判断必须保留来源定位和证据。
7. **先治理后检索**：只有达到相应审核条件的知识对象才能进入稳定的作品级RAGDocument。

V1.1数据模型与迁移设计见 `docs/design/TangPoetry-RAG_V1.1_数据模型与迁移设计规范_讨论稿_V0.1.docx`；当前阶段记录见 `docs/PR02_PROGRESS.md`。

## 数据来源与许可

主要来源为：

- OpenQTS：Zenodo DOI `10.5281/zenodo.21333337`；
- chinese-poetry《全唐诗》（B1）；
- chinese-poetry《御定全唐詩》（B2）。

数据源版本、统计口径和许可边界见 `docs/dataset_sources.md`。在许可核验完成前，不将完整原始语料或大规模派生数据上传到公开仓库。第三方数据遵循其适用许可。

## 环境与安装

当前开发验证环境为Windows 11、Python 3.15。项目依赖：

```powershell
python -m pip install -r requirements.txt
```

依赖清单为 `jsonschema>=4.23,<5`。请在同一个Python解释器环境中执行安装、导入、验证和测试命令。

## 数据准备与复现流程

在仓库根目录执行。原始数据和全量派生JSONL默认保存在本地，不提交到GitHub。

1. 下载并检查OpenQTS：

```powershell
python scripts\download_openqts.py
python scripts\inspect_openqts_archive.py
python scripts\audit_openqts_dataset.py
```

2. 将公开的chinese-poetry数据按 `docs/dataset_sources.md` 所述目录准备到 `data\raw\chinese-poetry\`。

3. 先执行《江行無題一百首》专项回归，再进行Schema检查：

```powershell
python scripts\import_sources_v1.py --jiangxing-regression --out-dir data\processed\v1_regression
python scripts\validate_v1_schema.py --data-dir data\processed\v1_regression
```

4. 回归通过后执行三个来源的统一导入：

```powershell
python scripts\import_sources_v1.py --out-dir data\processed\v1
python scripts\validate_v1_schema.py --data-dir data\processed\v1
```

5. V1.1规范化目录脚本默认执行Dry Run；确认输入、输出和审计报告后再使用 `--apply` 发布派生文件：

```powershell
python scripts\build_v1_1_normalization_catalog.py
python scripts\build_v1_1_normalization_catalog.py --apply
python scripts\build_v1_1_normalization_results.py
python scripts\build_v1_1_normalization_results.py --apply
```

6. CandidateMembership迁移同样先Dry Run，再在确认报告后执行：

```powershell
python scripts\migrate_v1_1_candidate_memberships.py
python scripts\migrate_v1_1_candidate_memberships.py --apply
```

7. 使用19个Schema及跨文件契约校验器检查已经生成的数据：

```powershell
python scripts\validate_v1_1_contract_v0_2.py `
  --v1-data-dir data\processed\v1 `
  --v1-1-data-dir data\processed\v1_1 `
  --schema-dir schemas\v1.1_v0.2 `
  --out-dir data\processed\v1_1_audit_v0.2
```

完整安装说明见 `TangPoetry-RAG_V1.1_Schema_Pack_V0.2/INSTALL_AND_RUN.md`。M3.3.4专项审计须在其上游来源载荷追踪报告生成后执行，具体参数见脚本帮助及阶段报告。

## 仓库内容与数据管理

GitHub保存项目自编代码、Schema、测试、设计文档、安装说明和必要的审计证据。完整原始数据、全量V1.0/V1.1 JSONL、模型权重、向量索引和密钥不直接提交。相关数据由公开来源和本项目脚本在本地复现生成。

## 课程仓库

- 课程综合要求：https://github.com/CAI-testbooks/LLM-Course/tree/main/LLM-Course-Assignments-2026
- 01-NLP专项要求：https://github.com/CAI-testbooks/LLM-Course/tree/main/LLM-Course-Assignments-2026/01-NLP
- 个人课程Fork：https://github.com/BZ2616505/LLM-Course

项目采用阶段式持续迭代。当前PR02对应V1.1知识规范化与结构化基线；PR03以后再推进RAG检索、问答、优化和实验评估。
