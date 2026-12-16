# PR02阶段进度与证据记录

- 项目：TangPoetry-RAG
- 课程：南京航空航天大学《大模型原理与技术》2026年秋季学期
- 方向：01-NLP
- 阶段：PR02——知识库规范化与结构化
- 记录日期：2026-12-16
- 权威研发仓库：`BZ2616505/TangPoetry-RAG`
- 本阶段研发基线：`ced4346ba6b80d9f89ffad65f6e34beeda2b0e01`

## 1. 本阶段目标

在V1.0只读来源事实基线上，建立V1.1规范化与知识结构治理能力。V1.1通过新增派生数据、实体、关系、断言和证据表达知识，不覆盖V1.0原始来源记录。

## 2. 已完成的工程成果

1. 建立19个JSON Schema，采用JSON Schema Draft 2020-12。
2. 完成Schema Pack V0.2封装，包含安装脚本、安装说明、Package Manifest、契约校验器和10项自动化测试。
3. 完成V1.1规范化目录构建脚本和NormalizationResult构建脚本。
4. 完成CandidateMembership迁移脚本，将V1.0候选与来源文本单元的关系作为V1.1显式关系保存。
5. 完成V1.1契约校验器分层目录读取及平铺目录兼容逻辑。
6. 完成M3.3.4来源文本质量与候选引用只读审计，并保存机器可读JSON证据。

## 3. 当前V1.1数据统计

| 数据对象 | 当前记录数 |
|---|---:|
| CandidateMembership | 149,028 |
| NormalizationProfile | 3 |
| NormalizationRule | 5 |
| NormalizationResult | 149,208 |
| 合计 | 298,244 |

当前4类数据文件已经生成，19类V1.1数据文件中仍有15类尚未生成。

## 4. 契约校验和测试证据

真实分层目录审计结果：

| 检查项目 | 结果 |
|---|---:|
| V1.0文件加载 | 5/5 |
| V1.1文件加载 | 4/19 |
| V1.1记录检查 | 298,244 |
| Schema检查 | 19 |
| Errors | 0 |
| Warnings | 0 |
| Info | 15 |
| 状态 | PASSED |

其他验证记录：

- 两份契约校验器通过Python `py_compile`语法检查。
- Schema Pack的10项unittest全部通过。
- Package Manifest列出的27个文件完成SHA-256核验；校验器文件大小元数据已同步。
- 以上结果不代表缺失的15类V1.1数据文件已完成迁移。

## 5. M3.3.4来源质量与候选引用审计

证据文件：`reports/quality/m3_3_4_source_quality_candidate_reference_20261215_205559.json`。

| 指标 | 结果 |
|---|---:|
| 目标来源文本单元 | 180 |
| 仅含标点 | 176 |
| 空文本 | 4 |
| 缺少题名 | 155 |
| 无Candidate指针 | 180 |
| 目标CandidateMembership | 0 |
| 候选范围Membership | 7 |
| 候选范围中属于目标的Membership | 0 |
| 来源链路检查 | 8项均180/180通过 |

审计按原始来源数据识别出的实际数据集分布为`chinese_poetry_b1: 180`。上游根报告中source_dataset_id为空的记录为180条。该差异需要保留在数据质量分析中，不能以根报告缺失字段覆盖实际来源事实。

本次审计为只读：没有修改原始数据或V1.0/V1.1 JSONL，没有自动创建CandidateMembership，没有自动合并WorkCandidate，也没有自动写入CandidateDecision。180条目标记录需要进一步根因复核，不能仅凭数量关系推断它们应当归属于某个候选作品。

## 6. 400个《江行無題一百首》来源单元的结构约束

既有四来源对比涉及B1《全唐诗》钱起、钱珝记录，以及B2《御定全唐詩》239.json、712.json。专项数据口径为202条顶层SourceRecord、400条SourceOccurrence、800条TextVersion；已有分析得到205个候选作品簇、134个共享精确文本簇和38个跨序号对齐组。

后续回归必须保留四个来源各自的作者署名、篇次、文本和来源定位。跨序号匹配表达为对齐关系，不得覆盖原始篇次，也不得仅凭精确文本匹配强制合并作品身份。专项回归的可核查运行结果仍需与当前V1.1结构化数据一并复验。

## 7. 尚未完成的事项

- 180条标点/空文本来源单元的根因复核和处置建议。
- TextSegment、SegmentationDecision的证据驱动生成。
- CandidateDecision、CandidateRelation及人工裁决数据导入。
- WorkEntity、WorkVersion、WorkVersionTextLink、CollectionMembership等作品结构数据。
- AuthorEntity、AuthorName、AuthorNameEntityLink、AttributionAssertion、TitleAssertion和Evidence等作者及证据结构数据。
- V1.1全部数据对象的跨文件引用完整性、唯一性、状态合法性和V1.0只读保护回归。
- RAGDocument、Embedding、向量数据库、检索、生成、引用核验、长上下文、多轮对话、拒答、Web Demo及实验评估。

## 8. 下一步执行顺序

1. 对M3.3.4的180条目标记录做根因复核，先确认数据源结构与缺失字段来源，不自动补建关系。
2. 复验《江行無題一百首》400个来源文本单元，确保来源、篇次和跨序号对齐关系不丢失。
3. 对有明确结构依据的长记录建立TextSegment和SegmentationDecision；证据不足的记录保持UNRESOLVED或UNKNOWN_COMPOSITE。
4. 导入候选裁决及关系，再逐步构建作品、版本、作者、题名和证据实体。
5. 完成跨文件引用和回归验证后，生成可追溯的RAGDocument，进入PR03的检索系统开发。

## 9. 数据保护与交付说明

- V1.0数据作为只读基线。
- V1.1派生数据写入独立目录。
- 全量原始语料和大型JSONL生成文件不提交到公开课程仓库；课程代码包包含完整处理脚本、Schema、测试、运行说明和必要的机器可读审计证据。
- 本阶段不宣称完整V1.1知识库或RAG问答系统已经完成。
