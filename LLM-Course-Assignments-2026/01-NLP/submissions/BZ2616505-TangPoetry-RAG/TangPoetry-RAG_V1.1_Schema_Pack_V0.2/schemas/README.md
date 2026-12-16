# TangPoetry-RAG V1.1 JSON Schema Pack（修订讨论稿 V0.2）

## 1. 用途

本目录定义 V1.1 新增派生数据和知识实体的 JSON Schema，采用 JSON Schema Draft 2020-12。
本包不修改 V1.0 数据，不包含全量迁移程序，也不意味着 WorkCandidate 已经被裁决为 WorkEntity。

## 2. 文件清单

共 19 个 Schema：

- normalization_profiles.schema.json
- normalization_rules.schema.json
- normalization_results.schema.json
- text_segments.schema.json
- segmentation_decisions.schema.json
- candidate_decisions.schema.json
- candidate_memberships.schema.json
- candidate_relations.schema.json
- work_entities.schema.json
- work_versions.schema.json
- work_version_text_links.schema.json
- collection_memberships.schema.json
- work_relations.schema.json
- author_entities.schema.json
- author_names.schema.json
- author_name_entity_links.schema.json
- attribution_assertions.schema.json
- title_assertions.schema.json
- evidence.schema.json

另有 schema_catalog.json 作为目录清单，以及 `validate_v1_1_schemas.py` 用于Schema自身语法检查。

## 3. ID 规则

新建 V1.1 实体建议使用：

`PREFIX-` + 32 位小写十六进制 UUID4 字符串。

例如：`WKE-0123456789abcdef0123456789abcdef`。CandidateMembership 使用 `CBM-` 前缀，并按候选簇与来源单元的组合生成稳定ID：`CBM-` + `SHA256(UTF-8("TangPoetry-RAG|CandidateMembership|v1|" + candidate_work_id + "\n" + source_occurrence_id))` 的前32位小写十六进制字符。相同的候选/来源单元组合必须得到相同ID。

现有 V1.0 的 source_record_id、source_occurrence_id、text_version_id、candidate_work_id 均按不透明字符串处理，不重新生成、不改写。

## 4. V0.2 修订要点

1. 新增 `CandidateMembership`，显式表达 V1.0 `WorkCandidate` 与 `SourceOccurrence` 的候选成员关系。V1.0审计基线包含149,028条候选成员关系；迁移时应逐条保留，初始状态使用 `V1_BASELINE_IMPORT` / `CANDIDATE`。该关系不等于作品身份确认。
2. `AttributionAssertion` 对 `UNATTRIBUTED` / `UNKNOWN` 与作者标识设置互斥约束；`SUPPORTED` 必须附带证据。
3. `CandidateDecision` 按裁决结果约束目标作品数量；`APPROVED` 必须有证据。
4. `SegmentationDecision` 的 `SEGMENT` 必须列出至少一个片段；其他结果不得列出片段。
5. 文献类 `Evidence` 必须具有可追溯来源及定位或摘录。
6. `CONFIRMED` / `SUPPORTED` 状态按实体类型要求证据或裁决依据。
7. `SOURCE_SPECIFIC` 篇次关系必须关联来源记录单元。
8. 复杂的跨文件引用、唯一性、操作顺序和哈希一致性由 `validate_v1_1_contract_v0_2.py` 检查。

## 5. 重要语义边界

1. WorkCandidate 不是 WorkEntity。
2. SourceRecord、SourceOccurrence、TextVersion 保持 V1.0 来源事实语义。
3. TextSegment 的 PARAGRAPH 不自动等于 POEM。
4. AuthorName 是来源署名字符串；AuthorEntity 是历史人物身份。
5. AttributionAssertion 表示归属断言，不自动等于历史事实。
6. Evidence 中的 ALGORITHM 证据不得伪装成古籍文献证据。
7. WorkVersionTextLink 必须关联且只能关联一个 text_version_id 或 text_segment_id。
8. JSON Schema 不能验证跨文件外键、重复关系和集合循环；这些由本包配套的 V0.2合同验证器检查。
9. 作品身份和作者归属的历史真实性仍需人工及文献核验；验证器只检查数据结构和规则是否一致。

## 6. 安装建议

将本包解压到项目根目录：

`schemas/v1.1_v0.2/`

不要解压到 `data/processed/v1/`，也不要覆盖 V1.0 的 9 个 Schema。

## 7. 当前状态

REVIEW_CANDIDATE / V0.2。应先审阅字段、枚举和实体粒度，再冻结为 V1.1 Schema 版本。未经确认不要运行全量迁移。
