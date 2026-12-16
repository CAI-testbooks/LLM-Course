# TangPoetry-RAG V1.1 JSON Schema Pack（讨论稿 V0.1）

## 1. 用途

本目录定义 V1.1 新增派生数据和知识实体的 JSON Schema，采用 JSON Schema Draft 2020-12。
本包不修改 V1.0 数据，不包含全量迁移程序，也不意味着 WorkCandidate 已经被裁决为 WorkEntity。

## 2. 文件清单

共 18 个 Schema：

- normalization_profiles.schema.json
- normalization_rules.schema.json
- normalization_results.schema.json
- text_segments.schema.json
- segmentation_decisions.schema.json
- candidate_decisions.schema.json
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

另有 schema_catalog.json 作为目录清单。

## 3. ID 规则

新建 V1.1 实体建议使用：

`PREFIX-` + 32 位小写十六进制 UUID4 字符串。

例如：`WKE-0123456789abcdef0123456789abcdef`

现有 V1.0 的 source_record_id、source_occurrence_id、text_version_id、candidate_work_id 均按不透明字符串处理，不重新生成、不改写。

## 4. 重要语义边界

1. WorkCandidate 不是 WorkEntity。
2. SourceRecord、SourceOccurrence、TextVersion 保持 V1.0 来源事实语义。
3. TextSegment 的 PARAGRAPH 不自动等于 POEM。
4. AuthorName 是来源署名字符串；AuthorEntity 是历史人物身份。
5. AttributionAssertion 表示归属断言，不自动等于历史事实。
6. Evidence 中的 ALGORITHM 证据不得伪装成古籍文献证据。
7. WorkVersionTextLink 必须关联且只能关联一个 text_version_id 或 text_segment_id。
8. JSON Schema 不能验证跨文件外键是否真实存在；这需要独立的 referential-integrity validator。
9. 对 CONFIRMED、SUPPORTED 等状态的证据数量、审核人和文献定位要求，应由后续业务规则验证器补充。

## 5. 安装建议

将本包解压到项目根目录：

`schemas/v1.1/`

不要解压到 `data/processed/v1/`，也不要覆盖 V1.0 的 9 个 Schema。

## 6. 当前状态

DISCUSSION_DRAFT / V0.1。应先审阅字段、枚举和实体粒度，再冻结为 V1.1 Schema 版本。未经确认不要运行全量迁移。
