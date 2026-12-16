# 唐诗知识库统一数据模型规范（V1.0）

- 版本：1.0.0
- 状态：结构规范草案，待全量导入程序实现与验证
- 适用范围：OpenQTS、chinese-poetry 仓库中的《全唐诗》（B1）及《御定全唐詩》（B2），以及后续经审核纳入的唐诗数据源
- 核心目标：原始记录可追溯、文本版本可区分、候选作品不冒充已确认作品、作者与出处主张有证据、RAG 引用能够回到具体来源位置

## 1. V1.0 相对 V0.2 的主要调整

V0.2 以一条诗歌主记录为中心，使用 `poem_id` 表示记录身份。经过 OpenQTS、B1、B2 的实际结构审计后，V1.0 将“数据集记录”“记录中的诗歌单元”“文本版本”“候选作品”和“经核验的作品实体”拆开建模。

主要调整：

1. **SourceDataset**：描述数据集、发布版本、下载包校验值及许可声明。
2. **SourceRecord**：原样保存数据源中的一个顶层 JSON 记录，不擅自把一个 JSON 对象解释为一首诗。
3. **SourceOccurrence**：描述一个来源记录中可供识别的诗歌单元或文本片段。它可以与 SourceRecord 一对一，也可以是一个 SourceRecord 中的多个子单元。
4. **TextVersion**：保存原始文本及各类规范化、转换或校订文本；每个版本都有独立身份和转换说明。
5. **WorkCandidate**：记录算法生成的候选对应关系，不表示历史作品身份已经确认。
6. **WorkEntity**：只有在有足够证据并完成审核后，才建立或确认正式作品实体。
7. **AuthorEntity**：单独表示作者人物及名称消歧结果，避免仅凭同名字符串合并人物。
8. **Evidence**：把作者归属、题名、卷次、版本关系和作品身份等主张与具体证据绑定。
9. **RAGDocument**：由来源记录、来源单元和文本版本派生，必须保留可回溯的引用定位。

V0.2 的 `poem_id` 在迁移期间可以作为旧版兼容字段，但不得再同时承担 SourceRecord ID、SourceOccurrence ID 和正式 Work ID 三种不同语义。

## 2. 已审计数据源与规模口径

截至当前本地审计日志，已确认以下来源记录规模：

| 数据源 | 本地审计记录数 | 数据组织特点 | 在本项目中的用途 |
|---|---:|---|---|
| OpenQTS | 48,300 | 有 `uid`、`volume`、对象型 `author`、`poem` 数组、组诗字段及可选序/注/异文 | 当前主文本数据源候选 |
| chinese-poetry B1《全唐诗》 | 57,607 | 分片 JSON；记录常见字段为 `id`、`title`、`author`、`paragraphs` | 辅助文本交叉核验 |
| chinese-poetry B2《御定全唐詩》 | 43,103 | 900 个卷次 JSON；记录含 `volume`、`no#`、`title`、`author`、`paragraphs` | 辅助文本、卷次与编排核验 |

三个数字相加为 149,010 条**来源记录计数**，不是 149,010 首互不重复的唐诗。它们来自不同数据集，存在跨来源重合、组诗拆分差异和记录粒度差异，不能直接相加作为独立作品数。

### 2.1 各数据源字段映射

#### OpenQTS

已见记录字段包括：

- `uid`：来源记录 UID；
- `volume`：来源数据中的卷次；
- `author.canonical`、`author.recorded`：作者名称字段；
- `author` 其余字段：作者扩展元数据，须保留原始对象及字段来源；
- `title`：来源题名；
- `poem`：诗句数组；
- `part_index`、`total_parts`：组诗分篇信息；
- `preface`、`notes`：来源提供时保留；
- 其他异文类字段：不得因字段名称未预先列入 schema 而丢弃，完整保存在 `source_payload`。

#### B1《全唐诗》

已审计记录常见字段包括：

- `id`、`title`、`author`、`paragraphs`；
- 原始文件路径例如 `全唐诗/poet.tang.12000.json`；
- 每条记录在 JSON 数组中的零基索引必须保留。

#### B2《御定全唐詩》

已审计记录常见字段包括：

- `volume`、`no#`、`title`、`author`、`paragraphs`；
- 原始文件路径例如 `御定全唐詩/json/239.json`；
- JSON 数组记录索引、`no#` 和卷次字段必须分别保存，不能互相替代。

**重要粒度说明：** B2 的一个顶层 JSON 记录可能包含多个 `paragraphs` 元素。在《江行無題一百首》的专项分析中，程序将特定记录中的各段落解释为组诗的单篇文本；这只是针对该结构和该作品的已实现处理规则，不得推广为“B2 的每个 paragraph 都必然是一首独立诗”。全量导入时，片段类型默认应为待判定，只有经规则或人工确认后才能标记为 poem occurrence。

## 3. 核心实体及关系

| 实体 | 主键 | 语义 | 是否可由算法自动确认 |
|---|---|---|---|
| SourceDataset | `source_dataset_id` | 数据集及发布版本说明 | 可登记，不代表内容权利已核验 |
| SourceRecord | `source_record_id` | 数据源中的原始顶层记录 | 可按来源定位生成 |
| SourceOccurrence | `source_occurrence_id` | 记录内的诗歌单元/候选文本单元 | 可提取，但片段语义可能待核验 |
| TextVersion | `text_version_id` | 某一来源单元的一个文本版本 | 可生成，必须记录转换规则 |
| WorkCandidate | `candidate_work_id` | 基于明确规则生成的候选匹配簇 | 可以自动生成，但不得宣称历史身份已确认 |
| WorkEntity | `work_id` | 经证据核验的作品实体 | 不得仅凭文本相同自动确认 |
| AuthorEntity | `author_id` | 经消歧或待消歧的作者人物实体 | 同名作者不得自动合并 |
| Evidence | `evidence_id` | 支持或反驳某项主张的证据记录 | 可登记，证据评价需审查 |
| RAGDocument | `rag_document_id` | 面向检索的派生文档或切片 | 可生成，必须保留引用链 |

主要关系：

- 一个 SourceDataset 发布版本包含多个 SourceRecord。
- 一个 SourceRecord 可对应一个或多个 SourceOccurrence；也允许在尚未切分时暂时没有已确认的诗歌单元。
- 一个 SourceOccurrence 可关联多个 TextVersion。
- 多个 SourceOccurrence 可以进入同一个 WorkCandidate；单来源、未匹配的单元也可以形成独立候选。
- 一个 WorkCandidate 可以在审核后映射到一个 WorkEntity；也可能被拆分、合并或驳回。
- 一个 WorkEntity 可以关联多个来源单元、多个文本版本和多条 Evidence。
- 一个 AuthorEntity 可以有多个来源名称、别名或待核验的名称主张；同名不等于同一人物。
- WorkEntity 的作者归属主张可以关联 AuthorEntity，也可以暂时只保留来源记录中的作者字符串。
- 一个 RAGDocument 必须能回溯至少一个 SourceOccurrence、一个或多个 TextVersion 及对应引用；如果已确认 WorkEntity，也可同时关联 Work ID。

## 4. ID 生成与稳定性规则

所有 ID 均需命名空间化，避免不同数据源的原始 ID 冲突。

| ID | 建议规则 | 注意事项 |
|---|---|---|
| SourceDataset ID | 固定 slug，如 `openqts`、`chinese_poetry_b1`、`chinese_poetry_b2` | B1、B2 虽来自同一仓库，但数据集结构不同，应分开登记 |
| SourceRecord ID | 来源 slug + 发布版本 + 文件路径 + 原始 UID（如有）+ 数组索引 | 不得只用题名或作者生成 |
| SourceOccurrence ID | SourceRecord ID + 片段定位符；整条记录即一个诗歌单元时用 `self` | B2 子单元必须保留父记录定位 |
| TextVersion ID | SourceOccurrence ID + 文本角色 + 规范化配置 ID + 文本 SHA-256 | 不同规范化配置不能共用版本 ID |
| WorkCandidate ID | 候选算法版本/规范化配置 ID + 规范化文本哈希 | 只表示候选匹配簇 |
| Work ID | 由项目分配稳定不透明 ID，如 `WRK-<UUID>` | 不以题名、作者或序号作为主键 |
| Evidence ID | 独立生成，如 `EVD-<UUID>` | 每条证据单独可追踪 |
| RAGDocument ID | 来源单元/文本版本 + 切片策略 + 切片位置 | 重建索引时应能复现或明确版本变化 |

发布版本必须不可变。OpenQTS 记录 Zenodo DOI、记录版本及本地 ZIP SHA-256；chinese-poetry 记录下载时 Git commit（如可取得）及所选 JSON 文件集合的目录快照 SHA-256。未取得 Git commit 时，以目录快照 SHA-256 标识本地版本。文件路径与数组索引始终是来源定位的一部分，即使来源记录有原生 UID，也保留数组索引以避免重复 UID 导致 ID 冲突。

### 4.1 现有《江行无题》试验输出的迁移说明

现有专项脚本已生成 400 条来源映射、205 个候选文本簇。其 `source_record_id` 是为了专项比对而构造的诗歌级来源标识；尤其 B2 的一条顶层 JSON 记录可拆出100个诗歌文本单元。因此，该试验 ID 在迁移时应映射到 V1.0 的 SourceOccurrence ID，并补充父 SourceRecord ID 和片段定位，不能直接把它当成原始 B2 顶层记录 ID。

现有候选 ID 的哈希规则可保留在试验结果中；全量 V1.0 建议把规范化配置 ID 纳入候选 ID 的生成上下文，防止不同规范化算法产生相同文本串时被误认为同一匹配空间。

### 4.2 数据集与来源分区

`source_dataset_id` 标识一个数据集（如 B1《全唐诗》），`source_partition_id` 标识该数据集中的具体来源分区（如某个 JSON 分片文件）。候选匹配时应同时保留两者：同一数据集的不同文件仍是同一数据集，但可以构成不同来源分区；不能将文件分区误称为独立数据集。`WorkCandidate.source_partition_ids` 用于记录参与候选簇的来源分区。

## 5. 文本保留与规范化规则

1. 原始文本必须逐字保留，不能由规范化文本覆盖。
2. 原始段落/诗句数组、原始数组顺序和空元素情况应在 SourceRecord 的 `source_payload` 中完整保留。
3. TextVersion 用于保存原始转录、Unicode 规范化、标点/空白处理、简繁派生或经证据支持的校订文本。
4. 每个派生版本必须记录父版本、规范化配置、算法版本、转换步骤和文本 SHA-256。
5. 不同规范化配置产生的文本不得直接视为同一匹配空间；匹配结果必须携带 `normalization_profile_id`。
6. NFKC、删除标点、删除空白等操作可能使不同原始文本归并，故只能生成匹配用派生文本，不能作为展示原文。
7. 简繁转换、异体字映射、通假字处理和模糊匹配均应独立配置、独立评估，不得混入精确匹配流程。
8. 不得仅凭语言模型生成内容补齐题名、作者、卷次、出处或异文。

### 5.1 当前《江行无题》精确匹配配置

专项程序当前使用的规则为：

- Unicode NFKC；
- 删除所有空白字符；
- 删除 Unicode 类别为 P 的标点字符；
- 不进行简繁转换；
- 不进行模糊匹配；
- 不纠正作者；
- 不校改正文。

建议将该配置命名为 `match_nfkc_remove_whitespace_punctuation_v1`。这是一种特定用途的文本匹配配置，不应默认用于原文展示、版本校勘或所有唐诗数据源。

## 6. 作者、题名、卷次与作品身份的证据规则

- `author_as_recorded` 只表示来源记录写了什么，不代表本项目认可该作者归属。
- `canonical_author` 不得由文本匹配程序自动填写。
- 作者归属应保存为可并存的 attribution assertions，每条主张关联来源和证据；必要时再关联已消歧的 AuthorEntity。
- AuthorEntity 的名称、别名、生平等信息也必须保留来源和证据，不得仅凭同名字符串合并人物。
- 题名、卷次、序号、组诗分篇信息也应保存来源主张，不得将不同来源值静默覆盖成一个值。
- 精确正文匹配只说明在指定规范化规则下文本相同，不证明历史作品身份、作者、底本或权威版本相同。
- 同名同作者、同文异作者、跨序号、异文、长篇分段、组诗拆分等情况均进入相应复核流程。
- WorkEntity 的 `verified` 状态必须具有明确审核记录和 Evidence；没有证据时应保持 `provisional` 或 `disputed`。

## 7. 许可与来源元数据

许可信息属于 SourceDataset 及其具体发布版本，不应简单复制成所有诗歌文本均已获得相同权利状态。

- OpenQTS 数据发布记录已显示 CC BY-SA 4.0；保留 Zenodo DOI、记录版本和元数据快照。
- chinese-poetry 仓库根目录有 MIT LICENSE，但仓库代码许可不能自动证明其中所有上游诗歌文本、注释及底层内容都由该许可覆盖。
- B1、B2 的内容许可范围如未逐项核实，应标记为 `unknown` 或 `unverified`，并在项目说明中保留审慎表述。
- 必须分别记录数据许可、代码许可及其他第三方内容权利信息。
- 原始数据包、全量派生语料和向量索引默认只保存在本地，不因代码仓库公开而自动上传。

## 8. RAG 文档生成规则

1. RAGDocument 是派生层，不是原始主数据。
2. 每个文档必须关联 SourceOccurrence 和 TextVersion；如果一个切片来自多个来源，必须逐一列出来源，不能只保留一个模糊的“出处”字段。
3. 未核验作者的文档必须显示“来源记录作者”或“作者归属待核验”，不能直接显示为已确认作者。
4. 未核验卷次应标记为来源字段值，不得包装成已经独立考证的典籍出处。
5. 对于有争议的作品，检索结果应允许并列展示不同来源记录及其差异。
6. 整诗、段落、联句、单句、序文、注释和异文可以建立不同粒度的检索文档，但必须记录切片策略与原始位置。
7. 对不规则古体诗、长篇诗和组诗不能一律按固定字数或固定两行切分。
8. 检索增强生成的回答必须根据实际命中的证据组织引用；没有足够证据时应拒绝确定性归属。

## 9. 数据质量、去重与统计口径

全量导入至少分别报告：

- SourceDataset、发布版本、文件数、SourceRecord 数；
- SourceOccurrence 数及片段分类状态；
- 唯一 SourceRecord ID、SourceOccurrence ID 和 TextVersion ID 数；
- 空题名、空作者、空正文、异常字段和重复来源 ID；
- 精确文本候选簇、同名候选、作者冲突、序号冲突和未匹配单元；
- 候选作品数、已审核作品数、争议作品数；
- 各字段来源覆盖率及 Evidence 覆盖率；
- 规范化前后文本数量变化；
- 各数据源之间的匹配数量和匹配规则版本。

任何报告都必须区分“来源记录数”“诗歌来源单元数”“候选作品簇数”和“已核验作品数”。不得把它们统称为诗歌总数。

课程要求的至少 5,000 条领域数据，应报告实际纳入检索索引的有效、可追溯文档数量，同时另列原始来源记录数和跨源重复候选数，不得简单把三个来源的原始记录数相加作为独立作品数。

## 10. 评估集隔离

- 全量知识库和评估基准分开保存。
- 标准答案、人工标注、测试问题和评估脚本存放于 `data/benchmark/`，不混入生产检索索引。
- 按 WorkEntity 或候选作品簇划分训练/开发/测试，避免同一作品的不同来源版本或不同切片泄漏到不同集合。
- 评估集记录问题、期望答案、证据来源、可接受异文、作者归属判定标准和标注者复核状态。
- 评估指标至少包括检索 Recall@K、MRR 或 nDCG、答案准确率、引用准确率/引用 F1、无依据断言率及拒答表现。

## 11. V1.0 Schema 文件清单

本规范由以下 JSON Schema 文件落实：

| 文件 | 定义对象 |
|---|---|
| `schemas/source_dataset.schema.json` | 数据集及发布版本 |
| `schemas/source_record.schema.json` | 原始顶层来源记录 |
| `schemas/source_occurrence.schema.json` | 来源记录中的诗歌单元/文本片段 |
| `schemas/text_version.schema.json` | 原文及派生文本版本 |
| `schemas/work_candidate.schema.json` | 算法候选作品簇 |
| `schemas/work_entity.schema.json` | 经审核的正式作品实体 |
| `schemas/author_entity.schema.json` | 作者人物实体及名称消歧信息 |
| `schemas/evidence.schema.json` | 主张及其证据 |
| `schemas/rag_document.schema.json` | RAG 检索文档/切片 |

所有 Schema 采用 JSON Schema Draft 2020-12。Schema 验证只能证明数据符合结构约束，不能证明诗歌文本、作者归属或历史出处本身正确。

## 12. 实施顺序

1. 固化并评审本规范与 Schema。
2. 编写数据源登记及原始记录导入程序，先只读读取原始数据。
3. 生成 SourceRecord 与 SourceOccurrence，并对 B2 的多段结构保留父子定位。
4. 生成原始 TextVersion 和独立的规范化 TextVersion。
5. 在明确的 normalization profile 下生成 WorkCandidate，不自动建立已确认 WorkEntity。
6. 生成冲突和复核队列，人工审核后再建立/更新 WorkEntity 与 Evidence。
7. 从已审核或明确标注不确定性的来源单元生成 RAGDocument。
8. 最后构建检索索引、评估基准和 Web Demo。

**当前阶段仅完成数据模型规范与结构 Schema 的落地；全量导入、作品实体裁决、向量索引和 RAG Demo 尚未因此自动完成。**
