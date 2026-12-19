# TangPoetry-RAG：PR04 Gate 3A（候选作品审核准备）
## 1. 研发基线与边界

- 权威研发仓库：BZ2616505/TangPoetry-RAG。
- PR03 开发提交：e450729d7d894fcf4a835f22caba63cb88704b4d，分支 progress/pr03-knowledge-structuring。
- 课程 PR03：CAI-testbooks/LLM-Course #172。此包仅用于本地开发和实数据验证；不应直接创建课程 PR04。
- 仅处理《江行無題一百首》专项四来源数据，不是全唐诗。
- Gate 3A 的通过只表示候选审核准备完成，不表示历史作品身份裁决完成。
- 205 个候选均写成 PROPOSED / UNRESOLVED，reviewer 标记为算法，绝不冒充人工审核。来源署名、题名、编次始终保持原有断言状态。
- 不用精确文本相同证明历史作品同一性；不以多个分区当作多个独立文献；不把 B2 集合署名当作单诗归属证明。

## 2. 安装与执行

解压到 D:\GitHub\TangPoetry-RAG 根目录。允许合并 scripts、tests、docs 目录；不会替换既有文件。本包仅包含五个新文件：一个 Python 构建器、PowerShell 入口、单元测试、冻结的 PR03 工件清单和本说明。

必须保有 PR03 Gate 1 / Gate 2 当时验收的 11 个原始 JSONL，及 Gate 2 的 input_manifest.json 和 build_report.json。脚本按验收 SHA-256 和文件字节数选择匹配的目录，不盲目选择最新一次运行。不必重新执行 Gate 1 和 Gate 2。

在 PowerShell 执行：

```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr04_gate3a.ps1"
```

若目录不符合默认命名，可用 -Gate1Dir（指向 Gate 1 的 jiangxing_v1_regression 子目录）和 -Gate2Dir（指向 Gate 2 输出目录）。即使手工指定，也必须通过冻结工件清单的全部 SHA-256 验证。文件与冻结清单不匹配时停止并核查；不得为了通过测试修改清单。

## 3. 本次开发内容

1. 复核 Gate 2 输入记录与 Gate 1 文件身份；11个输入文件同时校验字节数、SHA-256和记录数。
2. 验证 WorkCandidate 与 SourceOccurrence 双向成员覆盖；逐条验证 TextVersion 归属、哈希、规范化文本及来源记录。
3. 重新计算来源分区、作者冲突、跨番序、题名变体、原始文本变体和两两精确匹配边数，与 PR03 的冻结统计核对。
4. 追溯来源断言与证据，区分 B1 来源原有单元与 B2 集合层面继承的元数据。
5. 每个候选生成一条可复核的算法证据和一个未批准裁决记录。将候选按风险排序，保留每条成员的来源、篇次、版本及证据 ID。
6. 建立只读增量快照，调用项目既有 V1.1 跨文件引用审计；再次对照 11 个输入文件哈希。

## 4. 预计输出（实际运行前不是实测结论）

| 项目 | 预期数值 |
|---|---:|
| WorkCandidate | 205 |
| SourceOccurrence | 400 |
| 多分区精确正文组 | 134 |
| 单分区组 | 71 |
| 作者字段冲突组 | 73 |
| 跨序号对齐组 | 38 |
| 两两精确匹配边 | 282 |
| 新增 CandidateDecision（PROPOSED / UNRESOLVED） | 205 |
| 新增 ALGORITHM Evidence | 205 |
| 重用 Gate 2 来源证据 | 202 |
| 审核队列 | 205 |
| V1.1 快照记录数（2004+410） | 2414 |
| V1.1 快照文件数 | 7 |
| 跨文件检查 Schema | 18 |
| Error / Warning | 0 / 0 |
| 已批准候选裁决 / 正式作品 / 正式作者实体 | 0 / 0 / 0 |

作者冲突与跨序号冲突可能重叠；风险分组数量不能简单相加。优先级 HIGH / MEDIUM / LOW 由实际程序计算，非史学可靠性等级。

## 5. 输出与用户回传

输出目录：data/processed/pr04_gate3a_时间戳/

- v1_1：新增 CandidateDecision，追加算法 Evidence；原 5 类非证据 V1.1 文件以字节方式复制。原 Gate 1/2 文件不修改。
- review/candidate_review_queue.jsonl：本地审核工作队列，详细来源指针及证据链接。
- review/candidate_review_queue.csv：便于本地查看的候选摘要。
- audit/v1_1_referential_integrity_audit_*.json：跨文件审计证据。
- gate3a_report.json：本阶段验收摘要及哈希核验记录。

通过的终端标记：PR04 GATE 3A PASSED (review preparation only)。只有同时具有 gate3a_report.json 且状态 PASSED，才视为 Gate 3A 实数据运行通过。运行失败不得使用部分结果。请回传完整控制台输出、gate3a_report.json 和审计 JSON；如需分析单个候选，将审核队列留在本地并按后续要求摘取必要字段，暂不公开发布完整派生文本数据。

## 6. 后续阶段

- Gate 3B：依据审核队列进行真实审阅、确定可确认/待复核/争议处理策略。实施有真实审核主体、历史证据及裁决理由的审批入口。不能凭算法结果自动批准。
- Gate 4：按经批准决策及证据生成 WorkEntity、WorkVersion、CollectionMembership 等，区分 AuthorName 与 AuthorEntity。
- Gate 5：扩展全量、跨文件一致性审计和抽样质量评价。
- Gate 6：构造检索文档、分块及引文定位；明确是否及如何检索未裁决来源。
- Gate 7：Embedding、向量索引与基础检索评价。整组验收后才准备 PR04 课程增量提交。
- PR05：多轮问答、引用核验、拒答、评估、Web Demo。

## 7. 开发端验证情况

构建器通过 Python 语法检查，10项合成数据单元测试通过，包括真实仓库 V1.1 Schema 对 CandidateDecision / Evidence 的验证及多项故障检测。合成单元测试不替代本地400条实数据与跨文件审计，Windows PowerShell 入口需由项目实际环境验证。
