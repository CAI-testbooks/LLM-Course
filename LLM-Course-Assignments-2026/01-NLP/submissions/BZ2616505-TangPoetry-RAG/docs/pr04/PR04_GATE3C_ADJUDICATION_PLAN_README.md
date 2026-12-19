# PR04 Gate 3C：审核裁决机制与 Gate 4 暂定物化计划

## 1. 设计边界
本阶段对 B1/B2《江行無題一百首》专项的205个精确规范化候选及61条待审核关系建立审核机制。当前468条证据中202条 OTHER（数字来源追溯）和266条 ALGORITHM，尚无类型和定位符合本机制门槛的独立史学裁决证据。不得自动批准候选、合并跨候选、选定真实作者、历史通行题名或唯一组诗编次。

将历史知识裁决与来源限定的工程物化分开：以205个精确正文候选作为205个暂定作品组，不宣称205首历史独立作品；另有4个来源分区集合，保留各自篇次。61条可能同一作品关系保持 PROPOSED，不进行关系传递合并。历史 AuthorEntity 暂不物化，现有 AuthorName / AttributionAssertion 保留供来源署名查询。

## 2. 四类知识问题和状态
| 维度 | 门槛 |
|---|---|
| WORK_IDENTITY | 针对作品身份的有定位文献证据、明确论断、冲突解释、真实人工审核；多节点还须整体复核 |
| TEXT_VERSION | 有定位的相应文献证据及版本差异说明；原始来源文本可保持暂定 SOURCE_ATTESTED |
| AUTHOR_ATTRIBUTION / AUTHOR_IDENTITY | 作者归属与人物身份分别审核，不能以姓名一致、来源数量或正文相似认定 |
| COLLECTION_SEQUENCE | 保留各来源独立编次；历史编次确认须有对应文献证据及冲突说明 |

候选和关系本身继续 PROPOSED/UNRESOLVED。Gate 3C 侧车审核请求仅接受 DEFER、OPEN_REVIEW、REQUEST_CONFIRMATION。REQUEST_CONFIRMATION 需要真实人工审核人标识、带时区时间、明确历史主张、与维度匹配且可定位的文献证据ID、明确的人工原文核查及冲突审阅声明；多节点须有整体审核声明。OTHER 和 ALGORITHM 不能单独通过文献证据门槛。结构字段合规至多返回 READY_FOR_HUMAN_APPROVAL_REVIEW，不能自动批准。该程序只能核查结构化材料及声明的齐备性，不能验证审核者身份、外部文献真实性或主张的真实性。可选传入 -ReviewRequests 路径验证已有证据账本中的请求，不修改任何知识实体。

## 3. 输入与实测
冻结 Gate1、Gate3A、Gate3B03、Gate3B04 共29件输入 SHA-256。复用已验收的 Gate3B04 构建函数，从原61条审核线索再次生成关系、证据、侧车并逐条核对，验证 Gate3A Evidence 原始字节前缀不变。按真实来源断言检查400条署名与题名关联，以及原文 TextVersion 哈希。

开发端13项合成测试通过；另以真实上传候选、关系、证据、组件和用于缺失来源断言的测试替身验证计划数量与门槛，尚未读取本地实际断言 JSONL 或跑完整跨文件审计。测试替身不作为证据，也不写入用户数据。

## 4. 安装执行
解压至 D:\GitHub\TangPoetry-RAG，合并 scripts、tests、docs/pr04 目录，不覆盖不同的旧文件。需要已经验收的 Gate3A、Gate3B03/Gate3B04 模块与输出目录。
```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr04_gate3c.ps1"
```

## 5. 预期验收
- 29个冻结输入文件身份核验；61条 relation 与61条 relation evidence 逐条重新生成一致。
- 268个审核事项：205个候选、61个关系、2个来源 AuthorName。
- 268个历史确认事项保持待审且未具备当前证据门槛。
- Gate4 物化计划：205个来源限定暂定单诗 WorkEntity 和4个来源分区暂定集合 WorkEntity；400个来源见证 WorkVersion、400个 source_verbatim 文本链接、400个 SOURCE_SPECIFIC CollectionMembership；61个 PROPOSED/POSSIBLE_SAME_WORK WorkRelation。上述均为计划，非实际V1.1实体；AuthorEntity 计划为0。
- V1.1 快照不改变，使用原 Gate3B04 8类、2536条数据进行18项 Schema 检查，Errors/Warnings=0/0。
- 不创建正式实体、不批准裁决、不更改原始关系。

## 6. 输出
在 data/processed/pr04_gate3c_时间戳/ 输出：
- gate3c_report.json：验收与计划数量。
- review_cases.jsonl：待审核事项与结构化证据门槛。
- review_request_evaluations.jsonl：可选评估结果（默认无正式请求、零行）。
- gate4_plan/provisional_work_entity_plan.jsonl：209个计划实体。
- gate4_plan/source_witness_plan.jsonl：400个来源见证及关联计划。
- gate4_plan/proposed_work_relation_plan.jsonl：61个待审核实体关系计划。
- audit/：原V1.1输入跨文件审计。
成功标志：PR04 GATE 3C PASSED (review policy and provisional Gate 4 plan only)。该标志仅代表机制及计划已经验证，不是史学裁决通过。回传控制台输出及 gate3c_report.json；建议随同其余计划文件和audit JSON归档，用于后续Gate4，不上传全文。
