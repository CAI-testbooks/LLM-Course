# PR04 Gate 3B-04：候选作品关系构建

## 1. 范围与输入
PR03 权威基线 e450729d7d894fcf4a835f22caba63cb88704b4d。本阶段仅处理《江行無題一百首》专项中的 205 个精确文本候选。预先冻结 Gate 1 的 5 个输入、Gate 3A 的 9 个输入、Gate 3B-03 的 3 个输入，共17个工件的 SHA-256，自动寻找符合身份的已验收目录，禁止使用仅因时间较新而选出的任意数据。保留之前实际运行的 Gate 3B-03 Python 模块，独立重算 282 个精确组内跨分区对照和 78 个不同候选的 B1/B2 同署名、同篇次对照，并与上传证据每行及统计完全核对。

## 2. 结构发现（基于已上传真实证据）
- 61 条候选关联：44 条编辑距离1，11条距离2，6条距离3；对应规范化相似度分别95%、90%、85%。78个对照均为20字符对20字符。
- 44条关联由一个来源记录对照支持，17条由两个来源记录对照支持；不能将这两次对照等同于两份独立历史文献。
- 图结构：118个候选、61条明确边，53个二节点分量、4个三节点分量。八条边需要多节点联合审核；禁止增加跨分量或传递闭包边。
- 34条关联的至少一端存在作者字段冲突；6条有较大的实际规范化字符差异。这些审核标记允许重叠。

## 3. 规则
每条无向候选边生成唯一 CandidateRelation，字典序排序的两个ID仅用于规范存储，非历史关系方向；relation_type=TEXT_VARIANT_CANDIDATE，status=PROPOSED，使用稳定哈希ID。不得填 CONFIRMED。每条关联新增一个 ALGORITHM Evidence，其 content_hash 为 review/relation_evidence_review.jsonl 对应行 payload 字段的规范JSON SHA-256（UTF-8、对象键排序、紧凑分隔符、ensure_ascii=False），并保留对两端 Gate 3A 算法证据及参与对照的来源证据引用；原始证据并非新增独立史学证据。支持记录、距离指标、图分量及风险标记作为本地审核侧车，非额外 Schema 实体。

## 4. 执行
将压缩包解压到 D:\GitHub\TangPoetry-RAG 根目录，不替换已存在的不同内容文件。需要此前验收的 Gate 3B-03 脚本和数据。

```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr04_gate3b04.ps1"
```

如目录命名不同，可使用 -Gate1Dir（指 Gate 1 回归子目录）、-Gate3ADir、-Gate3B03Dir；同样执行全部工件哈希核验。先运行11项合成数据单元测试，再进行真实数据重算、构建与跨文件引用审计。

## 5. 预期验收（实测之前不是已通过的验收结果）
| 内容 | 数量 |
|---|---:|
| 冻结输入工件 | 17 |
| 重算精确组内配对 | 282 |
| 重算不同候选配对 | 78 |
| CandidateRelation(PROPOSED) | 61 |
| 新增ALGORITHM Evidence | 61 |
| 证据总数 | 468 |
| CandidateRelation证据引用总次数 | 339 |
| CandidateDecision保持PROPOSED/UNRESOLVED | 205 |
| V1.1快照记录总计 | 2536 (2414+122) |
| V1.1已生成文件 | 8 |
| Schema检查 | 18 |
| Error/Warning | 0/0 |
| CONFIRMED关系、已批准裁决、正式作品和作者实体 | 均0 |

Gate 3A非证据文件字节复制；Evidence 在原有407条后追加61条。原输入全部只读。仅在完整审计通过时生成 gate3b04_report.json 和通过标记。

## 6. 回传
输出到 data/processed/pr04_gate3b04_时间戳/。应回传控制台输出与 gate3b04_report.json、review/relation_evidence_review.jsonl、v1_1/candidate_relations.jsonl、audit/审计JSON（均不含全文）；之后开展正式裁决设计。验证端：11项合成测试通过；另使用真实上传的审核队列、候选裁决、来源证据和关系队列，生成61条关系与61条算法证据，逐条通过既有V1.1 Schema，61条侧车 payload 哈希一致，339次证据引用；本地原文重算和完整跨文件审计仍待用户环境执行。
