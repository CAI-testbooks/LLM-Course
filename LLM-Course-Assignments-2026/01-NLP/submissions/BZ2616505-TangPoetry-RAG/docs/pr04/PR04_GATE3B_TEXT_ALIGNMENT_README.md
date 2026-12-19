# PR04 Gate 3B-03：正文差异与篇次对齐专项审计

本程序只读复核 Gate 3A 的已验收审核队列与 Gate 1 的 TextVersion 文件。冻结输入 SHA-256 来自已上传的 Gate3A 证据包及 PR03 验收清单。程序不会创建 V1.1 CandidateRelation、WorkEntity 或 AuthorEntity，也不会批准 CandidateDecision。

## 1. 执行

将本包解压到 D:\GitHub\TangPoetry-RAG 根目录（合并 scripts、tests、docs/pr04 目录）。本包四个文件均为新增，不覆盖 PR03/Gate3A 代码。

```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr04_gate3b03.ps1"
```

脚本先进行10项合成数据单元测试，再按完整 SHA-256 选择真实验收输入。若使用非默认目录，可以通过 -Gate3ADir（Gate3A 输出根目录）、-Gate1Dir（Gate1 的 jiangxing_v1_regression 子目录）传入，也必须匹配固定哈希。无需重新运行 Gate1 或 Gate2。

## 2. 数据与方法

- 重新核验205个候选、400个来源出现记录、800个 TextVersion ID、文本哈希、原文到规范化文本的版本关系。
- 严格复现 V1.0 规范化函数：Unicode NFKC 后移除空白与 Unicode P 类标点。不自行使用繁简转换、不改写原文。
- 对282条跨分区精确正文匹配边，区分 RAW_IDENTICAL、WHITESPACE_ONLY、PUNCTUATION_OR_WHITESPACE、NFKC_PUNCTUATION_WHITESPACE_EQUIVALENT。差异类别不等价于版本谱系或史学结论。
- 对同一来源记载作者和同一篇次、却对应不同候选的记录进行78次对照。按候选ID无向去重，形成61条仅待审核的关联线索（不是正式 Schema 实体）。
- 计算规范化字符序列的 Levenshtein 编辑距离和相似度。距离/相似度只是文本特征，不设自动批准阈值，不自动合并。
- 重新核验关联图118个节点、53个二节点分量和4个三节点分量，不进行连通分量自动并集。

## 3. 输出与边界

在 data/processed/pr04_gate3b03_时间戳/ 下输出：

- gate3b03_summary.json：汇总与验收指标。
- exact_pair_difference_metrics.jsonl：282条精确匹配边的差异分类，不含全文。
- alignment_relation_review_queue.jsonl：61条候选关联线索，78个对照记录的文本距离及定位信息，不含全文。
- LOCAL_ONLY_text_comparison.jsonl：供人工逐条核验的原文对照，包含文本内容，仅保留本地。

实测验收须出现 PR04 GATE 3B-03 PASSED (text/alignment audit only)，并得到 summary 状态 PASSED。请回传完整控制台输出，以及前三个不含全文的报告；不需要上传 LOCAL_ONLY 文件，不应将其提交到公开 GitHub。未通过不得使用部分输出。

本包开发端的10项合成测试已通过，实际文本审计与 Windows PowerShell 执行尚需本地验证。本步骤仍不是历史作品身份裁决。
