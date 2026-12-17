# TangPoetry-RAG PR03 Gate 2执行说明

## 目标

从PR03 Gate 1的江行无题四来源隔离回归数据中，生成第一批V1.1知识对象：

- `text_segments.jsonl`
- `segmentation_decisions.jsonl`
- `author_names.jsonl`
- `attribution_assertions.jsonl`
- `title_assertions.jsonl`
- `evidence.jsonl`

本阶段不创建或确认`WorkEntity`、`AuthorEntity`，不裁决205个`WorkCandidate`。

## 设计边界

- B1：每条来源出现记录的两个来源原生段落分别保存为`PARAGRAPH`。
- B2：每条规则提取的组诗成员保存为一个`COLLECTION_ITEM`。
- B2集合层面的题名和作者字段保留为来源元数据，不宣称其已独立证明单首诗的题名或作者。
- `AuthorName`是来源记录中的名称形式，不是已确认的历史人物实体。
- `AttributionAssertion`仅记录来源署名，状态为`UNASSESSED`。
- 每个来源记录生成一个`Evidence`；B2同一集合记录下的多个成员共享该来源证据，不被计作独立来源。
- 原始V1.0数据只读；输出写入新的时间戳目录。

## 预期数量

| 对象 | 数量 |
|---|---:|
| TextSegment | 600 |
| SegmentationDecision | 400 |
| AuthorName | 2 |
| AttributionAssertion | 400 |
| TitleAssertion | 400 |
| Evidence | 202 |
| 合计 | 2004 |

## 执行方式

1. 将压缩包解压到`D:\GitHub\TangPoetry-RAG`项目根目录，允许合并` scripts `目录。
2. 在PowerShell中执行：

```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr03_gate2.ps1"
```

脚本会自动选择最近一次包含`jiangxing_v1_regression`的Gate 1目录，生成新的`data\processed\pr03_gate2_时间戳`目录，并调用项目现有的`validate_v1_1_references.py`完成JSON Schema和跨文件引用审计。

## 验收条件

- 六个V1.1 JSONL文件均生成。
- 总记录数为2004。
- 所有记录通过各自V1.1 JSON Schema。
- 跨文件引用审计错误数为0。
- 输入V1.0文件哈希前后不变。
- 不生成虚构的人工作者、作者实体或作品裁决。

只有终端输出`PR03 GATE 2 PASSED`，才视为本次Gate 2通过。该结果只代表江行无题四来源专项数据，不代表全唐诗全量知识库已完成。
