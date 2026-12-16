# 《江行无题一百首》四来源作品候选映射

## 目的

本步骤使用四来源对照报告，将400条来源记录整理为可追溯的作品候选映射。它是后续唐诗知识库作品身份建模的样板，不是历史作者考证结论。

## 输入

运行前应已生成：

`data/processed/jiangxing_wuti_four_source_comparison.json`

该报告包含B1全唐诗钱起、B1全唐诗钱珝、B2御定全唐詩钱起、B2御定全唐詩钱珝四个来源的100首记录及其精确正文匹配关系。

## 运行方式

在项目根目录执行：

```powershell
python scripts\build_jiangxing_wuti_work_candidates.py
```

也可以指定输入和输出目录：

```powershell
python scripts\build_jiangxing_wuti_work_candidates.py --input data\processed\jiangxing_wuti_four_source_comparison.json --output-dir data\processed\jiangxing_wuti_work_candidates
```

脚本仅使用Python标准库，不需要安装第三方依赖。

## 输出目录

默认输出到：

`data/processed/jiangxing_wuti_work_candidates/`

主要文件：

| 文件 | 用途 |
|---|---|
| work_candidates.json / .csv | 候选作品实体及来源记录集合 |
| source_record_mappings.json / .csv | 400条来源记录到候选ID的映射 |
| exact_text_clusters.json | 多来源精确正文匹配组 |
| author_attribution_conflicts.json / .csv | 作者字段存在冲突的候选组 |
| cross_sequence_alignments.json / .csv | 相同正文在不同来源中序号不同的候选组 |
| unmatched_records.json / .csv | 仅在一个来源中出现、未找到跨来源精确匹配的记录 |
| pairwise_exact_match_edges.json / .csv | 两两来源之间的精确正文匹配关系 |
| review_queue.json / .csv | 按优先级整理的人工复核队列 |
| build_report.md | 本次构建统计和方法说明 |

## ID规则

- `source_record_id`：由来源代码和来源内部序号生成，用于唯一定位本次样本中的来源记录。
- `candidate_work_id`：由输入报告提供的规范化正文计算SHA-256前缀生成；只有规范化正文完全相同的记录才会进入同一个候选组。
- `raw_form_id`：由原始正文计算SHA-256前缀生成，用于区分原始文本形式。

这些ID用于本次数据治理和追溯，不代表历史文献中的权威作品编号。

## 预期统计

输入报告与当前样本一致时，脚本会校验以下结果：

- 来源记录：400条
- 候选作品实体：205个
- 多来源精确正文匹配组：134组
- 单来源未匹配候选：71个
- 作者元数据冲突组：73组
- 跨序号匹配组：38组
- 两两精确匹配关系：282条

若输入结构或统计结果与预期不一致，脚本会报错并停止，避免静默生成不可靠映射。

## 处理原则与限制

1. 所有原始作者、题名、序号、正文和来源文件信息均保留。
2. 不选择规范作者，`canonical_author` 保持为空。
3. 精确正文匹配只生成候选关联，不确认历史作品身份。
4. 作者字段冲突不等于已证明某一来源的作者归属错误。
5. 跨序号匹配不等于已经确定作品的历史编次。
6. 单来源未匹配不等于该记录是独立作品。
7. 不执行模糊匹配、简繁转换、异体字替换、自动校勘或作者纠正。
8. 输入对照JSON和原始诗歌文件均不会被修改。
9. 生成的JSON、CSV和Markdown均为派生审计产物；默认不提交全量原始数据或派生大文件到公开GitHub仓库。

