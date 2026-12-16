# V1.0 统一数据导入与验证说明

本说明对应 scripts/import_sources_v1.py、scripts/validate_v1_schema.py 和 schemas/。所有命令均在仓库根目录运行。程序只读取原始数据，派生文件写入 data/processed/；不会修改原始 ZIP、JSON 文件，也不会把全量语料上传到 GitHub。

## 1. 环境准备

项目当前使用 Python 3.15。先安装 JSON Schema 验证依赖：

    python -m pip install -r requirements.txt

如果电脑安装了多个 Python 版本，请使用运行项目的同一个解释器执行 pip 和后续命令。

## 2. 先运行《江行無題一百首》400来源单元回归

在全量导入之前，必须先用此前已经完成分析的四个来源文件进行回归：

    python scripts\import_sources_v1.py --jiangxing-regression --out-dir data\processed\v1_regression

回归输入文件：

- B1：data/raw/chinese-poetry/全唐诗/poet.tang.12000.json
- B1：data/raw/chinese-poetry/全唐诗/poet.tang.40000.json
- B2：data/raw/chinese-poetry/御定全唐詩/json/239.json
- B2：data/raw/chinese-poetry/御定全唐詩/json/712.json

V1.0 会正确区分顶层来源记录与诗歌来源单元：

| 统计对象 | 预期数量 | 说明 |
|---|---:|---|
| SourceRecord | 202 | B1 200条顶层记录 + B2 2条组诗集合记录 |
| SourceOccurrence | 400 | 四个来源分区各100首/篇 |
| TextVersion | 800 | 每个来源单元保留原文版本和匹配规范化版本 |
| WorkCandidate | 205 | 按相同规范化正文形成候选簇 |
| 多来源分区候选簇 | 134 | 只表示跨来源分区文本对应 |
| 单来源分区候选簇 | 71 | 暂无其他分区的精确文本匹配 |
| 作者字段冲突候选 | 73 | 来源作者字段不一致，需复核 |
| 跨序号候选 | 38 | 来源序号不一致，需复核 |
| 两两精确匹配边 | 282 | 精确文本候选之间的两两关系 |

程序会自动比较实际统计与预期统计；不一致时以失败退出，不会把回归标记为通过。这里的 205 个 WorkCandidate 不是 205 首已经完成历史考证的正式作品。

回归输出只写入 data/processed/v1_regression/，不会覆盖此前 V0.3 文件。

## 3. 单独执行 Schema 验证

    python scripts\validate_v1_schema.py --data-dir data\processed\v1_regression

验证器检查所有9个 JSON Schema 是否符合 Draft 2020-12，并对数据目录中已存在的实体 JSONL 文件逐行校验。当前阶段尚未生成的 WorkEntity、AuthorEntity、Evidence 和 RAGDocument 会显示为 not present，不会被误报为失败。

报告默认写入：

    data/processed/v1_regression/schema_validation_report.json

## 4. 小规模冒烟测试

回归通过后，再对三个来源分别抽取最多1000条顶层记录：

    python scripts\import_sources_v1.py --limit-per-source 1000 --out-dir data\processed\v1_smoke

再执行：

    python scripts\validate_v1_schema.py --data-dir data\processed\v1_smoke

冒烟测试用于检查实际 OpenQTS、B1、B2 文件结构与 Schema 是否匹配，不代表全量数据质量已通过。

## 5. 全量导入

回归和冒烟测试都通过后，再运行：

    python scripts\import_sources_v1.py --out-dir data\processed\v1

如果目标目录已经存在，程序会拒绝覆盖。只有在确认需要重新生成时，才添加 --overwrite：

    python scripts\import_sources_v1.py --out-dir data\processed\v1 --overwrite

三个来源默认路径：

- OpenQTS：data/raw/OpenQTS/OpenQTS.zip
- B1：data/raw/chinese-poetry/全唐诗/
- B2：data/raw/chinese-poetry/御定全唐詩/json/

如本地目录不同，可通过 --openqts-archive、--openqts-metadata、--b1-dir、--b2-dir 指定路径。B1 只读取 poet.tang.*.json 诗歌分片，不会把作者元数据 JSON 当成诗歌记录；B2 只读取数字卷号命名的 JSON 文件。

## 6. V1.0 输出文件

| 文件 | 内容 |
|---|---|
| source_datasets.jsonl | 数据集发布版本、许可状态、快照校验值 |
| source_records.jsonl | 原始顶层来源记录及完整 source_payload |
| source_occurrences.jsonl | 来源记录中的诗歌单元/文本片段及候选映射 |
| text_versions.jsonl | 原文版本和精确匹配用规范化版本 |
| work_candidates.jsonl | 精确文本候选簇，不自动确认为历史作品 |
| import_report.json | 机器可读导入统计、质量统计和 Schema 验证结果 |
| import_report.md | 人工阅读版导入报告 |

source_records.jsonl、source_occurrences.jsonl、text_versions.jsonl 和 work_candidates.jsonl 均为本地生成的大型数据文件，不提交到公共 Git 仓库。

## 7. 重要边界

1. SourceRecord 数量不等于独立诗歌数量。
2. B2 的 paragraphs 不会一概拆成多首诗。只有 239.json 和 712.json 中题名、作者均匹配且恰好包含100个段落的两条《江行無題一百首》记录，才按已验证的专项规则拆成100个子单元。
3. 原始文本保留来源字形和数组顺序；匹配规范化版本只用于精确文本候选聚类，不用于展示或引用。
4. 精确文本匹配不等于作者归属、版本权威性或历史作品身份已经确认。
5. B1/B2 的 MIT 仓库代码许可不会被自动当作诗歌文本许可；相关许可状态保持 unknown，等待进一步核验。
6. 本阶段不生成 WorkEntity、AuthorEntity、Evidence 或 RAGDocument 的实体数据，也不构建向量索引。
7. V0.3 的 build_poetry_corpus.py 保留为旧版 OpenQTS 导出工具，不再作为 V1.0 统一知识库的正式构建入口。

## 8. 完成判定

只有在以下条件均满足后，才能进入下一阶段的 RAG 文档生成和检索索引建设：

- 《江行無題一百首》回归统计全部通过；
- 三个数据源小规模冒烟测试通过；
- 全量导入程序正常结束；
- 所有生成的 JSONL 文件通过 Schema 验证；
- 导入报告明确列出来源记录数、来源单元数、候选簇数、空字段和冲突数量；
- 原始数据未被修改，所有派生记录均保留可回溯的来源定位。
