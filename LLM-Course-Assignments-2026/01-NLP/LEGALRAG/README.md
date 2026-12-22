# 中国大陆法律 RAG 问答

项目以 `chinese-law-dataset` 的结构化法条为语料。SQLite 保存法条、全文索引及法条引用图谱，Ollama 的 `qwen2.5:3b` 负责基于检索证据生成回答。检索和图谱使用 Python 标准库里的 SQLite FTS5，可独立运行。[语料仓库](https://github.com/lttxzmj/chinese-law-dataset) · [Ollama 模型页](https://ollama.com/library/qwen2.5:3b)

## 运行

在本目录使用 Python 3.10+，要求其自带的 SQLite 编译了 FTS5。首次运行时先按「重建索引」一节获取法条数据并构建 SQLite 索引。

```powershell
python -X utf8 -m legal_rag stats
python -X utf8 -m legal_rag search '民法典第577条' --limit 1
python -X utf8 -m legal_rag search '网购可以七天无理由退货吗' --graph --limit 6
python -X utf8 -m legal_rag graph labor-contract-law-0046
```

使用已经安装并运行的 Ollama 服务执行问答。默认服务地址为 `http://127.0.0.1:11434`，默认模型名为 `qwen2.5:3b`。项目没有自动下载模型的步骤。用 `--model` 和 `--ollama-url` 指定已有的模型标签或服务地址，也可以设置 `OLLAMA_MODEL` 和 `OLLAMA_HOST`。[Ollama Chat API](https://docs.ollama.com/api/chat)

```powershell
python -X utf8 -m legal_rag ask '房东不退押金怎么办'
python -X utf8 -m legal_rag ask '房东不退押金怎么办' --ranker tfidf
python -X utf8 -m legal_rag ask '公司裁员有补偿吗' --json
python -X utf8 -m legal_rag ask '公司裁员有补偿吗' --no-graph
```

`search --json` 输出检索证据，`ask --json` 输出结论段、实际引用和全部入选证据，`graph` 输出指定条文与相邻法条。答案段落的编号由程序依据模型返回的结构化引用渲染。编号必须对应本次提供给模型的证据，证据不足时会单独提示。搜索结果包含对应法律的数据集链接。使用 Git 检出目录构建时，链接固定到识别出的提交。语料快照中部分条文缺少施行日期，可在官方入口核对。[国家法律法规数据库](https://flk.npc.gov.cn/)

## 重建索引

在新环境中，使用下列命令获取法条数据并重建。已经存在 `data/chinese-law-dataset` 时可以直接构建。统计口径是实际入库的独立法条，只导入快照中标为 `effective` 的法律文件。每部法律中相同条号和相同正文的重复记录只计一次，默认至少要求 3001 条。所列快照的实测结果为 55,938 条法条和 7,635 条引用关系，`stats` 可复核统计和数据提交。

```powershell
git clone https://github.com/lttxzmj/chinese-law-dataset.git data/chinese-law-dataset
git -C data/chinese-law-dataset checkout f48860eb19ffa7e40b5a9f914e1aebaa094cd676
python -X utf8 -m legal_rag build
```

已有从 GitHub 下载的解压目录时，也可以用 `build --dataset <目录>` 指向含 `laws` 子目录的位置。需要自定义 SQLite 路径时，在子命令之前使用 `--db <路径>`。

## 检索和图谱

- **精确检索**匹配法律全称或简称和条号，支持中文数字、阿拉伯数字及「条之一」等附加条号。
- **BM25** 是默认排序。SQLite FTS5 使用中文二元组和三元组召回候选，查询支持少量常见口语同义词。[SQLite FTS5](https://www.sqlite.org/fts5.html)
- **TF-IDF 余弦重排**通过 `--ranker tfidf` 启用。系统先用 FTS5 的 BM25 取最多 60 条候选，再通过全库文档频率计算 IDF，并用余弦相似度对候选法条重新排序。查询词项先去重，原问题词项的权重是仅由同义扩展引入的词项的两倍，法条词频采用对数缩放。已有 SQLite 索引可直接使用。[SQLite FTS5 词项统计](https://www.sqlite.org/fts5.html#the_fts5vocab_virtual_table_module)
- **条文图谱**通过法规归属和原文中明确出现的条号构建。图谱边保留触发匹配的文本，跳过有多个目标候选的引用。问答默认追加最多两条有明确引用关系的证据，可以用 `--no-graph` 对比结果。
- **版本范围**以构建时的语料快照为准。问答以中国大陆现行法条为主，适用日期、地方差异和具体案件事实需要结合官方文本核验。

用相同问题对比两种排序。TF-IDF 模式的关键词命中在 JSON 中以负余弦相似度作为 `rank`，数值越小排序越靠前。

```powershell
python -X utf8 -m legal_rag search '房东不退押金怎么办' --ranker bm25 --limit 5
python -X utf8 -m legal_rag search '房东不退押金怎么办' --ranker tfidf --limit 5
```

## 知识图谱构建与查询

`kg-build` 只读打开已有的法条索引，把实体和有向关系写入独立文件 `data/knowledge.sqlite3`。可直接使用上一版的法条索引。图谱保留语料提交号，以及法律、法条所属文件的来源链接。构建和查询仅依赖 Python 标准库。更换语料或概念词表后，重新运行构建命令即可。

| 起点 | 关系 | 终点 | 构建依据 |
| --- | --- | --- | --- |
| 法律文件 | `classified_as` | 法规类别 | 语料的类别字段 |
| 法律文件 | `contains` | 法条 | 法条所属的文件 ID |
| 法条 | `cites` | 法条 | 法条索引中已解析的有向引用，保留用于匹配的文本 |
| 法条 | `mentions` | 法律概念 | 正文包含词表中的字面表达，保留首次命中附近的原文，每对节点只连一次 |

在上述语料快照上，图谱包含 1,510 个法律文件、55,938 条法条、8 种类别和 10 个概念。66,093 条关系中有 7,635 条法条引用和 1,010 条概念提及。概念词表在 `legal_rag/knowledge_graph.py` 的 `CONCEPTS` 中维护。字面匹配可能遗漏同义表述；`mentions` 供发现候选条文，具体适用条件仍需阅读条文。问答的图谱扩展继续沿 `cites` 关系补充证据。

例如，“押金”命中 21 条法条。先找提到押金的条文，再查看其中《电子商务法》第七十八条引用的法条。查询结果会列出边的起点、终点、邻居名称和可用证据。

```powershell
python -X utf8 -m legal_rag kg-build
python -X utf8 -m legal_rag kg-show 'concept:押金' --relation mentions --limit 2
python -X utf8 -m legal_rag kg-show 'article:e-commerce-law-0078' --relation cites
```

每页默认输出 10 条关系。`has_more` 为真时，使用相同的 `--limit` 并将 `--offset` 增加一页的条数。构建时可以用全局参数 `--db` 指定输入索引，构建和查询均可用子命令参数 `--graph-db` 指定图谱文件。

## 本地验证

测试覆盖图谱重建、概念证据、引用方向、分页和已有文件保护。问答与引用校验通过模拟 Ollama HTTP 接口验证。运行测试无需下载模型或访问外网。

```powershell
python -X utf8 -m unittest discover -s tests -v
```
