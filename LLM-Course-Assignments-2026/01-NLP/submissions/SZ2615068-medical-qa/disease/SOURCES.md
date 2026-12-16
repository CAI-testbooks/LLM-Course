# 疾病资料的来源与使用范围

本目录将《知医 · 中文医疗领域问答系统》源码和评测接入原医疗领域 RAG 问答系统。保留原项目的 FastAPI、Qwen3-0.6B、指南库、研究问答库、文献与模拟门诊。第三次迭代的实验均在本项目重跑。

| 来源 | 本项目中的用途 |
|---|---|
| 知医的 `app/engine.py`、`app/ranking.py` | 复用 BGE 的 512 维 CLS 编码与分数融合。模型和数据统一放在 `.cache/semantic/` |
| 知医的 `scripts/setup.py`、`scripts/build.py` | 采用固定文件校验值和分块规则，在 [build.py](./build.py) 生成只读检索所需的 SQLite 和 FTS5 索引 |
| 知医的 `app/retrieval.py` | 在 [retrieval.py](./retrieval.py) 改用上轮采纳的资料标识恢复病名，保留歧义澄清与证据筛选 |
| 知医的 `data/authority.json` | [19 份中文摘要](./authority.json) 以 `ref-编号/字段` 关联机构页面。第四次迭代更新了成人中耳炎条目。摘要为中文整理，原文以机构页面为准 |
| 知医的 `tests/cases.json`、`tests/gold_sources.json` | [疾病用例](../eval/disease_cases.json)和[标注来源](../eval/disease_gold.json)仅用于离线打分，不进索引或提示词 |
| 知医的 `scripts/cmedqa.py` | [候选排序评测](../evaluate_ranking.py) 使用本项目上一轮的固定 100 题，重算四种排序，按答案 ID 处理并列 |

### 第四次迭代的来源修订

- `ref-17/症状` 保留原主题和字段编号。旧版的[儿童资料](https://www.nidcd.nih.gov/health/ear-infections-children)不能用于成人问答，改用[约翰斯·霍普金斯医学中心的成人资料](https://www.hopkinsmedicine.org/health/conditions-and-diseases/otitis-media-middle-ear-infection-in-adults)重新撰写摘要，并重建索引。核对历史结果时需同时查看版本、URL 和索引摘要值。
- 参考 NHS 的[花粉症](https://www.nhs.uk/conditions/hay-fever/)与[过敏性鼻炎](https://www.nhs.uk/conditions/allergic-rhinitis/)说明，将花粉症相关问法引到已有的过敏性鼻炎症状资料。别名仅供检索，不能由此诊断病因。保留“花粉过敏性哮喘”独立主题。

## 可以核对的资料

- [中文医疗知识图谱 medical.json](https://github.com/liuhuanyong/QASystemOnMedicalKG/blob/643eccb0dc53635cc14a9a9f3cdb39372a80af62/data/medical.json) 按源文件实际行号和字段定位。举例来说，`kg-422/科室` 对应第 422 行的 `cure_department`。文件过大时，下载后用文本编辑器跳到对应行。字段内容经规范化、清洗与截短，不展示药品推荐、厂商、费用或治愈率。
- [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 使用 [固定版 ONNX INT8 和分词器](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781)，每个片段最多编码 128 个词元。长文由 Qwen 处理，BGE 的截断上限与生成模型的上下文窗口分开计算。
- [原指南与世卫组织资料目录](../sources/README.md)和疾病库分别统计。疾病库 8,818 份文档涵盖 8,799 个主题，19 份摘要与病名条目存在重叠，部分网址也与原资料相同。不能将两库数字相加当作独立文献数。
- [cMedQA2](https://github.com/zhangsheng93/cMedQA2) 测试题只用于候选排序。原训练问答仅用于匹配相似问法。公开数据和权重由使用者按上游说明下载，本仓库未随代码分发原始语料、数据库或模型。

## 适用范围

这套系统用于课程演示与健康科普。公开百科可能陈旧或有误，规则也可能漏判人群、过时内容和个体诊疗需求。点开编号可检查出处，不能据此认定回答通过医学审查。请勿输入真实病历或身份资料。
