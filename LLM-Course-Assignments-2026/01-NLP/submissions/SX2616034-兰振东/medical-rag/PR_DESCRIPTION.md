<!-- PR 标题：[作业01-NLP] SX2616034 兰振东 - 中文医学领域RAG问答系统 -->

## 作者与方向

- 学号：SX2616034
- 姓名：兰振东
- 组员：BF2616002 鲍家坤
- 作业方向：01-NLP
- 项目与领域：医据，中文医疗知识 RAG 问答系统。

## 代码与 Demo

- 目标代码仓库：https://github.com/CAI-testbooks/LLM-Course
- 提交代码仓库：https://github.com/RichardLanCode/LLM-Course ，分支 `assignment/01-nlp-sx2616034`。
- 课程 PR：https://github.com/CAI-testbooks/LLM-Course/pull/105
- 本次代码目录：`LLM-Course-Assignments-2026/01-NLP/submissions/SX2616034-兰振东/medical-rag/`
- Demo：http://127.0.0.1:8000 （需按 README 在本机启动；没有已发布的公网 Demo，不能供异地直接访问。）
- Demo 截图：作业目录 `artifacts/demo/knowledge.jpg`、`multiturn.jpg`、`multiturn_boundary.jpg`、`refusal.jpg`。
- 报告：`SX2616034-兰振东-01-NLP.md`。
- 附录：`notebooks/SX2616034-兰振东-01-NLP-附录.ipynb`，免费 Colab T4 流程，本次输出为空。

本次通过个人 fork 向课程仓库提交。课程仓库固定提交 `dba9b6e576c91f330885aea359832194c2c7ae1d` 未包含 `.github/pull_request_template.md`，按题目逐项填写，并提供作业目录内模板。实际 PR 链接见 `SUBMISSION_STATUS.md`。

## 数据、方法与评估

- 数据：从 cMedQA2 官方训练问题清洗得到 6,000 条 QA（5,772 个不同问题），加上官方候选答案和 8 篇 WHO 中文事实清单；最终 23,881 文档、23,976 块。固定数据快照、官方开发/测试划分、规则脱敏、去重和 SHA256 回执。
- 权利边界：非商业教学研究，原始 QA/完整网页、模型权重和索引不随代码发布；数据下载脚本与来源许可说明齐全。
- 模型与检索：Qwen2.5-0.5B-Instruct Q4_K_M CPU 推理；BGE ONNX int8、SQLite-vec/FTS5，支持密集、BM25/RRF 和词法重排。开发集选参结果 BM25 权重为 0，未声称测试融合进一步改善。
- 多轮与长上下文：隔离会话与用户问题检索记忆；65,536 YaRN 配置下实际接收 33,796 tokens，单针找回成功。单个英文合成记忆探针不代表全面中文医疗长文准确率。
- 引用与拒答：Qwen 输出受 JSON Schema 约束的来源编号/`NONE`，程序逐字引用；证据阈值、个人治疗边界与格式校验。公共 API 对个人治疗拒答不展示社区治疗片段。
- cMedQA2 固定 128 题候选选择：LSA Top-1=28.13%，BGE Top-1=79.69%。
- 自建 40 题开发功能集：自由生成准确率 55%、引用 F1=0、拒答正确率 60%；最终 72.5%、0.6778、100%。最终 11/30 个知识回答仍未通过关键事实检查。
- 来源幻觉：基线共享上下文模型辅助核查 3/55=5.45%；最终 199 原文片段机械匹配 0%。分段方式不同；这是来源忠实口径，不是临床正确率。
- 检查：核心 pytest、ruff、数据/报告/Notebook/链接完整性、真实 Web 问答和拒答检查；回执在 `artifacts/validation.json` 与 `artifacts/demo/`。
- 未执行：Colab GPU、LoRA/QLoRA、临床专家盲测。没有伪造训练结果或历史 commit。否定追问过度拒答的额外失败截图已保留。

## 提交检查

- [x] 代码、依赖、启动和完整复现脚本齐全
- [x] 报告使用学号-姓名-01-NLP命名，包含表格、曲线、问题分析与未来工作
- [x] 附录按学号-姓名-01-NLP-附录命名
- [x] 数据至少5k条，记录固定划分和来源
- [x] 模型真实执行，多轮、引用、拒答与>32k输入回执可核验
- [x] 报告区分实测、未执行训练和开发评价
- [x] 本次更新及后续计划已填写

## 本次更新与后续计划

- 本次：首次提交中文医疗 RAG 的完整代码、实测结果、报告、截图和 Colab 附录；实验版本记录在 `EXPERIMENT_LOG.md`，不能折算为过往 commit 次数。
- 后续：实际运行 Colab Qwen2.5-7B 与可选 QLoRA；补充独立医疗评价集、专家来源审核、中文多位置长上下文验证、重排器和拒答校准；每次真实更新保留新指标与报告。
