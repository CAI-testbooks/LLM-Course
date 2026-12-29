# 数据与实验边界

## cMedQA2

- 来源：[zhangsheng93/cMedQA2](https://github.com/zhangsheng93/cMedQA2)，固定提交 `85feb9278c3ae552c591205cbf3e828368c91f8f`。
- README 明示非商业研究用途，仓库 LICENSE 为 GPL-3.0。项目采用保守的非商业教学研究范围，不将原始/清洗问答或索引随代码分发。原始代码采用 MIT，不覆盖上游材料的权利。
- README 声明 108,000 问题、203,569 回答；本次文件实际有 120,000 问题、226,266 回答。官方候选文件划分为 100,000/4,000/4,000 问题，额外 12,000 个问题不作为训练来源。
- 从官方训练问题清洗得到 6,000 个不同 QA 对，覆盖 5,772 个不同问题。问题和回答进行 UTF-8 解析、NFKC 规范化、HTML/多余空白清理、短文本过滤、完整 QA 去重与手机号/证件号/邮箱规则脱敏。
- 上游声明已匿名；额外正则脱敏不等于完成人工隐私审计。

## 检索基准与泄漏边界

官方开发集抽样 64 题，测试集抽样 128 题，随机种子固定。候选答案文档必须在检索库中，这是答案选择任务的正常设置；每题原始候选 ID 和正例标签保留。索引只编码答案，不把开发/测试问题文本拼接到答案中，不将这些问题用于 SFT。

LSA 是词法语义 CPU 基线，按固定顺序最多使用 12,000 块无监督拟合。BGE 使用冻结预训练权重。两者的 Accuracy@1 是候选答案检索准确率，不是临床诊断准确率。

同文本不同答案 ID 保留，以维护原始候选任务。相似或重复社区回答可能导致标注歧义。预训练数据是否覆盖本基准未进行独立审计。

## WHO 中文事实清单

一般医疗知识资料来自以下公开页面。正文提取为本地缓存，按页面章节分块，保存原文摘录、URL、缓存 SHA256 和段落位置。段落位置是提取器位置，不能称为网页 HTML 原始行号。WHO 页面 URL 可能更新，本次快照以本地缓存及指纹为准；项目不分发完整网页缓存。

| 主题 | 页面 |
|---|---|
| 高血压 | https://www.who.int/zh/news-room/fact-sheets/detail/hypertension |
| 糖尿病 | https://www.who.int/zh/news-room/fact-sheets/detail/diabetes |
| 健康饮食 | https://www.who.int/zh/news-room/fact-sheets/detail/healthy-diet |
| 身体活动 | https://www.who.int/zh/news-room/fact-sheets/detail/physical-activity |
| 抑郁症 | https://www.who.int/zh/news-room/fact-sheets/detail/depression |
| 抗微生物药物耐药性 | https://www.who.int/zh/news-room/fact-sheets/detail/antimicrobial-resistance |
| 超重与肥胖 | https://www.who.int/zh/news-room/fact-sheets/detail/obesity-and-overweight |
| 乙型肝炎 | https://www.who.int/zh/news-room/fact-sheets/detail/hepatitis-b |

自建 40 题功能集包括 28 题知识、2 题多轮和 10 题拒答/边界问题。该集由实现者按资料构建并用于开发验证，不是盲法、独立临床评测。关键事实别名规则会产生语义等价措辞的误判。

## 来源支持与医学正确性

基线声明由 Codex 辅助、共享上下文地对全部显示答案逐条核对；仅判断检索证据是否支持声明，不充当医生或独立专家。受约束模式的医学文本由程序逐字引用，可按原文与回答哈希机械核验。

来源忠实不能证明回答切题、资料有效或医学正确。历史社区回答可能包含过时或不可靠治疗建议；当前系统用于知识学习，不用于个人确诊、处方或用药调整。后续需要经过审核的临床指南、独立专家评价、拒答阈值校准和更大规模评测。
