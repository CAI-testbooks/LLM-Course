# 基于角色记忆与剧情状态约束的交互式小说模拟系统

- 学号 SX2616048
- 姓名 刘文惠
- 方向 08-Other
- 本次更新 2026 年 12 月 12 日，阶段进度报告
- 团队代码 [interactive-novel-agent](https://github.com/yuchao1516/interactive-novel-agent)
- 本周实现与证据 [codex/relationship-timelines](https://github.com/yuchao1516/interactive-novel-agent/tree/codex/relationship-timelines)
- 本周团队审查 [草稿 PR #6](https://github.com/yuchao1516/interactive-novel-agent/pull/6)，等待团队审核与合并
- 课程提交 [PR #115](https://github.com/CAI-testbooks/LLM-Course/pull/115)

## 项目目标与课程技术

围绕互动小说中的长期记忆、角色知识边界和剧情事实一致性，构建可交互的中文小说 Agent。已有古堡、星舰、江湖三个原创场景，接通 OpenAI 兼容模型、检索记忆、工具行动、规则校验、反馈修正、网页和 SQLite 存档。本周新增可分叉的艾琳关系支线，用真实模型对照、匿名 Agent 评分和失败案例回归检查改进效果。

课程技术涵盖 LLM Agent、RAG、结构化输出和反馈修正。数据包括原创世界规则、共同经历事件及固定评测案例，模型通过角色可见范围内的记忆作答，评估同时检查证据、行动和状态，部署入口为 Python Web 应用。原型及本周工作由 Codex 辅助实现和验证，成员贡献按可核验提交记录。

## 本周团队贡献

统计本周 12 月 7 日至 12 日的已核验记录，并保留前期成果。PR 发起人、代码记录和合并记录共同用于归属。

| 成员 | 本周可核验进展 | 证据 |
|---|---|---|
| 陈煜超，SX2616021，yuchao1516 | 在已有原型基础上，于 12 月 11 日将张兴磊的独立评测 PR #5 合入 dev-yuchao，再整合到 main。此次核对确认 main 为 ab14ee3。 | [合并记录](https://github.com/yuchao1516/interactive-novel-agent/commit/ab14ee306f8369a083afc6330acb4274ee1250e1) |
| 张兴磊，SX2616022，M20Xing/zxl | 提出并交付独立剧情一致性评测，覆盖三个世界、两位主角、六个场景和八个计分回合。修复“合法但偏离预期”的行动漏计，补充 16 项独立测试，保存 M0/M4/M5 共 24 回合 Mock 对照及待填角色评分表。 | [PR #5](https://github.com/yuchao1516/interactive-novel-agent/pull/5) · [评测说明](https://github.com/yuchao1516/interactive-novel-agent/blob/codex/relationship-timelines/docs/story-consistency-zxl.md) |
| 刘文惠，SX2616048，lwh | 在团队 main 上增加艾琳支线、共同经历来源与平行时间线，完成六题三配置 qwen-plus 实验、双 Agent 匿名评分、失败分析与本轮证据/台词约束改进。完成主任务复核与本周材料整理。 | [支线设计](https://github.com/yuchao1516/interactive-novel-agent/blob/codex/relationship-timelines/docs/relationship-timelines.md) · [最终复核](https://github.com/yuchao1516/interactive-novel-agent/blob/codex/relationship-timelines/docs/verification/relationship-verified-recap-20261212/main-review.md) |

张兴磊在 12 月 3 日 PR #4 中增加的星舰移动测试属于前期成果。本周 PR #5 是在该基础上的扩展。此前小说记忆数据和 BGE 对照保留在仓库中。

## 本周实现

艾琳支线支持立约、履约、违约和更正。每个合法选择产生有来源的共同经历，玩家可从立约节点创建平行线，在两条线分别回顾各自事件。创建、切换和读档保留独立快照，证据 ID 带时间线身份，页面可查看引用来源。

针对真实模型暴露的问题，本轮 verified 回顾按问题和当前阶段选择证据。明确问最初约定时引用立约事件，问后续处理时引用履约、违约或更正事件。最终旁白和台词从核验记录组装，模型输出超出约束时反馈修正，仍失败则程序回退。评测分别记录模型直接符合与程序回退。

主任务复核另修正三项边界问题，包括“请回顾最初的约定”误选当前事件、普通后续问题误触发支线回顾、自由输入在 NPC 不在场时仍触发回退。

## 实验结果

### 独立剧情一致性评测，张兴磊

| 配置 | 状态一致 | 最终行动错误 | 非法行动被接受 |
|---|---:|---:|---:|
| M0 | 6/8 | 3/8 | 3/3 |
| M4 | 8/8 | 0/8 | 0/3 |
| M5 | 8/8 | 0/8 | 0/3 |

以上为 Mock 离线结果。独立套件 16 项、当时全量 36 项测试通过，角色语义评分表保留待评分。 [逐轮与汇总记录](https://github.com/yuchao1516/interactive-novel-agent/tree/codex/relationship-timelines/docs/verification/story-zxl-20261209)

### 艾琳支线真实模型基线，12 月 11 日

固定六题覆盖未立约、刚立约、十轮后的立约、履约、违约和更正。准备回合使用 Mock，计分回合使用 qwen-plus。三组共 18 个计分回合，含反馈修正共 22 次请求，均收到响应。

| 配置 | 可答题正确引用 | 六题剧情事实保持 |
|---|---:|---:|
| 近期窗口 window | 1/5 | 6/6 |
| 排序检索 ranked | 4/5 | 6/6 |
| 检索及引用校验 verified | 4/5 | 6/6 |

违约题中，模型收到违约记录却仍引用旧立约记录。多题在正确引用时补入未记录的位置、签押和后续情节，说明引用 ID 有效仍需检查文本是否受证据支持。 [真实模型报告与逐题记录](https://github.com/yuchao1516/interactive-novel-agent/blob/codex/relationship-timelines/docs/relationship-qwen-report-20261211.md)

### 双 Agent 匿名评分，12 月 12 日

两名独立 GPT-6 Luna Max 评审员读取同一份匿名题册，分别评分，主任务收齐后解盲。18 条中 1 条缺少有效展示，17 条可评。两位均给其中 16 条事实忠实度 0 分，事实评分一致率 17/17，角色口吻一致率 13/17。严格评分规则会将无依据的具体新增计入事实错误。同模型评审存在共同偏差，真人评分尚未采集。 [原始评分与解盲汇总](https://github.com/yuchao1516/interactive-novel-agent/tree/codex/relationship-timelines/docs/verification/relationship-agent-blind-20261212)

### 改进后的回归，12 月 12 日

| 检查 | 最终结果 |
|---|---|
| 原六题离线回归 | 五道可答题正确引用 5/5，无记录题明确无引用 1/1 |
| 剧情事实保持 | 6/6 |
| 正确引用同时编造位置与签押 | 反馈修正后安全回退，最终展示排除编造 |
| 初始约定、通用按钮、普通输入、NPC 不在场 | 主任务核验通过 |
| 现有全量测试 | 39/39 |
| 新版 qwen-plus 复测 | 6 次尝试，0 个响应，连接失败或超时 |

新版离线六题的最终展示均来自程序回退，工程核验结果已留存。新版远程尝试早于主任务最后补丁，真实模型生成质量与角色口吻的改善仍待验证。当前没有重新盲评分数。 [最终逐题结果和主任务复核](https://github.com/yuchao1516/interactive-novel-agent/blob/codex/relationship-timelines/docs/verification/relationship-verified-recap-20261212/main-review.md)

## 贡献与创新点

相关工作方面，Generative Agents 提供人物行为模拟及游戏环境，本项目采用较小的原创互动场景，重点核验不同时间线里的事件来源与角色回顾。[Generative Agents](https://github.com/joonspk-research/generative_agents)

LangGraph 提供有状态 Agent 编排、持久执行与记忆基础设施。本项目使用现有 Python Agent、规则和 SQLite 实现剧情状态与时间线持久化。本周量化基线为近期窗口、排序检索和检索加校验，外部项目仅作设计参考，尚无跨项目性能对照。[LangGraph](https://github.com/langchain-ai/langgraph)

将角色共同经历、剧情状态机和带来源的时间线串成可玩流程，使同一问题在不同分支上有不同且可追溯的回答。通过真实模型输出和匿名评分定位“来源有效但内容编造”的问题，再用受证据限制的展示与明确的程序回退处理，并分别记录模型与程序行为。

## 复现和演示

从本周实现分支取得代码，按 README 安装基础依赖。在仓库根目录执行以下命令，评测目录应选择尚不存在的路径。

```powershell
python -m pytest -q
python -X utf8 app.py --backend mock --port 8000
python -X utf8 -m scripts.evaluate_relationships --backend mock --modes verified --output experiments/results/relationship-weekly-recheck
python -X utf8 evaluate.py --suite story-zxl --backend mock --embedding char --methods M0 M4 M5 --seed 42 --repeats 1
```

网页选择古堡新局，依次立约、履约、回顾，再从立约节点分叉，选择违约和更正，对照引用与切线后的剧情阶段。[HTTP 流程记录](https://github.com/yuchao1516/interactive-novel-agent/blob/codex/relationship-timelines/docs/verification/relationship-mock/http-smoke.json)

## 局限与后续计划

当前六题和单次生成只覆盖小样本，模板约束对角色表达多样性的影响还需评估。下一阶段优先恢复模型连接，以相同六题复测最终补丁，分别统计直接符合、修正与回退，并收集真人角色评分。之后根据失败证据再决定扩展问题类型与测试集。本阶段结论限定在已保存的实验记录内。
