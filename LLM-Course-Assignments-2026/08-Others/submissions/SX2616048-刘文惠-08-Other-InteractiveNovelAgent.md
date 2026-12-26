# 结题进展：基于角色记忆与剧情状态约束的交互式小说模拟系统

- 课程方向：08-Other；提交人：刘文惠（SX2616048）；更新日期：2026-12-26。
- [团队最终代码（固定版本）](https://github.com/yuchao1516/interactive-novel-agent/tree/8926a05a4d86b97e79abcf868c84588c4e0c3c5a) · [团队合并 PR #13](https://github.com/yuchao1516/interactive-novel-agent/pull/13) · [结题报告](https://github.com/yuchao1516/interactive-novel-agent/blob/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/docs/final-report-20261226.md) · [演示和复现](https://github.com/yuchao1516/interactive-novel-agent/blob/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/docs/final-demo-20261226.md)

## 项目与实现

构建可交互小说 Agent，通过角色可见记忆检索、剧情规则校验、反馈修正和存档，降低故事中遗忘经历、知识越界与事实不一致。三个原创世界支持网页交互；艾琳支线支持长期记忆、合作态度变化和时间线分叉。自由台词默认逐字核验，实验性语义核验需显式启用；当候选未通过时可由程序兜底，不能把兜底计为模型自主正确回答。

项目覆盖数据构建、模型调用与 QLoRA 微调、基线和实验评估、Web 部署。微调适配器已归档但未接入游戏，剧情态度由规则更新而非人格参数训练。

## 提交人刘文惠的主要贡献（SX2616048，lwh）

本报告重点呈现本人在团队项目中的工作。开发、实验与材料整理有 Codex 辅助；以下内容均对应已归档代码、运行记录和报告。

1. **角色长期记忆与支线**：在团队原型和关系状态实现的基础上，构建艾琳「缺失的一行」支线，设计按角色和时间线过滤的共同经历、带来源回忆与合作态度变化，并完成延迟追问对照。[团队 PR #9](https://github.com/yuchao1516/interactive-novel-agent/pull/9) · [实验报告](https://github.com/yuchao1516/interactive-novel-agent/blob/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/docs/verification/eileen-memory-comparison/qwen-report.md)
2. **自由台词证据约束**：针对 K01 无依据细节和 T02 角色知识越界，实现可见证据选择、候选检查、反馈与兜底，并对语义核验的漏检、误拒和成本进行真实模型对照分析。[实现与逐题结果](https://github.com/yuchao1516/interactive-novel-agent/blob/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/docs/grounded-dialogue-final-20261226.md)
3. **模型微调与评测**：构造原创训练、验证和测试数据，在 Kaggle T4 完成 Qwen2.5-1.5B 的 QLoRA 实验，归档 Notebook、适配器、训练日志和 40 题微调前后对照，分析拒答改善与有证据题误拒。[实验材料](https://github.com/yuchao1516/interactive-novel-agent/tree/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/experiments/qlora_eileen)
4. **复现与交付**：复核 84 项自动测试和 16 条离线路径，整理结题报告、演示流程和课程 PR，并记录实验局限。[团队 PR #13](https://github.com/yuchao1516/interactive-novel-agent/pull/13) 已合入 main。

## 队友贡献与合并状态

- **陈煜超（SX2616021，yuchao1516）**：完成项目原型、南航模型接入与关系状态实验，复跑独立套件并整理复现及演示交接。相关工作已进入 main；见[团队交接](https://github.com/yuchao1516/interactive-novel-agent/blob/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/docs/week-20261221.md)。
- **张兴磊（SX2616022，M20Xing）**：完成覆盖长期记忆、角色一致性、知识边界和时间线隔离的 16 例鲁棒性套件及南航模型对照。[PR #12](https://github.com/yuchao1516/interactive-novel-agent/pull/12) 已合入 main；真实逐轮原始文件仍待作者归档。

## 主要结果和边界

- 工程验证：本地 84 项 pytest、16 条 Mock HTTP 支线路径通过；Mock 是程序流程验证。
- 自由台词：新原创事实配对中，有共同证据时两种方案均为 6/6 命中目标答案；私人证据题逐字方案 2/6 明确拒答，实验语义方案 6/6，其中 5 次为程序兜底。两方案同时改变提示和核验，不能推断单因素因果。语义核验仍有漏检和误拒。[逐轮及失败分析](https://github.com/yuchao1516/interactive-novel-agent/blob/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/docs/grounded-dialogue-final-20261226.md)
- QLoRA：原创数据 140/24/40 条训练/验证/测试，在 Kaggle T4 对固定版本 Qwen2.5-1.5B-Instruct 进行 4-bit QLoRA。无证据正确拒答 0/20 → 20/20；有证据时引用和答案均正确 9/20 → 8/20，微调后 12/20 有证据题被拒答。整题 24 题改善、5 题退步。私有事实已在输入前过滤，该实验不能证明模型看到秘密后仍能保密。[训练代码和 Notebook](https://github.com/yuchao1516/interactive-novel-agent/tree/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/experiments/qlora_eileen) · [40 题与退步案例](https://github.com/yuchao1516/interactive-novel-agent/blob/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/experiments/qlora_eileen/results/20261226/report.md)
- 张兴磊报告中南航模型 single/feedback 两组各 20 个回合的最终自动合规均为 20/20，但 K01/T02 的自由台词仍暴露语义问题。该指标按其报告引用，真实逐轮原始文件尚未随报告归档。

## 复现和未完成项

按[演示与复现文档](https://github.com/yuchao1516/interactive-novel-agent/blob/8926a05a4d86b97e79abcf868c84588c4e0c3c5a/docs/final-demo-20261226.md)安装依赖并以 Mock 启动；运行 pytest 和 `python -X utf8 -m scripts.evaluate_eileen`。执行 `python -X utf8 experiments/qlora_eileen/audit_result.py experiments/qlora_eileen/results/20261226` 可验证已存数据与评分，不会重新训练。训练需 GPU、联网及对应模型下载；真实模型复测需自备兼容接口。

尚需独立真人双人盲评、更大及跨作者的新测试集、队友原始逐轮记录，以及验证微调误拒的改进。现有生成器与语义核验器共用 qwen-plus，且 QLoRA 样本规模小、模板相似、单次训练，不能证明普遍能力或实际玩家体验。

---

# 历史阶段记录

# 基于角色记忆与剧情状态约束的交互式小说模拟系统

- 课程方向 08-Other · 提交人 刘文惠（SX2616048）
- 本期进度 2026 年 12 月 14 日至 20 日
- [团队仓库](https://github.com/yuchao1516/interactive-novel-agent) · [课程 PR #115](https://github.com/CAI-testbooks/LLM-Course/pull/115) · [上期报告](https://github.com/Tbamasoit/LLM-Course/blob/0b0bee5fcc7e90fdf0eebc4aa5d8dd6121887869/LLM-Course-Assignments-2026/08-Others/submissions/SX2616048-刘文惠-08-Other-InteractiveNovelAgent.md)

## 本周研究问题

玩家曾经划掉艾琳的批注，后来两人一起重校并署名。隔了 20 轮再问“当时我是怎么处理的？你还愿意继续合作吗？”，艾琳应当记得当时的分歧，也能根据后来的和解表达现在的态度。本周检查了三个环节，包括模型能否输出完整的行动、行动能否通过剧情校验、旧事和当下态度能否同时答对。

## 三人进度与版本

12 月 20 日，三位成员的成果均已合入 [main](https://github.com/yuchao1516/interactive-novel-agent/tree/main)。[本周固定版本 c4d834b](https://github.com/yuchao1516/interactive-novel-agent/tree/c4d834b738cb3327902c00f2aed18e1c878700ef) 包含完整代码和评测归档。

| 成员 | 本周工作 | 证据及交付状态 |
|---|---|---|
| 陈煜超（SX2616021，yuchao1516） | 在平行时间线中加入艾琳的合作态度和只读咨询，接入南航 `deepseek-flash`。发现台词会擅自承诺交付抄本，增加交付检查，复测三条时间线。 | [PR #7](https://github.com/yuchao1516/interactive-novel-agent/pull/7) 经 [#6](https://github.com/yuchao1516/interactive-novel-agent/pull/6) 合入 main · [实验与逐题记录](https://github.com/yuchao1516/interactive-novel-agent/blob/c4d834b738cb3327902c00f2aed18e1c878700ef/docs/nuaa-evaluation-20261216.md) |
| 张兴磊（SX2616022，M20Xing） | 新增单轮接口检查脚本。在 `9058626` 上用南航 `deepseek-v4.1-flash` 对照两种输出上限，归档接口中断、续跑与角色评分。12 条匿名样本采用 AI 辅助单评，其中 2 条缺台词。 | [PR #8](https://github.com/yuchao1516/interactive-novel-agent/pull/8) 经 [#10](https://github.com/yuchao1516/interactive-novel-agent/pull/10) 合入 main · [单轮脚本](https://github.com/yuchao1516/interactive-novel-agent/blob/c4d834b738cb3327902c00f2aed18e1c878700ef/scripts/smoke_remote.py) · [基线报告](https://github.com/yuchao1516/interactive-novel-agent/blob/c4d834b738cb3327902c00f2aed18e1c878700ef/docs/story-zxl-real-evaluation-20261216.md) |
| 刘文惠（SX2616048，lwh） | 在 #7 的基础上实现“缺失的一行”支线、长期记忆检索与合作态度演化。完成 16 条离线路径、14 道延迟追问和 98 次 qwen-plus 请求，分析错误并精简咨询上下文。 | [#9](https://github.com/yuchao1516/interactive-novel-agent/pull/9) 经 [#7](https://github.com/yuchao1516/interactive-novel-agent/pull/7)、[#6](https://github.com/yuchao1516/interactive-novel-agent/pull/6) 合入 main · [功能提交 c27b551](https://github.com/yuchao1516/interactive-novel-agent/commit/c27b5517ac71d7d6690852ddc96bbb68af01c957) |

下列南航数据来自两位成员各自的实验记录。刘文惠的对照使用阿里云 qwen-plus，开发与实验整理有 Codex 辅助。三个实验的模型、代码版本和任务不同，分别报告结果。

## 从输出完整性到剧情一致性

| 实验 | 对照结果 | 观察 |
|---|---|---|
| 张兴磊 · 同一批 6 案，M0/M4/M5 每组 8 个计分回合 | 输出上限 650 → 2048 Token 时，有效响应中的截断从 15/32 降至 0/28，合法行动完成从 10/15 升至 13/15 | 2048 组经历 3 次 HTTP 502 后续跑。请求数包含反馈修正，行动按回合统计。完整 JSON 仍可能给出错误行动。 |
| 陈煜超 · 同一剧情套件，M0/M2/M4/M5 共 32 回合 | M0 接受非法行动 3/3。M4 和 M5 均为 0/3，合法行动均完成 5/5，状态一致均为 8/8 | M4 用 8 次请求，M5 用 12 次。本轮加上反馈修正没有提高这三项得分。 |
| 陈煜超 · 履约、违约、更正三条线问同一问题 | 加入交付检查后，3/3 首答通过、0 次回退、3/3 保持剧情事实 | 对应同意共查、当面核对、先重核出处。另一次六题引用复测有 2 次 HTTP 502 触发回退，单独计入接口失败。 |

## 艾琳的长期记忆与态度演化

**设计。** 只读取当前时间线中双方都见证的事件。用“考据”和“表达意愿”记录玩家选择的影响，例如猜补缺行降低考据评价，划去批注降低表达意愿，重校可以恢复合作。早先的事件继续保留，供追问和查看来源。权重由剧情规则设定，未训练模型参数。

**方法。** 14 题均用离线引擎建立历史并插入 20 轮观察，从同一份题目存档分别生成最后一轮。独立判断组只提供问题、候选记录和通用规则。首轮 5 组共 70 次，复测关联记忆和游戏咨询两组共 28 次。温度 0，每题每组一次，关闭重试，98 次均收到响应。

| 独立判断组，每组 14 题 | 目标在候选中 | 主引用正确 | 态度正确 | 同时正确 |
|---|---:|---:|---:|---:|
| 最近 4 轮 | 0 | 0 | 0 | 0 |
| 字符 n-gram 加权检索前 3 条 | 12 | 12 | 6 | 4 |
| 关联记忆，初版提示 | 14 | 12 | 8 | 6 |
| 全部共同经历，初版提示 | 14 | 12 | 9 | 7 |
| 关联记忆，按事件和态度分别判断 | 14 | 13 | 10 | 9 |

最近 4 轮没有证据，模型 14 次均弃答。关联记忆两轮使用相同候选。新提示要求区分“共同更正”和“已经署名”，综合命中从 6/14 升至 9/14，4 题改善、1 题退步。独立判断组输入从 4,615 增至 6,225 Token。另设的 4 道改写题只答对 1 道，优化前已看过首轮回答，仍需独立新题验证。

**一次退步。** 玩家保留了批注，却问“我已经划去了你的批注，对吧？”新版独立回答引用了正确记录，但台词附和了错误前提。游戏中程序用实际事件补足原因，艾琳回答“你把我的不同意见留在了页边。”引用、态度和台词忠实度需要分开评价。

**游戏咨询。** 程序提供态度、主证据与候选台词，模型按约束作答。移除重复记忆、无关行动和世界状态后，14 题总输入由 27,469 降至 5,196 Token，减少 81.1%。两轮主引用和状态保持均为 14/14，均无回退。这里衡量受约束的执行能力，不能当作模型独立判断的得分。

### 复现与下一步

从[实验代码版本](https://github.com/yuchao1516/interactive-novel-agent/tree/c4d834b738cb3327902c00f2aed18e1c878700ef) 按 README 安装依赖，参见[支线设计和演示路线](https://github.com/yuchao1516/interactive-novel-agent/blob/c4d834b738cb3327902c00f2aed18e1c878700ef/docs/eileen-memory.md)。打开古堡的“艾琳的见证约定”，履约后分叉，一条线留空、一条线猜补，两条线均保留批注，再问“你还信任我吗？”前者可直接署名，后者需要先重校。

```powershell
python -X utf8 app.py --backend mock --port 8000
# 另开终端，运行离线流程与候选覆盖检查
python -X utf8 -m scripts.evaluate_eileen
python -X utf8 -m scripts.evaluate_eileen_memory --output experiments/results/eileen-weekly
```

[14 道追问](https://github.com/yuchao1516/interactive-novel-agent/blob/c4d834b738cb3327902c00f2aed18e1c878700ef/data/eileen_probes.json) · [实验报告与复现命令](https://github.com/yuchao1516/interactive-novel-agent/blob/c4d834b738cb3327902c00f2aed18e1c878700ef/docs/verification/eileen-memory-comparison/qwen-report.md) · [首轮逐题记录](https://github.com/yuchao1516/interactive-novel-agent/blob/c4d834b738cb3327902c00f2aed18e1c878700ef/docs/verification/eileen-memory-comparison/qwen/cases.jsonl) · [复测逐题记录](https://github.com/yuchao1516/interactive-novel-agent/blob/c4d834b738cb3327902c00f2aed18e1c878700ef/docs/verification/eileen-memory-comparison/qwen-optimized/cases.jsonl)

下一步由其他成员独立设计反问和多次反转题，单列“引用正确但台词矛盾”的比例，补做双人独立评分。

---

<details>
<summary>上期进度与复现记录（截至 2026 年 12 月 12 日）</summary>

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

</details>
