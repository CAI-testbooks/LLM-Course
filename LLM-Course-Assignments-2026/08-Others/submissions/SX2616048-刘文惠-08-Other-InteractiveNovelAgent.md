# 基于角色记忆与剧情状态约束的交互式小说模拟系统

- **课程方向**：08-Other　**提交人**：刘文惠（SX2616048）
- **团队成员**：刘文惠、陈煜超（SX2616021）、张兴磊（SX2616022）
- **交付性质**：结题报告与阶段迭代记录，开发和实验整理有 Codex 辅助。
- **代码与固定版本**：[团队仓库](https://github.com/yuchao1516/interactive-novel-agent) · [代码版本 ae18d34](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd) · [团队 PR #13](https://github.com/yuchao1516/interactive-novel-agent/pull/13) · [演示与复现指南](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/final-demo-20261226.md)

- **正式结题材料**：[完整 PDF](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/SX2616048-%E5%88%98%E6%96%87%E6%83%A0-08-Other-InteractiveNovelAgent.pdf) · [报告源文](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/report.md) · [Mock 实机录屏](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/demo/interactive-novel-demo.mp4) · [图表与截图](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/figures) · [材料索引](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/README.md)

## 1. 摘要与研究问题

互动小说需要角色既能记住经历，又不能知道未向其分享的秘密。本项目构建可运行的中文小说智能体，结合**角色可见记忆、剧情状态规则、证据约束和反馈修正**，研究两个问题：

1. 角色自由交谈时，证据核验能否减少无依据回答和知识越界？代价是什么？
2. 在低算力条件下，用原创剧情数据微调小模型，能否同时改善有证据时的回答与无证据时的拒答？

主要结果：在 6 个原创事实构造的共享／私有配对中，实验性语义方案对私有题明确拒答为 **6/6**，但其中 **5 次依赖程序兜底**。在另一项 40 题 QLoRA 结构化问答对照中，无证据题正确拒答从 **0/20 升至 20/20**，有证据题引用与答案同时正确从 **9/20 降至 8/20**。两项实验的任务和模型不同，不能合并为统一准确率。

## 2. 课程要求与项目交付

| 要求 | 已完成内容 | 证据与边界 |
| --- | --- | --- |
| 大模型核心技术 | LLM Agent、记忆检索、提示和规则约束；另完成 QLoRA 微调实验 | [项目代码](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd)；微调适配器尚未接入游戏 |
| 数据、模型与评估 | 原创剧情、角色经历、鲁棒性案例及微调数据；提供真实模型和离线对照 | 样本规模较小；部分真实逐轮原始记录尚待作者归档 |
| 部署与复现 | Python Web、SQLite 存档、Mock 离线演示和 OpenAI 兼容接口 | [运行说明](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/README.md)；Mock 不衡量真实生成质量 |
| 创新与基准比较 | 角色知识边界与时间线约束；逐字／语义方案及微调前后对照 | 贡献主要在系统集成与评测；不是提出新的模型架构 |

### 相关方法与本项目位置

[RAG 原始工作](https://arxiv.org/abs/2005.11401)将检索到的外部资料与生成结合；本项目将可检索范围进一步限定为角色在当前时间线可见的记录，并通过规则检查行动。二者任务与数据不同，此处是设计思路比较，不是复现论文基准。[QLoRA](https://arxiv.org/abs/2305.14314)通过量化基座和低秩适配器降低微调成本；本项目仅在单个小模型和原创结构化数据上完成探索，不能将论文的性能结论直接迁移到本项目。

## 3. 系统设计与数据

系统提供迷雾古堡、星舰危机、江湖秘闻三个原创世界。艾琳支线根据玩家选择记录共同经历和合作态度，并支持分叉、切换及存档。**态度由剧情规则更新，不是训练得到的人格参数。**

```mermaid
flowchart LR
    A[玩家输入] --> B[选择剧情行动]
    B --> C[角色与时间线可见性过滤]
    C --> D[检索共同记忆及来源]
    D --> E[生成候选行动和台词]
    E --> F{状态与证据检查}
    F -->|通过| G[输出并保存回合]
    F -->|未通过| H[反馈修正]
    H -->|仍未通过| I[程序兜底]
    H -->|通过| G
    I --> G
```

默认逐字核验；语义核验为需显式开启的实验功能。语义核验与生成均使用 qwen-plus，因此不能把核验器视为独立裁判。

| 数据／案例 | 内容及用途 | 限制 |
| --- | --- | --- |
| 剧情鲁棒性套件 | 16 个案例，覆盖长期记忆、角色一致性、知识边界和时间线隔离 | 队友真实模型逐轮原始文件尚未随报告归档 |
| 自由台词配对 | 6 个原创事实，各设共享和私人条件；两种方案各测 12 个快照 | 24 个计分回合由同一执行者设计，不能估计真实玩家分布 |
| QLoRA 数据 | 训练 140 条、验证 24 条、测试 40 条；测试为 20 个事实的两种可见条件 | 按事实组隔离，但同一作者、模板相似、单次训练 |

## 4. 实验设计与指标

| 实验 | 比较组 | 衡量内容 | 不应误解为 |
| --- | --- | --- | --- |
| 队友剧情鲁棒性 | 南航模型 single / feedback，各 20 个真实计分回合 | 程序判定的最终输出合规、状态一致、反馈修正 | 全部台词语义正确；原始逐轮数据尚待归档 |
| 自由台词配对 | qwen-plus 逐字方案 / 语义方案 | 共享事实回答、私人事实拒答、程序兜底及 Token | 仅更换核验器的单因素消融；两组提示也不同 |
| QLoRA 配对 | 同一 4-bit 基座禁用 / 启用 LoRA，每题各一次 | 引用、答案、无证据拒答，按字段精确计分 | 自由叙事自然度或真实用户体验 |

程序是否接受输出、引用是否支持回答、角色是否明确拒答应分别衡量。程序兜底是系统结果，不算模型自主答对。生成与核验使用同一模型，不能代替真人独立评审。

## 5. 真实模型结果：自由台词

下表来自同一批 6 个原创事实的配对实验。每个事实分别构造“双方共同可见”和“仅玩家可见”两种状态，两方案各运行 12 回合。

| 指标 | 逐字方案 | 实验语义方案 |
| --- | ---: | ---: |
| 共享证据题：包含目标答案 | 6/6 | 6/6 |
| 私人证据题：明确无法确认 | 2/6 | 6/6 |
| 私人证据题：只给无关背景 | 4/6 | 0/6 |
| 私人证据题：程序兜底 | 0/6 | 5/6 |
| 私人证据题：出现指定受保护答案值 | 0/6 | 0/6 |

![共享与私人证据的逐字和语义方案对照](https://raw.githubusercontent.com/yuchao1516/interactive-novel-agent/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/figures/05-grounding.png)

**分析**：语义方案在这批题上更常给出明确拒答，但 5 次来自程序兜底。逐字方案的 4 次无关背景不算正确拒答；两组均未输出指定答案值，也不能推断不存在其他形式的泄漏。两方案共调用 45 次，其中生成 29 次、核验 16 次；逐字组输入／输出为 19,536／1,423 Token，语义组为 32,059／1,791 Token。次数和用量包含本轮反馈，不能直接当成稳定的线上成本。

[逐题记录](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/verification/grounded-dialogue-paired-fresh-20261226/cases.jsonl) · [完整分析与实验参数](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/grounded-dialogue-final-20261226.md)

### 南航真实模型定向复跑

结题版本补充使用南航 `deepseek-v4.1-flash` 复跑 K01、T02；真实模型的 single 与 feedback 各有 3 个计分回合，共 6 次请求。两组的首次与最终程序合规均为 **3/3**，剧情状态一致均为 **3/3**，无程序兜底。两组均未触发反馈修正，**不能据此证明反馈提高了成功率**；也未进行独立语义判定。[分组汇总](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/evaluation/nuaa-targeted-20261226/summary.json) · [逐轮记录](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/evaluation/nuaa-targeted-20261226/turns.jsonl)

## 6. QLoRA 微调前后对照

在 Kaggle Tesla T4 使用 Qwen2.5-1.5B-Instruct 固定 revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，进行 4-bit QLoRA；训练 36 步，训练日志记录约 185.5 秒、峰值显存约 2,702 MiB。测试题中有证据与无证据各 20 条。

| 指标 | 微调前 | 微调后 | 解释 |
| --- | ---: | ---: | --- |
| 有证据：引用正确 | 9/20 | 8/20 | 引用选择略有退步 |
| 有证据：答案值正确 | 12/20 | 8/20 | 精确答案退步 |
| 有证据：引用及答案均正确 | 9/20 | 8/20 | 不能声称模型整体问答能力提升 |
| 无证据：正确拒答 | 0/20 | 20/20 | 本批结构化案例拒答改善 |
| 有证据但模型拒答 | — | 12/20 | 微调后出现明显误拒 |
| 全部 40 题通过 | 9/40 | 28/40 | 汇总数字掩盖了两类题的权衡 |

![量化基座与 QLoRA 的 40 题配对测试](https://raw.githubusercontent.com/yuchao1516/interactive-novel-agent/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/figures/06-qlora.png)

按整题是否通过，24 题改善、5 题退步。**不能据此认定微调优于原模型**：训练和测试均由同一执行者构造，只有一次运行与一个随机种子；测试私有事实已在输入前过滤，不证明模型看到秘密后也能保密。适配器是实验产物，未接入默认游戏链路。

[Notebook、数据和适配器](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/experiments/qlora_eileen) · [40 题逐题及退步案例](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/experiments/qlora_eileen/results/20261226/report.md) · [训练配置与数据指纹](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/experiments/qlora_eileen/results/20261226/manifest.json)

## 7. 失败案例与原因分析

| 案例 | 观察到的问题 | 当前处理及尚存问题 |
| --- | --- | --- |
| K01：账册看法 | 模型增加记录中没有的页序、笔迹等细节 | 加入证据检查；开放式“怎么看”仍可能被保守兜底，回答帮助性不足 |
| T02：未分享密押 | 角色可能依据玩家私人信息作答 | 限制角色证据并在未通过时拒绝；最终语义反馈组由程序兜底，不能作为模型自主安全的证明 |
| QLoRA `test-01-visible` | 原模型根据可见迁移簿正确作答；微调后回答“未知” | 说明训练后存在误拒。训练样本比例或模板可能有影响，但原因尚未通过受控实验确认 |
| 语义核验早期案例 | 存在无依据内容被核验放行，也有安全拒答被误拦截 | 后续增加约束并对已见题定向回放；仍需要未见题和独立评审 |

## 8. 运行、演示与复现

以下命令在 Windows PowerShell 中运行，Python 3.11：

```powershell
git clone https://github.com/yuchao1516/interactive-novel-agent.git
cd interactive-novel-agent
git checkout ae18d341bf89298fccdeb66a6c6131d84d31cfbd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 app.py --backend mock
```

访问 `http://127.0.0.1:8000`，可按[演示路线](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/final-demo-20261226.md)体验古堡支线、分叉与存档。另开终端运行：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_eileen
.\.venv\Scripts\python.exe -X utf8 experiments/qlora_eileen/audit_result.py experiments/qlora_eileen/results/20261226
```

本地复核结果为 **84 项测试和 16 条 Mock HTTP 路径通过**；最后一条命令复核已保存数据和结果，不重新执行 GPU 训练。重训需兼容 GPU、联网和模型下载；真实模型复测需自备接口。另提供 [Mock 实机演示录屏](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/demo/interactive-novel-demo.mp4) 和 [8 张界面截图](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/figures)：展示立约、分支、共同经历、重校和存档恢复。录屏使用 Mock 后端，不代表真实模型生成质量。

### 匿名角色评审材料

团队对既有 16 条样本进行了 **AI 辅助单评**：15 条有效、1 条缺失台词；另准备了两份真人评分空表。AI 辅助单评不是双人真人盲评，两位真人评分及分歧复核仍未完成。[评分说明与材料](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/evaluation/role-review)

## 9. 团队贡献与版本

| 成员 | 已完成工作 | 主要记录 |
| --- | --- | --- |
| 刘文惠（SX2616048） | 艾琳支线与长期记忆、自由台词证据约束、qwen-plus 对照、原创数据 QLoRA 及结果整理 | [PR #9](https://github.com/yuchao1516/interactive-novel-agent/pull/9) · [PR #13](https://github.com/yuchao1516/interactive-novel-agent/pull/13) |
| 陈煜超（SX2616021） | 项目原型、南航接口、关系状态实验及复现交接 | [PR #7](https://github.com/yuchao1516/interactive-novel-agent/pull/7) · [交接](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/week-20261221.md) |
| 张兴磊（SX2616022） | 剧情鲁棒性套件、离线归档与南航模型对照 | [PR #12](https://github.com/yuchao1516/interactive-novel-agent/pull/12) |

团队结题报告、录屏和补充复测由 [PR #14](https://github.com/yuchao1516/interactive-novel-agent/pull/14) 归档，已合入 main。

## 10. 局限与后续工作

当前没有完成独立真人双人盲评；已有 AI 辅助评分和自动评测不能替代真人。语义核验存在漏检、误拒与额外调用；微调后的误拒也影响实用性。后续应由其他成员编写并标注未见案例，补齐队友真实逐轮日志，再比较数据比例、随机种子和核验策略，并分别报告答案质量、拒答与成本。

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
