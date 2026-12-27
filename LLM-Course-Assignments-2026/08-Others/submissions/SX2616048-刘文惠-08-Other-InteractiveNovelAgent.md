# 幻境 · 基于角色记忆与剧情状态约束的交互式小说模拟系统

**方向 08-Other · 最终作业**  
**提交人** 刘文惠（SX2616048）  
**团队成员** 刘文惠（SX2616048）、陈煜超（SX2616021）、张兴磊（SX2616022）

[公开代码仓库](https://github.com/yuchao1516/interactive-novel-agent) · [结题版本 ae18d34](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd) · [正式报告 PDF](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/SX2616048-%E5%88%98%E6%96%87%E6%83%A0-08-Other-InteractiveNovelAgent.pdf) · [实机演示录屏](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/demo/interactive-novel-demo.mp4) · [复现路线](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/final-demo-20261226.md)

## 1. 选题与系统设计

互动小说中的角色要记得自己经历过的事，也要遵守当前位置、手中物品和所处时间线的限制。我们把这个问题放进可玩的系统中，用三套原创世界验证从自然语言输入到行动、对白、存档的完整流程。古堡支线允许从同一节点分叉，比较不同选择如何改变艾琳的合作态度，并查看她为什么这样说。

标准 RAG 将外部资料带入生成上下文。本项目把可检索内容限定为当前角色和时间线可见的故事记录，再由剧情引擎检查行动前置条件与候选输出。对白可追溯到具体回合，态度随共同经历按剧情规则更新。QLoRA 则作为单独实验，考查低算力下能否教会小模型在有证据和无证据时作出不同选择。[RAG 原始论文](https://arxiv.org/abs/2005.11401) · [QLoRA 原始论文](https://arxiv.org/abs/2305.14314) · [完整报告第 1–3 章](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/report.md)

```mermaid
flowchart LR
    A[玩家输入] --> B[选择剧情行动]
    B --> C[检索角色在当前时间线的可见记录]
    C --> D[生成行动与对白候选]
    D --> E{检查剧情状态和证据}
    E -->|通过| F[提交剧情更新与存档]
    E -->|退回| G[反馈修正或程序兜底]
    G --> H[显示可核验回复]
    F --> H
```

## 2. 三位成员的可核验工作

| 成员 | 系统开发 | 实验与交付 | 对应团队 PR |
| --- | --- | --- | --- |
| **刘文惠（SX2616048）** | 实现艾琳支线、平行时间线、长期记忆与自由台词证据核验 | 完成 14 道延迟追问、12 个共享／私人快照的双方案对照；在 Kaggle T4 训练 QLoRA 并归档 40 题结果，整理课程报告与交付 | [#6](https://github.com/yuchao1516/interactive-novel-agent/pull/6) · [#9](https://github.com/yuchao1516/interactive-novel-agent/pull/9) · [#13](https://github.com/yuchao1516/interactive-novel-agent/pull/13) |
| **陈煜超（SX2616021）** | 搭建三个原创世界的可运行原型，接入南航模型，完善关系状态与只读咨询 | 完成四配置 32 计分回合的南航对照，组织 6 次请求的结题定向复测，归档完整报告、实机录屏和实验图表 | [#1](https://github.com/yuchao1516/interactive-novel-agent/pull/1) · [#7](https://github.com/yuchao1516/interactive-novel-agent/pull/7) · [#14](https://github.com/yuchao1516/interactive-novel-agent/pull/14) |
| **张兴磊（SX2616022）** | 增补星舰移动回归与独立剧情一致性测试，扩展到长期记忆、角色一致性、知识边界与时间线隔离 | 建立 16 个独立鲁棒性用例，覆盖 36 个离线计分回合，完成两组各 20 个计分回合的南航真实模型对照 | [#4](https://github.com/yuchao1516/interactive-novel-agent/pull/4) · [#5](https://github.com/yuchao1516/interactive-novel-agent/pull/5) · [#8](https://github.com/yuchao1516/interactive-novel-agent/pull/8) · [#12](https://github.com/yuchao1516/interactive-novel-agent/pull/12) |

开发与材料整理使用 Codex 辅助。团队分工见[完整报告第 12 章](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/report.md)。

## 3. 实验结果速览

| 问题 | 同批样本的对照结果 | 口径与证据 |
| --- | --- | --- |
| 剧情规则能否拦住非法行动？ | 四配置南航实验中，M0 接受非法行动 **3/3**，M4 与 M5 均为 **0/3**，两组合法行动均完成 **5/5** | 32 个总计分回合。 [报告第 5.9 节](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/report.md) |
| 历史拉长后能否找到旧事并判断态度？ | 在相同候选记录上，改写提示后主引用和态度同时正确从 **6/14 升至 9/14**。受限咨询的输入总量从 **27,469 降至 5,196 Token**，主引用保持 **14/14** | 独立判断与程序提供证据的受限咨询分别计分。 [长期记忆对照](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/verification/eileen-memory-comparison/qwen-report.md) |
| 可见性约束如何影响自由台词？ | 逐字与实验语义方案在共享条件下均 **6/6** 命中目标；私人条件下明确拒答从 **2/6 到 6/6**，其中语义方案 **5 次为程序兜底** | 两组同时调整提示与核验。 [逐题与调用记录](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/grounded-dialogue-final-20261226.md) |
| 低算力微调改变了什么？ | 40 题配对中，无证据正确拒答从 **0/20 到 20/20**，有证据时引用与答案均正确从 **9/20 到 8/20** | 固定 Qwen2.5-1.5B-Instruct 量化基座，Kaggle T4，36 个训练步。适配器作为实验产物发布。 [训练与逐题记录](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/experiments/qlora_eileen/results/20261226/report.md) |
| 结题版本能否复跑？ | **84 项自动测试、16 条离线 HTTP 路线通过**。南航 K01/T02 定向复测共 6 次请求，两组分别 **3/3** 通过程序判定 | 工程回归与模型复测分别报告。 [复现路线](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/final-demo-20261226.md) · [模型复测](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/evaluation/nuaa-targeted-20261226/summary.json) |

![同一批共享和私人证据问题的逐字与语义方案结果](https://raw.githubusercontent.com/yuchao1516/interactive-novel-agent/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/figures/05-grounding.png)

图 1　按共享和私人条件分别计数。程序兜底单列，便于判断改善来自哪里。

![同一量化基座开启适配器前后的配对结果](https://raw.githubusercontent.com/yuchao1516/interactive-novel-agent/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/figures/06-qlora.png)

图 2　40 题微调对照按题型拆分，图中各指标保留分母。案例分析、评分口径与实验局限见[完整报告第 7–11 章](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/report.md)。

## 4. 演示、复现与版本记录

录屏从艾琳立约开始，在同一节点分出不同选择，展示两条线的合作态度、对白证据、重校和存档恢复。演示使用 Mock 后端，真实模型结果可通过表中记录核对。[录屏](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/demo/interactive-novel-demo.mp4) · [界面截图](https://github.com/yuchao1516/interactive-novel-agent/tree/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/deliverables/20261226/figures)

Windows PowerShell，Python 3.11。

```powershell
git clone https://github.com/yuchao1516/interactive-novel-agent.git
cd interactive-novel-agent
git checkout ae18d341bf89298fccdeb66a6c6131d84d31cfbd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 app.py --backend mock
```

打开 [本地演示](http://127.0.0.1:8000/)。自动测试、16 条 HTTP 路线和 QLoRA 数据复算命令均列于[复现指南](https://github.com/yuchao1516/interactive-novel-agent/blob/ae18d341bf89298fccdeb66a6c6131d84d31cfbd/docs/final-demo-20261226.md)。

| 阶段 | 交付证据 |
| --- | --- |
| 原型与独立验证 | 三个世界、网页与存档、接口验收、小说记忆和独立剧本测试。[#1](https://github.com/yuchao1516/interactive-novel-agent/pull/1) · [#2](https://github.com/yuchao1516/interactive-novel-agent/pull/2) · [#3](https://github.com/yuchao1516/interactive-novel-agent/pull/3) · [#5](https://github.com/yuchao1516/interactive-novel-agent/pull/5) |
| 角色和南航模型 | 平行时间线、长期记忆、态度咨询、远程模型对照。[#6](https://github.com/yuchao1516/interactive-novel-agent/pull/6) · [#7](https://github.com/yuchao1516/interactive-novel-agent/pull/7) · [#9](https://github.com/yuchao1516/interactive-novel-agent/pull/9) · [#10](https://github.com/yuchao1516/interactive-novel-agent/pull/10) |
| 鲁棒性与最终交付 | 扩展鲁棒性、台词证据、微调、完整报告、录屏和结题复跑。[#12](https://github.com/yuchao1516/interactive-novel-agent/pull/12) · [#13](https://github.com/yuchao1516/interactive-novel-agent/pull/13) · [#14](https://github.com/yuchao1516/interactive-novel-agent/pull/14) |

[完整迭代与实验索引](https://github.com/yuchao1516/interactive-novel-agent/blob/01ac1a173228c04e9ffb7cfbc1abdf16b36a07ab/docs/project-history.md) · [此前课程阶段报告与历史记录](https://github.com/Tbamasoit/LLM-Course/blob/0166c3b0ed5ec865751d939d4660fd9b34550cd8/LLM-Course-Assignments-2026/08-Others/submissions/SX2616048-%E5%88%98%E6%96%87%E6%83%A0-08-Other-InteractiveNovelAgent.md)
