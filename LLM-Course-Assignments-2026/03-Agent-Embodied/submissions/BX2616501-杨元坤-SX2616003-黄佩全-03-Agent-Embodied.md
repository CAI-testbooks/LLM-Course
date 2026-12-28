# 面向多无人机去中心化协同任务的具身大语言模型智能体研究与优化

> **课程方向**：方向 03 — 智能体及具身智能（`03-Agent-Embodied`）  
> **课题名称**：多无人机去中心化多智能体协同任务研究  
> **小组成员**：**BX2616501 杨元坤**、**SX2616003 黄佩全**  
> **独立代码仓库**：[https://github.com/m0feng/MultiUAV-Plat](https://github.com/m0feng/MultiUAV-Plat)（基于 `MultiUAV-Plat` / `Agent4Drone` 深度二次开发，含完整源码、167 项自动化测试、无头评测框架与 10 个已合并工程 PR）

---

## 目录

- [1. 项目概览与小组成员分工](#1-项目概览与小组成员分工)
- [2. 研究背景与相关工作](#2-研究背景与相关工作)
- [3. 系统架构与核心具身功能设计](#3-系统架构与核心具身功能设计)
- [4. 关键技术创新与工程迭代过程](#4-关键技术创新与工程迭代过程)
- [5. 实验设置与三阶段全量评测结果（4,500 题）](#5-实验设置与三阶段全量评测结果4500-题)
- [6. 实机仿真 Demo 展示、工程验证与算力消耗统计](#6-实机仿真-demo-展示工程验证与算力消耗统计)
- [7. 环境配置与一键复现指南](#7-环境配置与一键复现指南)
- [8. 实战问题复盘与未来展望](#8-实战问题复盘与未来展望)
- [9. 参考文献](#9-参考文献)

---

## 1. 项目概览与小组成员分工

### 1.1 项目简介

在大规模低空经济与应急搜救等真实场景中，多无人机（Multi-UAV）协同任务规划面临三大核心挑战：**受限局部观测**（单机传感器仅能覆盖极小局部范围）、**长周期多机工具编排**（最多需同时协调 30 架无人机、100 个目标点与 100 个动态/静态障碍物）以及**严格的物理与安全约束**（电量耗尽、航路碰撞、起降高度与覆盖率指标）。传统中心化优化方法依赖全局已知地图且难以解析开放式自然语言指令，而通用大语言模型（LLM）在直接接入多无人机仿真环境时，往往因反复盲目探索导致上下文窗口溢出（HTTP 400）或规划效率低下。

本项目基于开源多无人机任务级仿真与评测平台 **MultiUAV-Plat** 与参考具身工作流 **Agent4Drone**，围绕**“局部感知—共享黑板协同—闭环重规划—长程上下文压缩”**展开系统性研究与工程优化：

1. **具身大模型后端适配**：调研并部署支持超长上下文（262K）、长思维链与原生视觉输入的大语言模型 `Qwen3.8-Flash-Next`（OpenAI 协议推理服务），完成多模态输入通道、多轮推理链 `reasoning_content` 保真与环境变量密钥解耦。
2. **跨任务局部感知黑板复用优化**：针对 `1024m × 768m` 地图下 `50m` 局部感知半径（单次仅覆盖约 `1.0%` 地图面积）的探索瓶颈，构建同会话级 `PerceptionBlackboard` 记忆持久化机制，使目标定位检查通过率大幅跃升。
3. **三层黑板感知上下文压缩中间件**：设计并实现面向多机并行工具调用的 `UAVContextCompactionMiddleware`（同轮黑板去重 + 45% 水位单调软折叠 + 72% 水位原子组硬裁剪与应急重试），在保留 KV-Cache 前缀命中率与零轮次丢弃的前提下，**将 262K 上下文溢出（HTTP 400）从 174 题彻底清零至 0 题（-100%）**。
4. **上游核心缺陷修复与全量基准实测**：定位并修复上游 `AgentApiService` 中 `CancellationCallback` 静默吞异常缺陷；构建自动化无头评测与配对迁移分析工具链，完成 **3 轮全量 1,500 题（累计 4,500 题 / 28,188 项隐藏验证检查）**的系统性对照实验，全量任务通过率从 **74.73%** 递进提升至 **81.27%** 再至 **82.40%（+7.67pp）**，输入 Token 消耗累计直降 **61.0%（2.05B → 0.80B）**。

### 1.2 小组成员与工作量划分

本项目由两位成员紧密协作完成，职责边界清晰、研究与工程深度互补：

| 成员 | 学号 | 核心负责模块与具体工作内容 |
| --- | --- | --- |
| **杨元坤** | `BX2616501` | 1. **文献调研与去中心化协同范式分析**：系统梳理 LLM 具身规划（ReAct、SayCan、Code as Policies）、多智能体协同（AutoGen、MetaGPT）与 MultiUAV-Plat 基准机制，设计“分布式局部感知 + 共享黑板”研究方案与去中心化演进分析；<br>2. **大模型选型评估与推理服务部署调优**：对比评测候选开源/闭源多模态长上下文模型，完成 `Qwen3.8-Flash-Next` OpenAI 兼容协议推理服务部署、并发吞吐（TPS）与墙钟超时（500s）权衡实验；<br>3. **上游核心 Bug 定位与修复**：排查并修复上游 `AgentApiService` 中 `CancellationCallback` 缺失 `raise_error=True` 与 `on_chat_model_start` 导致任务取消异常被 LangChain 静默吞掉的核心缺陷，并补充对应回归测试（PR #5）；<br>4. **综合技术报告撰写**：统筹论文结构设计、架构机理阐述、参考文献整理与全篇学术化审校。 |
| **黄佩全** | `SX2616003` | 1. **Agent4Drone 源码二次开发与核心算法研发**：完成 `Qwen3.8-Flash-Next` 注册配置、多模态视觉输入与 `reasoning_content` 多轮传递、敏感配置全量环境变量化（PR #1）；设计并实现三层黑板感知上下文压缩中间件 `context_compaction.py` 及端到端单元测试（PR #7）；<br>2. **无头评测框架与可视化分析工具链**：研发支持严格超时截断、断点续跑与 Token/压缩遥测的无头评测脚本 `run_headless_benchmark.py`（PR #2）及配对迁移分析/绘图工具 `analyze_results.py`（PR #6、#9）；<br>3. **实验协议设计与深度数据分析**：制定“标准隔离基线 → 跨局记忆优化 → 记忆+上下文压缩双优化”三阶段对照口径，完成 4,500 题结果统计、首次/复访目标机理分析、Near-Miss 与失败根因诊断；<br>4. **全量三阶段实验执行与工程交付**：运行并校验全部 4,500 题三阶段全量实验与 167 项自动化单元测试，完成实时多机仿真 Demo 录制与 `m0feng/MultiUAV-Plat` 仓库主线 PR 集成及文档维护（PR #1–#4、#6–#10）。 |

---

## 2. 研究背景与相关工作

### 2.1 多无人机具身协同任务的核心挑战

多无人机协同任务规划（Multi-UAV Collaborative Mission Planning）要求集群在复杂三维空域中完成区域搜索（Area Search）、区域分配与巡检（Area Assignment and Patrol）以及多目标精准指派（Target Assignment）等复合任务。在面向真实世界部署的具身智能设定下，系统需同时跨越四重鸿沟：

1. **极度受限的局部观测（Partial Observability）**：在 MultiUAV-Plat 的标准 `1024m × 768m` 任务空域中，每架无人机的局部感知半径仅为 `50m`，单次感知覆盖面积为 $\pi \times 50^2 \approx 7{,}854\text{ m}^2$，仅占全局地图面积（$786{,}432\text{ m}^2$）的 **1.00%**。智能体无法直接读取隐藏目标坐标或全局障碍物列表，必须通过主动飞行与局部探测逐步构建环境认知。
2. **基于角色的 API 权限隔离与隐藏验证**：平台严格区分 `agent`、`controller`、`admin` 三类角色权限，智能体仅能通过受限具身接口获取局部感知与单机状态，无法偷窥特权真值；任务成败由后台隐藏验证树（Execution Check APIs，涵盖轨迹覆盖、目标到达、航拍命中、悬停/降落姿态与任务进度等）自动判分。
3. **大规模异构机群的组合爆炸**：基准跨度从 `Easy`（3–5 架无人机、3 目标、6 障碍物）一直延伸至 `Extreme`（20–30 架无人机、15–100 目标、92–100 障碍物），多机并行动作返回的 JSON 观测极易在数十步内撑爆大模型的上下文窗口。
4. **物理动力学与安全边界约束**：无人机移动受电量消耗、直线航路障碍物碰撞检测、最小/最大高度及起降状态约束，一旦单步航路被障碍物阻挡，智能体必须具备实时错误解析与局部绕飞重规划能力。

### 2.2 相关研究范式对比与去中心化定位

| 技术范式 | 代表工作 | 核心机制 | 在多无人机自然语言任务中的优势与局限 |
| --- | --- | --- | --- |
| **中心化经典规划 / 运筹优化** | MILP、CBBA、RRT* / Boustrophedon | 基于已知全局地图求解最优分配与避障路径 | 数学最优性强，但强依赖全局先验地图，难以理解开放式自然语言约束与动态语义指令 |
| **多智能体强化学习（MARL）** | QMIX、MAPPO | 集中训练—分散执行（CTDE）学习策略网络 | 实时响应快，但对新任务指令、可变机群数量与复杂复合子目标的零样本泛化能力较弱 |
| **单智能体 LLM 具身规划** | ReAct [1]、SayCan [2]、Code as Policies [3] | 语言推理与具身工具调用交替闭环 | 语义泛化能力极强，但在多机协同中易出现状态遗忘、并行动作冲突与长程上下文膨胀 |
| **LLM 多智能体协同与本项目范式** | AutoGen [4]、MetaGPT [5]、MultiUAV-Plat / Agent4Drone [6] | **局部感知 + 共享黑板 + 闭环重规划 + 上下文压缩** | **本项目立足此范式**：将每架无人机的受限局部传感观测汇聚到会话级感知黑板，并结合上下文压缩稳定长程决策 |

> **关于“去中心化多智能体协同”的客观讨论**：  
> 在当前实现的工程架构中，感知采集与物理执行完全遵循**分布式局部感知约束**（每架无人机仅以自身坐标为圆心探测 `50m` 范围内的实体，并通过 `send_message` / `broadcast` 具备机间通信原语），同时由 `Agent4Drone` 借助共享 `PerceptionBlackboard` 承担多机任务分配与闭环协调（类似“分布式局部感知 + 轻量黑板协同”的混合去中心化架构）。这种设计在有限算力下有效避免了 30 个独立 LLM 实例并发部署带来的高延迟与通信死锁问题，同时也为后续平滑演进至“每机独立轻量化 Agent + 基于黑板/消息总线的完全去中心化协商（Fully Decentralized MARL/LLM-MAS）”奠定了标准接口与实验基线（详见第 8.2 节）。

---

## 3. 系统架构与核心具身功能设计

### 3.1 总体系统架构

系统由 **MultiUAV-Plat 物理仿真后端**、**Agent4Drone 具身推理与压缩内核**、**OpenAI 兼容多模态大模型推理服务** 以及 **无头评测与可视化展示层** 四大层次构成：

```mermaid
flowchart TB
    subgraph UserOrBench["任务驱动与评测层"]
        NL["自然语言协同任务指令<br/>(75 会话 / 1,500 题)"]
        Runner["无头评测引擎<br/>run_headless_benchmark.py<br/>严格超时 / 断点续跑 / Token 遥测"]
        Analyzer["配对分析与可视化<br/>analyze_results.py"]
    end

    subgraph AgentCore["Agent4Drone 具身智能体内核 (二次开发)"]
        Workflow["感知-理解-记忆-规划-执行-验证<br/>ReAct 多步闭环引擎"]
        Blackboard["会话级共享感知黑板<br/>PerceptionBlackboard<br/>(目标/障碍物/机群局部融合)"]
        Compactor["三层黑板感知上下文压缩中间件<br/>UAVContextCompactionMiddleware<br/>L0 去重 / L1 软折叠 / L2 硬裁剪"]
        CancelFix["增强型取消与超时回调<br/>CancellationCallback (raise_error=True)"]
        Tools["29 个具身控制/感知/规划/通信工具<br/>uav_langchain_tools.py"]
    end

    subgraph LLMBackend["大模型推理服务层"]
        Qwen["Qwen3.8-Flash-Next<br/>OpenAI-Compatible API<br/>262K 上下文 / 65K 输出 / 视觉+推理链"]
    end

    subgraph SimEnv["MultiUAV-Plat 仿真环境与可视化层"]
        RestAPI["FastAPI 仿真服务端<br/>角色权限隔离 / 物理动力学 / 碰撞检测"]
        HiddenEval["隐藏验证引擎<br/>9,396 项 Execution Check APIs"]
        Vis["2D 控制器视图 & Three.js 3D 轨迹视图"]
    end

    NL --> Runner --> Workflow
    Workflow <--> Blackboard
    Workflow <--> Compactor
    Workflow --- CancelFix
    Compactor <--> Qwen
    Workflow --> Tools --> RestAPI
    RestAPI --> HiddenEval --> Runner --> Analyzer
    RestAPI --> Vis
```

### 3.2 核心具身工具体系（29 个结构化工具）

`agent4drone/uav_langchain_tools.py`（`create_uav_tools`）在运行时向大模型注册了 **29 个**严格受角色权限约束的具身工具，完整覆盖“感知—规划—运动—任务—通信—续航”全链路：

| 工具类别 | 数量 | 核心工具清单 | 具身闭环作用 |
| --- | :---: | --- | --- |
| **态势与局部感知** | 7 | `list_drones`、`get_weather`、`get_drone_status`、`get_nearby_entities`、`sense_nearby_entities`、`get_target_info`、`get_obstacle_info` | 严格遵循 `50m` 局部感知半径，按需发现并查询实体详情，拒绝全局上帝视角 |
| **记忆与区域规划** | 2 | `update_blackboard_notes`、`generate_coverage_path` | 在感知黑板上记录语义标注/优先级；为圆形/多边形目标自动生成多机协同覆盖航线 |
| **复合移动与感控一体** | 8 | `move_to` / `move_to_and_sense`、`navigate_to` / `navigate_to_and_sense`、`move_towards` / `move_towards_and_sense`、`move_along_path` / `move_along_path_and_sense` | 将运动控制与到达后自动局部探测合二为一，减少大模型交互轮次并实时刷新黑板 |
| **基础飞行与起降** | 6 | `take_off`、`land`、`hover`、`change_altitude`、`rotate`、`return_home` | 精细控制无人机三维位姿、航向与安全返航降落 |
| **载荷操作与维护** | 4 | `take_photo`、`calibrate`、`set_home`、`charge` | 执行目标航拍取证、传感器校准、Home 点重设与电量补给 |
| **机群通信原语** | 2 | `send_message`、`broadcast` | 支持无人机点对点通信与集群广播，满足指令要求的信息协同与告警上报 |

### 3.3 感知—规划—行动—恢复闭环机制

在单次任务执行中，具身智能体通过以下闭环实现复杂多机协同与在线错误恢复：
1. **初始态势拉取与任务拆解**：调用 `list_drones` 与 `sense_nearby_entities` 获取机群初始坐标、电量及已知黑板实体，解析自然语言任务中的全部约束（指定机号、方向/距离、覆盖搜索、航拍目标、通讯汇报、最终着陆/悬停状态）。
2. **多机并行调度与协同避障**：在一轮 LLM 决策中同时发起多架无人机的并行工具调用（Parallel Tool Calling）。当某架无人机的直飞航线触发服务端碰撞拦截（如 `Path to waypoint 1 blocked: Flight path intersects with ObstacleType.CIRCLE obstacle 'Circle Obstacle 3'`），智能体立即解析错误报文与黑板障碍物坐标，动态切换至绕飞航点或 `navigate_to_and_sense` 重新规划路径。
3. **目标发现与覆盖路径协同**：对于大面积圆形/多边形搜索区域，调用 `generate_coverage_path` 将区域自动切分为多条互不重叠的无人机子航线，并通过 `move_along_path_and_sense` 驱动多机并行扫掠覆盖。
4. **收尾自检与终止标记**：所有子目标完成后，核对每架无人机的状态（悬停、降落、已拍照等），输出 `[TASK DONE]` 结束本轮任务并交由隐藏验证树打分。

---

## 4. 关键技术创新与工程迭代过程

### 4.1 创新一：长上下文多模态推理模型适配与安全配置解耦（PR #1）

针对 `Qwen3.8-Flash-Next`（262,144 上下文窗口、65,536 最大输出、支持视觉图像与显式思维链 `reasoning_content`），我们对 `agent4drone` 进行了底层适配：
- **模型能力注册与参数对齐**：在 `agent4drone/uav_agent.py` 与 `llm_settings.example.json` 中注册 `Qwen3.8-Flash-Next` 的上下文上限、视觉支持标志（`supports_vision=True`）及 OpenAI-Compatible 客户端参数。
- **多轮工具调用 `reasoning_content` 保真**：推理型大模型在连续多轮工具调用时，若缺失上一轮 `AIMessage` 中的 `reasoning_content`，部分服务端或模型性能会出现明显退化。我们在代理客户端与压缩中间件中精准保留最近窗口内的思维链字段，确保长程空间推理的连贯性。
- **零硬编码密钥安全机制**：引入 `QWEN_API_BASE_URL` / `QWEN_API_KEY` 环境变量读取逻辑，仓库配置模板与评测脚本不保存任何真实服务端地址与密钥，并编写单元测试验证环境变量回退与密钥隔离行为。

### 4.2 创新二：同会话跨任务感知黑板记忆优化（PR #2、#4）

在首次试跑对比中，我们发现上游模板配置（`llm_settings.example.json` 中 `share_blackboard_by_session: true`）与代码默认值（`uav_agent.py` 默认 `False`）存在配置分歧。围绕这一发现，我们展开了严格的机理研究与对照实验：

- **机理分析**：MultiUAV-Plat 每个任务会话包含 20 个共享同一张 `1024m × 768m` 地图的连续任务。在标准严格隔离模式（每题清空黑板并重载地图）下，智能体面对仅有 `1.0%` 单次视野占比的地图，不得不在每道题从零盲搜目标位置，导致平均每题 API 调用高达 `23.3` 次，且 174 题直接因探索轨迹过长触发 262K 上下文溢出。
- **跨局记忆持久化**：开启 `share_blackboard_by_session=True` 后，**每道题仍从全新的空白 LLM 对话上下文开始**，不同会话之间严格隔离，但同一任务会话内经无人机局部探测发现的目标与障碍物结构化坐标会持久化保存在 `PerceptionBlackboard` 中供后续任务复用。
- **细粒度实证验证**：对同会话内目标查询日志的切片统计证实：
  - 同一会话**首次**查询某目标时，`target_is_reached*` / `target_in_photo*` 类检查通过率为 **78.7%**（159/202）；
  - 同一会话**后续**任务复访该目标时，通过率跃升至 **92.7%**（203/219，**+14.0pp**）；覆盖率类检查亦从 **87.5%** 升至 **94.7%**。
  - 全量 1,500 题实测表明，仅此一项记忆机制即带来 **+6.54pp** 任务通过率提升（`74.73% → 81.27%`），同时使 API 调用次数降低 **37.4%**、输入 Token 降低 **39.8%**。

### 4.3 创新三：三层黑板感知上下文自动压缩中间件（PR #7、#8）

即便启用跨局记忆优化，在 `Hard` 和 `Extreme` 场景（20–30 架无人机并行调用工具）下，仍有 **100 题**因超 262K 上下文窗口触发 `HTTP 400` 崩溃。通过深度剖析对话轨迹日志，我们定位了**两大 Token 膨胀元凶**：
1. **同轮并行黑板重复冗余**：当智能体在一轮中并行调用 20 个 `move_to_and_sense` 工具时，每个 `ToolMessage` 都会附带一份完整且几乎相同的 `blackboard` JSON 快照，单轮即可产生数万 Token 的重复文本；
2. **历史过期状态与长思维链累积**：早期轮次的 `nearby`、`waypoints`、`obstacles` 列表与已过时的 `reasoning_content` 在后续数十轮中被反复重传，迅速击穿 262K 上限。

为此，我们设计并实现了 **`UAVContextCompactionMiddleware`**（`agent4drone/context_compaction.py`，701 行），采用面向 KV-Cache 友好的**三层递进式黑板感知压缩架构**：

```mermaid
flowchart LR
    Req["LLM 请求前消息序列<br/>(System + History + ToolMessages)"] --> L0

    subgraph L0["Layer 0: 同轮并行黑板去重 (无阈值常驻)"]
        D1["扫描同一 AIMessage 对应的并行 ToolMessages"]
        D2["非末条工具结果中的 blackboard 替换为轻量占位符<br/>仅保留本轮最后 1 份完整黑板快照<br/>已发射消息不可变 → 保护 KV-Cache 前缀复用"]
        D1 --> D2
    end

    L0 --> CheckSoft{"预估 Token ≥ 45% 上限?<br/>(CHARS_PER_TOKEN=2.5)"}
    CheckSoft -- "否" --> SendLLM["发送至 LLM 推理服务"]
    CheckSoft -- "是" --> L1

    subgraph L1["Layer 1: 单调水位线软折叠 (Soft Folding)"]
        S1["保留最近 6 轮完整对话"]
        S2["仅单调推进已折叠轮次水位线<br/>折叠旧工具中的 blackboard / nearby / waypoints / obstacles<br/>剥离过期 reasoning_content"]
        S1 --> S2
    end

    L1 --> CheckHard{"预估 Token ≥ 72% 上限?"}
    CheckHard -- "否" --> SendLLM
    CheckHard -- "是" --> L2

    subgraph L2["Layer 2: 原子组硬裁剪 + 黑板摘要注入"]
        H1["按 (AIMessage, ToolMessage...) 完整原子组裁剪最旧轮次<br/>杜绝孤立 ToolMessage 导致协议报错"]
        H2["注入实时 PerceptionBlackboard 紧凑任务摘要"]
        H1 --> H2
    end

    L2 --> SendLLM
    SendLLM --> Check400{"是否仍遇 Provider 400 溢出?"}
    Check400 -- "否" --> Done["正常返回模型输出"]
    Check400 -- "是" --> Retry["Layer 3 应急压缩重试<br/>(保留 2 轮 + 强制硬裁剪重试 1 次)"] --> SendLLM
```

**全量 1,500 题压缩遥测统计**：
- 压缩中间件在 **693 / 1,500 题**上自动激活，累计触发 **6,715 次**压缩事件，精准折叠 **101,427 条**冗余工具观测，估算节省约 **737.4M Token**；
- **零轮次丢弃（0 dropped turns）且零应急重试（0 emergency retries）**：仅依靠 Layer 0 同轮去重与 Layer 1 软折叠，就将全部 1,500 题的上下文峰值稳稳控制在 262K 以内，**将 HTTP 400 溢出彻底清零至 0 题（174 → 100 → 0）**，实测输入 Token 较隔离基线直降 **61.0%**。

### 4.4 创新四：上游异步取消缺陷修复与工程化评测工具链（PR #5、#6）

1. **修复上游 `CancellationCallback` 静默吞异常 Bug（PR #5）**：
   - 在构建严格超时控制时，我们发现上游 `agent4drone/agent_api_service.py` 中的 `CancellationCallback` 继承自 `BaseCallbackHandler`，但**未设置 `raise_error = True`** 且缺失 `on_chat_model_start` 钩子。
   - 在 LangChain 回调分发机制中，`raise_error` 默认值为 `False`，导致回调内抛出的 `JobCancelledException` 被框架捕获后仅打印警告日志而**无法真正中止正在执行的 LLM 调用或智能体循环**！
   - 我们补齐了类属性 `raise_error: bool = True` 并新增 `on_chat_model_start` 拦截点，同时在 `agent4drone/tests/test_cancellation_callback.py` 中补充回归测试，从根源确保任务取消与超时截断 100% 生效。
2. **无头评测框架与配对分析工具链（PR #2、#6、#9）**：
   - 开发 `benchmark/run_headless_benchmark.py`：支持自动拉起/回收隔离的 MultiUAV-Plat 仿真服务端、严格墙钟超时截断、按会话/任务粒度断点续跑、实时记录每题隐藏检查项明细、Token 消耗及压缩统计。
   - 开发 `benchmark/analyze_results.py`：支持多实验结果自动对齐、逐题配对迁移矩阵（`Both Pass` / `Recovered` / `Regressed` / `Both Fail`）、Near-Miss 诊断、检查端点级通过率对比及一键生成高清科研图表。

### 4.5 过程性工程迭代记录（推理服务部署 + 10 个已合并 GitHub PR）

为体现规范的迭代式软件工程实践，本项目从前期大模型推理服务部署联调起步，并在独立仓库 [`m0feng/MultiUAV-Plat`](https://github.com/m0feng/MultiUAV-Plat/pulls?q=is%3Apr+is%3Aclosed) 中通过 **10 个独立特性/修复分支与 Pull Request** 循序渐进完成了全部研究、开发、实验与文档交付：

| 里程碑 / PR | 合并提交 | 阶段 / 分支名称 | 迭代阶段与核心工程产出 |
| :---: | :---: | --- | --- |
| **阶段 0（环境部署）** | — | 推理服务部署与联调（非 PR） | 完成 `Qwen3.8-Flash-Next` 模型选型评估与 OpenAI 兼容协议推理服务部署，完成 262K 长上下文、多模态视觉输入、函数调用及并发吞吐/延迟测试验证 |
| **PR #1** | `8ba55d4` | `feat/adapt-qwen3.8-flash-next` | 完成 `Qwen3.8-Flash-Next`（262K/65K/多模态/推理链）适配、环境变量安全密钥解耦与单元测试 |
| **PR #2** | `26d1e62` | `feat/headless-benchmark-qwen38-cross-task-memory` | 开发无头全量评测引擎 `run_headless_benchmark.py`，完成跨局记忆版 1,500 题全量实测与报告 |
| **PR #3** | `4ed3950` | `docs/readme-qwen38-benchmark-results` | 更新中英文 README 顶部展示自测实验基准汇总表（仅保留实测可复现数据） |
| **PR #4** | `0151864` | `feat/qwen38-isolated-baseline-and-memory-opt` | 完成标准严格隔离版（无跨局记忆）1,500 题全量对照评测，量化跨局记忆 `+6.54pp` 收益 |
| **PR #5** | `dadc19b` | `fix/agent-cancellation-callback` | 修复上游 `CancellationCallback` 缺 `raise_error=True` 与 `on_chat_model_start` 导致取消失效的 Bug，补充回归测试 |
| **PR #6** | `d42bb89` | `feat/benchmark-results-analyzer` | 开发配对迁移分析与可视化绘图工具 `benchmark/analyze_results.py` 及 4 项单元测试 |
| **PR #7** | `bd647fb` | `feat/context-compaction-middleware` | 研发三层黑板感知上下文压缩中间件 `agent4drone/context_compaction.py` 及 6 项单元/端到端测试（全套件 163 passed） |
| **PR #8** | `a5fda1b` | `feat/qwen38-mem-compact-results` | 完成“跨局记忆 + 上下文压缩”双优化版 1,500 题全量评测，HTTP 400 清零至 0，Task Pass 达 **82.40%** |
| **PR #9** | `befafa1` | `feat/benchmark-3stage-comparison-charts` | 生成三阶段递进分析报告、增量配对迁移报告及 8 张高分辨率对比图表 |
| **PR #10** | `485f54a` | `docs/readme-3stage-qwen38-results` | 同步更新仓库中英文 README 三阶段递进优化总览表与完整复现指引 |

---

## 5. 实验设置与三阶段全量评测结果（4,500 题）

### 5.1 基准数据集规模与难度梯度

实验覆盖 **MultiUAV-Plat 全量基准**，包含 **3 类典型多无人机任务场景 × 5 级递进难度 × 5 个独立会话 × 20 题/会话 = 75 会话 / 1,500 道自然语言任务 / 9,396 项隐藏验证检查**：

| 难度等级 | 会话数 | 任务数 | 无人机数量范围（均值） | 目标数量范围（均值） | 障碍物数量范围（均值） | 典型协同复杂度 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Easy** | 15 | 300 | 3 – 5（4.3） | 3 – 3（3.0） | 6 – 6（6.0） | 基础编队导航、单/三机分工与简单避障 |
| **Intermediate** | 15 | 300 | 5 – 10（7.7） | 5 – 8（6.0） | 10 – 10（10.0） | 多目标配对、航拍取证与中规模区域巡检 |
| **Moderate** | 15 | 300 | 8 – 15（11.0） | 6 – 20（10.7） | 20 – 20（20.0） | 密集障碍物绕飞、异构多机子任务协同 |
| **Hard** | 15 | 300 | 10 – 20（16.7） | 10 – 30（16.7） | 30 – 30（30.0） | 大机群多轮搜索、长程规划与多约束校验 |
| **Extreme** | 15 | 300 | 20 – 30（26.7） | 15 – 100（45.0） | 92 – 100（99.3） | 超大规模集群协同、极端上下文膨胀与高密避障 |
| **全量合计** | **75** | **1,500** | **3 – 30** | **3 – 100** | **6 – 100** | **总计 9,396 项隐藏验证检查** |

### 5.2 三阶段对照评测协议

为保证对比的科学性与可复现性，全部三轮实验统一采用相同大模型（`Qwen3.8-Flash-Next`）、相同解码温度（`temperature=0.1`）、相同单进程串行模式（`workers=1`，避免多并发导致单路 TPS 下降而误触发墙钟超时）、相同起降充电复位（`force_land=True, force_charge=True`）以及相同单题墙钟上限（`timeout=500s`），仅逐级叠加优化模块：

| 优化阶段 | 核心配置开关 | 评测含义 |
| --- | --- | --- |
| **阶段 1：标准隔离版（Baseline）** | `--no-share-blackboard --reload-session` | 每题完全清空感知黑板并重载初始仿真地图，最严格零跨局记忆基线 |
| **阶段 2：+ 跨局记忆优化版** | `--share-blackboard --no-reload-session` | 启用同会话 `PerceptionBlackboard` 记忆复用，每题仍从空白对话开始 |
| **阶段 3：+ 记忆 + 上下文压缩（双优化版）** | `--share-blackboard --no-reload-session --context-compaction` | 在阶段 2 基础上启用 `UAVContextCompactionMiddleware`（软阈值 45%、硬阈值 72%、保留 6 轮） |

### 5.3 三阶段总体结果对比

| 优化阶段 | 任务通过率<br>(Task Pass) | 通过题数<br>/ 1500 | 平均检查率<br>(Avg. Check) | 全局检查率<br>(Global Check) | 完全失败率<br>(Fully Failed) | HTTP 400<br>(262K 溢出) | LLM API 调用<br>(均次/题) | 输入 Token 消耗 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 标准隔离版（无跨局记忆）** | 74.73% | 1,121 / 1,500 | 86.33% | 83.32% (7829/9396) | 5.93% (89) | 174 题 | 34,987 (23.3) | 2.05B |
| **2. + 跨局记忆优化版** | 81.27% (`+6.54pp`) | 1,219 / 1,500 | 90.92% | **88.70%** (8334/9396) | 3.40% (51) | 100 题 | **21,918** (14.6) | 1.23B (`-39.8%`) |
| **3. + 记忆 + 上下文压缩（双优化版）** | **82.40%** (`+7.67pp`) | **1,236 / 1,500** | **91.40%** | 88.24% (8291/9396) | **3.00%** (45) | **0 题（-100%）** | 22,729 (15.2) | **0.80B (`-61.0%`)** |

> 注：阶段 2 早期有 1 道 `Area_Assignment_and_Patrol_Extreme_4` 任务在补齐 `TimeoutCallback.raise_error=True` 前于 `846.8s` 通过；若严格按 `500s` 口径剔除该题，阶段 2 严格通过率为 `81.20% (1218/1500)`，阶段 3 相对阶段 2 的净增益进一步扩大至 `+1.20pp`。

### 5.4 分场景与分难度细粒度表现

#### （1）按任务场景对比（每场景 500 题）

| 任务场景 | 1. 标准隔离版 | 2. 跨局记忆优化版 | **3. 双优化版（记忆+压缩）** | 累计增益 | 双优化 Avg. Check | 双优化 Fully Failed |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Area_Search（区域搜索）** | 85.00% (425/500) | 89.80% (449/500) | **91.20%** (456/500) | **+6.20pp** | 96.82% | 1.40% (7) |
| **Area_Assignment_and_Patrol（区域分配与巡检）** | 80.80% (404/500) | 86.20% (431/500) | **86.40%** (432/500) | **+5.60pp** | 93.36% | 2.00% (10) |
| **Target_Assignment（目标指派）** | 58.40% (292/500) | 67.80% (339/500) | **69.60%** (348/500) | **+11.20pp** | 84.01% | 5.60% (28) |

![三阶段分场景任务通过率对比](BX2616501-杨元坤-SX2616003-黄佩全-03-Agent-Embodied-assets/scenario_comparison.png)

#### （2）按难度等级对比（每难度 300 题）

| 难度等级 | 1. 标准隔离版 | 2. 跨局记忆优化版 | **3. 双优化版（记忆+压缩）** | 压缩增量 (3 vs 2) | 累计增益 (3 vs 1) | 双优化 Fully Failed |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Easy** | 86.00% (258/300) | 88.33% (265/300) | **91.33%** (274/300) | +3.00pp | +5.33pp | 0.33% (1) |
| **Intermediate** | 85.00% (255/300) | 89.00% (267/300) | **89.00%** (267/300) | +0.00pp | +4.00pp | 0.67% (2) |
| **Moderate** | 78.00% (234/300) | 86.00% (258/300) | **86.33%** (259/300) | +0.33pp | +8.33pp | 1.33% (4) |
| **Hard** | 72.67% (218/300) | **85.67%** (257/300) | 83.00% (249/300) | -2.67pp | +10.33pp | 3.00% (9) |
| **Extreme** | 52.00% (156/300) | 57.33% (172/300) | **62.33%** (187/300) | **+5.00pp** | **+10.33pp** | 9.67% (29) |

![三阶段分难度任务通过率曲线](BX2616501-杨元坤-SX2616003-黄佩全-03-Agent-Embodied-assets/difficulty_curves.png)

#### （3）双优化版“场景 × 难度”热力矩阵（每格 100 题）

| 场景 \ 难度 | Easy | Intermediate | Moderate | Hard | Extreme |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Area_Search** | 93.0% | 91.0% | **96.0%** | 94.0% | **82.0%** |
| **Area_Assignment_and_Patrol** | **97.0%** | **95.0%** | 88.0% | 85.0% | 67.0% |
| **Target_Assignment** | 84.0% | 81.0% | 75.0% | 70.0% | 38.0% |

**关键洞察**：
- **最复杂场景收益最大**：`Target_Assignment` 涉及大量精准目标定位与指定机号航拍，双优化使其通过率从 `58.40%` 飙升至 `69.60%`（**+11.20pp**）；`Extreme` 极端高难（20–30 机、近百障碍）通过率从 `52.00%` 提升至 `62.33%`（**+10.33pp**，其中上下文压缩单独贡献 **+5.00pp**）。
- **`Hard` 难度微幅回落（-2.67pp）的客观剖析**：在 `Hard` 难度下，部分原本无需折叠、上下文恰好处于 45%–65% 窗口区间的长轨迹触发了 Layer 1 软折叠，导致个别依赖精确历史路径坐标复核的 `drone_has_visited_position`（`-1.54pp`）与 `drone_on_ground`（`-3.69pp`）检查项出现偶发遗漏，但该微弱代价换来了 `Extreme`（`+5.00pp`）、`Easy`（`+3.00pp`）的显著跃升与全局 `-35.1%` 的输入 Token 节流。

### 5.5 核心隐藏检查端点与逐题配对迁移分析

#### （1）核心验证端点通过率演变

| 隐藏验证端点 | 检查总数 | 1. 标准隔离版 | 2. 跨局记忆优化版 | **3. 双优化版** | 累计变化 |
| --- | :---: | :---: | :---: | :---: | :---: |
| `/check/task_progress`（多阶段任务进度） | 83 | 42.17% | 74.70% | **80.72%** | **+38.55pp** |
| `/check/target_in_photo_taken_by_drone`（目标航拍命中） | 465 | 65.16% | 78.71% | **81.29%** | **+16.13pp** |
| `/check/target_is_reached_by_drone`（指定机抵达目标） | 1,049 | 72.16% | **86.56%** | 86.46% | **+14.30pp** |
| `/check/target_is_reached`（目标被任意机抵达） | 317 | 81.39% | **92.74%** | 92.43% | **+11.04pp** |
| `/check/drone_has_taken_photo`（完成航拍动作） | 278 | 88.49% | 90.65% | **93.88%** | **+5.39pp** |
| `/check/target_is_fully_searched`（区域全覆盖搜索） | 171 | 89.47% | **95.91%** | 94.15% | **+4.68pp** |
| `/check/drone_has_moved_directed_distance`（定向飞行距离） | 1,917 | 86.80% | **90.66%** | 90.61% | **+3.81pp** |
| `/check/drone_has_visited_position`（途径指定航点） | 3,692 | 84.89% | **87.46%** | 85.92% | +1.03pp |
| `/check/drone_hovering`（任务末悬停状态） | 431 | 100.00% | 99.07% | **100.00%** | 0.00pp |

#### （2）逐题配对迁移分析（1,500 题严格一一配对）

| 迁移方向 | 共同通过 (Both Pass) | 失败转通过 (Recovered) | 通过转失败 (Regressed) | 共同失败 (Both Fail) | 净增益 (Net Gain) | 从原 HTTP 400 挽回题数 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **标准隔离 → 跨局记忆** | 1,056 | **+163** | -65 | 216 | **+98 (+6.53pp)** | **73 题** |
| **跨局记忆 → 双优化** | 1,148 | **+88** | -71 | 193 | **+17 (+1.13pp)** | **37 题** |
| **标准隔离 → 双优化（全程）** | 1,073 | **+163** | -48 | 216 | **+115 (+7.67pp)** | **77 题** |

![标准隔离版到双优化版的逐题配对迁移分析](BX2616501-杨元坤-SX2616003-黄佩全-03-Agent-Embodied-assets/paired_transitions.png)

### 5.6 失败根因演变与 Near-Miss 深度诊断

| 失败类型 | 1. 标准隔离版 (379 失败) | 2. 跨局记忆版 (281 失败) | **3. 双优化版 (264 失败)** | 关键演变形势 |
| --- | :---: | :---: | :---: | --- |
| **HTTP 400（超 262K 上下文溢出）** | 174 | 100 | **0** | **彻底根除（-100%）** |
| **墙钟超时（>500s）** | 47 | 49 | 146 | 原早期崩溃的超长任务得以持续推进直至 500s 墙钟上限 |
| **执行完毕但未全过检查项** | 138 | 129 | **116** | 持续稳步下降（-15.9%） |
| **触达步数上限 / 缺 `[TASK DONE]`** | 20 | 3 | **2** | 几乎消除（-90.0%） |
| ***其中：Near-Miss（仅差 1 项检查未过）*** | *95（占完成失败的 64.2%）* | *85（占 69.1%）* | ***79（占 71.8%）*** | **绝大多数非超时失败仅差临门一脚！** |

![三阶段失败根因分布与变化趋势](BX2616501-杨元坤-SX2616003-黄佩全-03-Agent-Embodied-assets/failure_breakdown.png)

**两大核心工程发现**：
1. **瓶颈成功由“上下文硬崩溃”转化为“推理墙钟吞吐”**：引入上下文压缩后，原本在 150s–300s 就因 262K 溢出直接中断的 100 道高难长程任务不再崩溃，其中 37 题直接成功通关，其余超长任务稳定运行直至 500s 墙钟预算。这意味着进一步提升吞吐（如批量多机控制工具或更高 TPS 推理集群）可直接将这批 146 题超时任务转化为有效通过率。
2. **Near-Miss 现象高度集中（71.8%）**：在双优化版中排除超时后的 110 道失败任务里，高达 **79 题（71.8%）仅差最后 1 项检查未满足**（例如 10 架机中漏降落 1 架、或拍照前未靠近至有效视野半径内）。这明确指出了下一代优化的核心抓手——在输出 `[TASK DONE]` 前增加结构化收尾自检（Pre-Completion Verification Checklist）。

---

## 6. 实机仿真 Demo 展示、工程验证与算力消耗统计

### 6.1 实机多无人机具身协同动态演示（Live Demo）

为直观展示系统在真实受限感知与障碍物环境下的闭环决策能力，我们在 `MultiUAV-Plat` 服务端中实时运行了一道典型三机协同任务 **`Fleet Target Sweep (3 Drones)`**（会话 `Area_Assignment_and_Patrol_Easy_2_90e931b1`，部署 `Qwen3.8-Flash-Next` + `UAVContextCompactionMiddleware`），并按实际执行步骤连续抓取全部无人机三维坐标、局部 `50m` 感知圈（虚线圆）、动态航迹与目标抵达状态，合成真实飞行过程动图如下：

> **实机录制任务实况**：任务要求 `Drone 2`、`Drone 3`、`Drone 4` 协同起飞至 `17m` 高度（`Drone 1` 与 `Drone 5` 保持地面待命），在无先验目标坐标的 `50m` 局部感知约束下自主搜索并分别抵达 `Circle Target 2`、`Circle Target 1` 与 `Polygon Target 1`，随后三机协同完成“向西 `67m` → 向南 `54m` → 向北 `53m`”的复合定向机动与绕障。实测历经 **28 次 LLM 决策 / 77 步工具调用**、耗时 **148.8s**，最终 **12 / 12 项隐藏验证检查全部通过（PASSED）**；执行期间 `UAVContextCompactionMiddleware` 实时激活 Layer 0 同轮黑板去重（单轮最高折叠 30 条冗余观测、节省约 `26,997` 估算 Token、0 轮次丢弃）。

![多无人机具身协同实机执行动图](BX2616501-杨元坤-SX2616003-黄佩全-03-Agent-Embodied-assets/uav_swarm_demo.gif)

可以看到：三架任务无人机从停机坪同步起飞后，在仅有 `50m` 局部视野（虚线感知圈）下协同分散探索；当 `Drone 3` 规划的直飞航线与圆形障碍物 `Circle Obstacle 3` 相交并被仿真引擎碰撞检测拦截时，智能体实时解析错误报文完成绕飞重规划；三个目标区域陆续由橙色（未探索）变为绿色（已抵达），最终三机精准完成末段“西-南-北”编队定向机动，12/12 检查项全满通关。

### 6.2 平台 2D 态势监控与 3D 沉浸式轨迹视图

MultiUAV-Plat 同步支持 2D 全局编辑/态势监控视图（Controller）与基于 Three.js 的 Web 3D 轨迹可视化查看器（`view3d/`），便于从三维高度、障碍物空间分布与覆盖区域维度直观检视多机协同行为：

| 2D 态势总览与任务监控视图 | 3D 轨迹、高度与覆盖区域可视化视图 |
| :---: | :---: |
| ![2D 态势监控视图](BX2616501-杨元坤-SX2616003-黄佩全-03-Agent-Embodied-assets/2d-view.png) | ![3D 轨迹可视化视图](BX2616501-杨元坤-SX2616003-黄佩全-03-Agent-Embodied-assets/3d-view.png) |

### 6.3 自动化单元测试验证结果

项目针对模型适配、安全配置、上游取消回调修复、三层上下文压缩及基准分析脚本编写了完整的单元测试与端到端测试套件，在合并至主分支前全部一次通过：

| 测试模块 | 测试文件 | 用例数 | 验证核心内容 | 状态 |
| --- | --- | :---: | --- | :---: |
| **Agent4Drone 核心套件** | `agent4drone/tests/`（含 `test_qwen38_adaptation.py`、`test_cancellation_callback.py`、`test_context_compaction.py` 等） | **163** | 视觉/推理链适配、环境变量密钥隔离、`CancellationCallback` 立即中断、Layer 0/1/2 压缩与应急重试、黑板状态维护 | **163 passed** |
| **评测分析工具链套件** | `benchmark/tests/test_analyze_results.py` | **4** | 三阶段多文件汇总、配对迁移矩阵校验、Near-Miss 统计与 Markdown/JSON/PNG 导出 | **4 passed** |
| **全仓库测试合计** | — | **167** | 全链路自动化回归覆盖 | **167 passed (100%)** |

### 6.4 算力与资源消耗统计（绿色节能量化分析）

响应课程实验规范，我们完整记录了三阶段共 **4,500 道任务（28,188 项隐藏验证检查）** 的真实算力、耗时与 Token 消耗账本：

| 实验阶段（各 1,500 题） | 累计任务耗时 | 单题均耗时 | LLM API 调用 | 输入 Token (Prompt) | 输出 Token (Completion) | 较基线输入 Token 节省 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 标准隔离版（Baseline）** | 68.26 小时 | 163.8 秒 | 34,987 次 | 2,045,863,794 (`2.05B`) | 22,493,901 (`22.49M`) | 基准（0%） |
| **2. + 跨局记忆优化版** | **55.09 小时** | **132.2 秒** | **21,918 次** | 1,231,086,210 (`1.23B`) | **18,961,272** (`18.96M`) | **-39.8%** (`-814.8M`) |
| **3. + 记忆 + 上下文压缩（双优化版）** | 62.10 小时 | 149.0 秒 | 22,729 次 | **798,682,340 (`0.80B`)** | 21,345,118 (`21.35M`) | **-61.0%** (`-1.247B`) |
| **三阶段实验总投入（4,500 题）** | **185.46 小时** | **148.4 秒** | **79,634 次** | **4.08B Token** | **62.80M Token** | **总吞吐 4.14B Token** |

**资源效率结论**：在每轮 1,500 题的完整闭环评测中，我们的“跨局记忆 + 黑板感知上下文压缩”双优化方案在将任务成功率大幅推高 **+7.67pp** 的同时，单轮净节省 **12.47 亿（-61.0%）输入 Token** 与 **12,258 次（-35.0%）API 请求**，兼顾了极致的准确率收益与绿色推理成本控制。

---

## 7. 环境配置与一键复现指南

### 7.1 克隆仓库与安装依赖

```bash
git clone https://github.com/m0feng/MultiUAV-Plat.git
cd MultiUAV-Plat

# 建议使用 Python 3.11+ 虚拟环境
python3 -m venv .venv
source .venv/bin/activate

pip install -r server/requirements.txt
pip install -r agent4drone/requirements.txt
pip install matplotlib pytest
```

### 7.2 配置大模型环境变量（零硬编码密钥）

```bash
export QWEN_API_BASE_URL="https://your-openai-compatible-endpoint/v1"
export QWEN_API_KEY="your-api-key"
```

### 7.3 运行单元测试与三阶段无头评测

```bash
# 1. 运行全量 167 项单元测试
pytest agent4drone/tests/ benchmark/tests/

# 2. 复现阶段 1：标准隔离基线（无跨局记忆）
python benchmark/run_headless_benchmark.py \
  --model Qwen3.8-Flash-Next --workers 1 --timeout 500 \
  --no-share-blackboard --reload-session \
  --output-dir benchmark_runs/qwen38_isolated

# 3. 复现阶段 2：跨局感知记忆优化版
python benchmark/run_headless_benchmark.py \
  --model Qwen3.8-Flash-Next --workers 1 --timeout 500 \
  --share-blackboard --no-reload-session \
  --output-dir benchmark_runs/qwen38_memory

# 4. 复现阶段 3：跨局记忆 + 上下文压缩双优化版（推荐）
python benchmark/run_headless_benchmark.py \
  --model Qwen3.8-Flash-Next --workers 1 --timeout 500 \
  --share-blackboard --no-reload-session --context-compaction \
  --output-dir benchmark_runs/qwen38_mem_compact

# 5. 一键生成三阶段配对迁移报告与 4 张高清图表
python benchmark/analyze_results.py \
  --run "Standard Isolated=benchmark_runs/qwen38_isolated/results.jsonl" \
  --run "Cross-Task Memory=benchmark_runs/qwen38_memory/results.jsonl" \
  --run "Memory + Compaction=benchmark_runs/qwen38_mem_compact/results.jsonl" \
  --charts-dir benchmark/results/charts_3stage \
  --out-md benchmark/results/comparison_3stage_optimization.md
```

### 7.4 启动交互式 2D/3D 仿真环境（可选）

```bash
# 终端 1：启动仿真服务端 (http://127.0.0.1:8000)
cd server && python main.py

# 终端 2：启动 2D GUI 控制器
cd controller && python main.py

# 终端 3：启动 Web 3D 轨迹查看器 (Three.js + Vite)
cd view3d && npm install && npm run dev
```

---

## 8. 实战问题复盘与未来展望

### 8.1 研发与实验中的典型踩坑与解决经验

1. **多并发吞吐与墙钟超时的隐蔽权衡**：初期我们尝试使用 `workers=4` 加速评测，但部署推理服务的总吞吐上限为 4 并发，4 路并行导致单路生成速度（TPS）跌至单路的约 1/4，在严格的 `500s` 单题墙钟超时下反而人为放大超时失败率。最终确立 `workers=1` 串行标准口径，确保每一题都能享受到一致的推理带宽与公平对比基准。
2. **LangChain `BaseCallbackHandler` 默认静默吞异常陷阱**：早期发现 1 道任务在超过 500s 后仍继续运行至 846.8s 才返回，追查源码发现 LangChain 回调基类默认 `raise_error = False`，导致自定义 `TimeoutCallback` 和上游 `CancellationCallback` 抛出的中断异常均被静默吸收。通过显式声明 `raise_error = True` 并同时挂钩 `on_llm_start` 与 `on_chat_model_start`，彻底解决了任务失控悬挂问题（PR #5）。
3. **跨局黑板默认值的文档/代码分歧审计**：在核查为什么初跑数据远高于预期时，我们逐行核对代码与配置模板，及时发现 `llm_settings.example.json`（`true`）与 `uav_agent.py`（`False`）的不一致，进而将这一发现转化为严谨的“标准隔离基线 vs 跨局记忆优化”科学对照实验（PR #4），而非盲目汇报未经审计的单一数字。
4. **KV-Cache 友好型压缩设计**：最初如果直接每步重写全部历史消息，会导致推理服务端 KV-Cache 前缀每步全部失效、Prefill 耗时暴涨。因此我们在 Layer 0 中采用**发射即冻结（Immutable Once Emitted）**原则，在 Layer 1 中采用**单调水位线（Monotonic Watermark）**按块折叠，在节省 61% Token 的同时最大程度保持了推理延迟平稳。

### 8.2 未来演进方向

1. **收尾自检清单消除 71.8% Near-Miss 失败**：在智能体输出 `[TASK DONE]` 前自动注入结构化工具自检节点，核查各机是否处于指令要求的最终状态（如 `on_ground`、`hovering`、拍照计数），预计可从 79 道 Near-Miss 中进一步直接释放可观的通过率红利。
2. **批量多机编排工具缓解 500s 超时瓶颈**：针对 `Extreme` 场景下 20–30 架无人机逐一串行/多轮调用工具耗时过长的问题，设计 `batch_take_off`、`batch_move_to`、`batch_land` 等集群原语工具，大幅压缩长程交互轮次与推理墙钟时间。
3. **迈向完全去中心化多智能体协同（Fully Decentralized Multi-UAV MAS）**：依托本平台已内置的 `50m` 局部感知约束与 `send_message` / `broadcast` 机间通信原语，将当前“分布式局部感知 + 共享黑板协调”进一步演进为**每架无人机挂载轻量化小模型（SLM）独立决策 + 局部邻域通信共识 + 冲突消解协议**的完全去中心化架构，并在 75 会话全量基准上系统对比中心化黑板与完全去中心化协同在通信开销、鲁棒性与任务成功率上的帕累托前沿。

---

## 9. 参考文献

[1] Yao S, Zhao J, Yu D, et al. **ReAct: Synergizing Reasoning and Acting in Language Models**. *International Conference on Learning Representations (ICLR)*, 2023.

[2] Ahn M, Brohan A, Brown N, et al. **Do As I Can, Not As I Say: Grounding Language in Robotic Affordances (SayCan)**. *Conference on Robot Learning (CoRL)*, 2022.

[3] Liang J, Huang W, Xia F, et al. **Code as Policies: Language Model Programs for Embodied Control**. *IEEE International Conference on Robotics and Automation (ICRA)*, 2023.

[4] Wu Q, Bansal G, Zhang J, et al. **AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation**. *arXiv preprint arXiv:2308.08155*, 2023.

[5] Hong S, Zhuge M, Chen J, et al. **MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework**. *International Conference on Learning Representations (ICLR)*, 2024.

[6] Zhang S, et al. **MultiUAV-Plat: A Platform, Benchmark, and Workflow Framework for LLM-Based Multi-UAV Collaborative Mission Planning**. *arXiv preprint arXiv:2606.31073*, 2026. Repository: https://github.com/zhangsheng93/MultiUAV-Plat.

[7] Park J S, O'Brien J C, Cai C J, et al. **Generative Agents: Interactive Simulacra of Human Behavior**. *Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology (UIST)*, 2023.

[8] Mandi Z, Jain S, Song S. **RoCo: Dialectic Multi-Robot Collaboration with Large Language Models**. *IEEE International Conference on Robotics and Automation (ICRA)*, 2024.
