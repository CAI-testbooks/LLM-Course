# FlowInfer｜基于动态请求调度与显存管理的轻量级大语言模型推理引擎设计与实现

罗皓文 · SX2626027 · 大模型原理与技术 · 08 其他相关方向 · 个人项目

[项目与复现入口](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/README.md) · [实际测试源码](https://github.com/LuoHaowen0/FlowInfer/tree/eb44835114694810da85a7d36af490225903e62a) · [正式逐轮数据](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/formal/analysis/per-run.csv) · [配对统计](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/formal/analysis/summary.csv) · [单卡服务实测](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage04/demo-002.md)

## 1　同一条请求，先开始为什么反而晚完成？

在一张 RTX 4090 上回放混合请求，后到的 `short-13` 有两次截然不同的经历。同一条输入，输出均限制为 64 token。仅动态调度的 B 在 434.01 ms 给出首字，到第 8 个 token 后停了 219.39 ms。加上 KV 准入控制的 D 到 655.07 ms 才给出首字，却在 849.67 ms 就完成了，比 B 早 104.52 ms。

![图 1　J33 首轮后发请求 short-13 的累计输出](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage04/short-13.png)

图 1 的横轴从后发请求释放开始。曲线平坦表示没有新输出。B 在中途回收了这条请求的缓存，之后重新计算。D 把一部分等待移到了首字之前。这个例子来自 [B 的原始事件](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/formal/run-01-J33-B.json)和 [D 的原始事件](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/formal/run-01-J33-D.json)，用于解释机制。下文用全部三轮做比较。

**结论取决于用户在等什么。** 中间容量 J33 下，以已有预留的 C 为参照，联合策略 D 让正在生成的先发请求典型最长停顿缩短 62.47 ms。以已有动态调度的 B 为参照，D 消除了每轮 1,008 token 的重算，吞吐提高 10.16%，后发首字 P95 却增加 131.08 ms。若以默认 A 为参照，D 的吞吐下降 21.00%。因此，选择策略前要区分首字、输出连续性与整体处理能力。

## 2　问题从哪里来

交互式生成包含两类计算。Prefill（预填充，记 P）并行处理提示词，末块产生首个输出。Decode（解码，记 D 步）逐次推进已有序列。每条序列要保存之前计算的键和值，即 KV Cache。长提示连续占用引擎时，已经开始的回答可能停顿。若新请求把空闲块用尽，正在增长的回答又可能被抢占。两个问题都能造成“卡住”，干预点分别是**下一个计算阶段**和**允许进入的请求集合**。

| 迭代及证据 | 实验观察 | 对下一步的影响 |
| --- | --- | --- |
| [PR1 #216](https://github.com/CAI-testbooks/LLM-Course/pull/216) · [基线](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage01/analysis/per-run.csv) | PPU-ZW810E，6 轮 99 条。16 条短请求中加入一条 2,048-token 长请求，最长间隔的典型值从 27.64 升至 113.37 ms。计划 50 ms 到达，实际约 278–290 ms 才入队 | 固定时间回放受引擎步长影响。改用生成进度触发，单独观测长 P 与短请求输出 |
| [PR2 #231](https://github.com/CAI-testbooks/LLM-Course/pull/231) · [动态调度](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage02/stage02-4090-001/formal/analysis/paired.csv) | RTX 4090，18 轮 300 条。T 场景等 16 条短请求各完成至少 8 次 Decode。B 对 A 的最大间隔指标下降 45.16%，长首字增加 200.81 ms，吞吐下降 31.79% | 同时报告被保护和被推迟的请求，继续检查缓存增长 |
| [PR3 #256](https://github.com/CAI-testbooks/LLM-Course/pull/256) · [KV 预留](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage03/stage03-4090-002/formal/analysis/paired.csv) | RTX 4090，18 轮 288 条。K16 下 C 对 A 每轮抢占 8→0、重算 2,048→0，吞吐 +9.00%，完成 P95 −65.46 ms，首字 P95 +194.89 ms。K32 下两组都无抢占 | 加入长提示与后发短请求，检验两种机制联用时收益能否保留 |

PR1 混合组还多了一条请求。前三阶段设备、触发规则和负载不同，表中数字仅用于说明选题与迭代，不参与 PR4 配对。

**相关工作与实现边界。** [PagedAttention](https://arxiv.org/abs/2309.06180) 讨论 KV 的分页与共享，[Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) 利用分块预填充构造减少解码停顿的批次。FlowInfer 复用 [nano-vLLM 固定提交](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8) 的模型执行、注意力、分块、块表、前缀复用及基础抢占，保留 [MIT 许可](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/tests/upstream/LICENSE)。本项目在调度层控制分块之间何时切换、每步可处理多少输入、首次准入时留多少增长空间。每步只执行一种阶段，未实现同一批次混跑 P 与 Decode，也未对上述系统做性能排名。

## 3　方法与工程实现

| 策略 | 选择阶段及输入预算 | 首次准入 | 在消融中回答的问题 |
| --- | --- | --- | --- |
| A | 上游 Prefill 优先 | 即时可分配 | 默认行为如何 |
| B | 动态切换，256 或 1,024 token | 即时可分配 | 给生成让出执行机会有何代价 |
| C | 上游 Prefill 优先 | 短期 KV 预留 | 限制新请求能避免多少返工 |
| D | 动态切换，256 或 1,024 token | 短期 KV 预留 | 两种资源同时竞争时，哪些用户受益 |

```mermaid
flowchart TD
    I["到达队列与活跃序列"] --> H["只读探测队首的块需求和 Decode 可行性"]
    H --> S{"在可行阶段中选择"}
    S -->|Prefill| P["选择输入预算，逐候选更新预留"]
    P --> Q{"当前候选可分配且满足准入条件？"}
    Q -->|是| A["分配块并加入本步"]
    A -->|还有预算与候选| Q
    A -->|批次已满或无候选| E["执行一步，记录区间与输出，回收完成序列"]
    Q -->|否| B["停在队首，保留本步已选序列"]
    B --> E
    S -->|Decode| D["推进活跃序列，需要时扩块或抢占"]
    D --> E
    E -->|仍有请求| I
```

### 3.1　先问能不能执行，再问该谁执行

[JointScheduler](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/benchmarks/joint_scheduler.py) 将 C 的检查接到 [DynamicScheduler](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/benchmarks/dynamic_scheduler.py) 的队首探测和批内执行路径。探测只读。若长提示在等待但队首无法获得块，就让可执行的 Decode 推进。若两侧都不能前进，记录队列、进度和容量诊断。选定 P 后，每次真正分配都用最新状态复核。这样既避免空转，也避免一个批次里的多个候选重复使用同一份余量。

两侧都可行时，[阶段规则](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/benchmarks/policy.py) 按优先级执行。连续竞争下刚做过一次 P 就让出给 Decode。连续两次竞争 Decode 或队首已等 40 ms 则优先 P。其余情况看距上次 Decode 是否已达 10 ms，到期选 Decode，否则选 P。竞争时若至少 8 条运行中或 Decode 已到期，P 预算降至 256，否则用 1,024。仅 P 可执行时用大预算。40 ms 只影响可行阶段之间的选择，无法保证首字在 40 ms 内出现。

### 3.2　给即将跨块的请求留空间

每个块容纳 256 个位置。设当前序列预计写入到位置数 `k`，已有 `b` 块。用 16 个未来位置估计下一次扩容，受最大上下文 4,096 限制。

```text
extra(k, b) = max(0, ceil(min(k + 16, 4096) / 256) - b)
普通首入条件 = 当前能分配，并且 F - need >= R + Q
```

`F` 是空闲块数。`need` 是候选现在净占的空闲块数，命中仍被引用的前缀只增引用，命中在空闲队列里的前缀仍消耗空闲名额。`R` 对活跃序列和本步已选序列去重，按本步计划执行后的位置累计 extra。`Q` 是候选获得完整输入块表后的未来增量。例子是 248 个位置已占 1 块，未来 16 个位置会越过 256，需要再留 1 块。

预留是准入判断，没有提前占用显存。部分 P 继续用已有块表，抢占重入按即时可分配性恢复。空池允许满足整条容量上限的队首启动，以免保守预测阻塞第一条请求。[预留函数](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/benchmarks/reservation.py) · [准入与事件](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/benchmarks/reservation_scheduler.py)

### 3.3　回到图 1，按步复查

| 步号（从 1 起） | 可核对的事件 | 对请求的影响 |
| --- | --- | --- |
| B 31、39–42 | `short-13` 第 31 步拿到首字。随后在空闲为零时，依次抢占 16、15、14、13 号短请求，分别已写 249、251、253、255 个位置 | 13 号拿到 8 个输出后失去块表 |
| B 82 | 13 号重入，执行区间为 `[0,256)`。其中 `[0,255)` 已执行，位置 255 是新的 | 本条重算 255，四条合计 1,008。直接用 4 × 256 会多算 16 |
| D 29 | 接收 12 号后 `F=4`。13 号需要 1 块，已接收请求近期还要 4 块，自己还要 1 块。`4−1 < 4+1`，记录 `defer` | 按队首先后顺序，14–16 号也等待。日志中一个被暂缓的 ID 对应四条等待请求 |
| D 77–78 | 八条先发短请求完成，空闲从 0 升至 16。下一步同时接收 13–16 号 | 13 号开始后不再重算，64 个输出在约 195 ms 内完成 |

`probe` 表示检查当时是否可行，`allocate` 才改变块池。D 第 22 步对 9 号的探测通过，但调度器选了 Decode。仅统计通过探测的次数会高估实际准入。

## 4　怎样做可比的四组实验

**真实 GPU 执行，合成负载。** 使用 [Qwen3-0.6B 固定版本](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)。16 条短输入各取阶段一 S 的 128 个 token，再拼接循环中下一条的前 120 个。另取 M 的一条 2,048-token 长输入。17 个首 token 互异，避免共享起始前缀。固定种子 42，温度 0.7，忽略 EOS，每条生成 64 token。正式实验观察的是调度行为，不评估文本质量。[输入生成与清单](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/benchmarks/stage04.py) · [实验配置](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/configs/stage04.json) · [冻结记录](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/freeze.json)

1. 先到 8 条短请求。等最慢的一条完成第 4 次实际产生输出的 Decode。P 产生的首字单独计算。36 轮都在第 6 步触发，此时每条已有 5 个输出。
2. 记该步结束为触发点，在下一次调度前依次释放一条长请求和 8 条后发短请求。九条共享计划到达时刻，分别记录实际入队时刻。此设计对齐生成进度，墙钟到达时间可以不同。
3. 最后一个输出无需再写 KV。短请求最多写 248+63=311 个位置，占 2 块。长请求最多写 2,111 个位置，占 9 块。J25 刚容纳先发加长请求的峰值（8×2+9），J41 可容纳全部（16×2+9）。J33 位于二者中间，允许部分后发提前进入，最适合检验过早准入。
4. 15 个冒烟、服务演示和 12 个预跑与正式统计分开。预跑确认 J33 能触发关键机制，再冻结正式计划。每次独立进程预热并重置缓存元数据与调度状态。三轮中 J33 顺序为 ABCD、DCBA、BCDA，另两档也轮换。轮换只能部分平衡次序偏差。

**如何复算。** 每次运行 17 条请求共享引擎时钟。分析单位为同一容量、同一轮编号的 A/B/C/D 四元组，共 9 组。先在每轮算差值或相对变化率 `100 × (新−旧) / 旧`，再取三轮中位数、范围和方向。分母为零则只报绝对变化。三轮仅作描述性比较，612 条请求不能算作 612 次独立重复。

| 指标 | 计算方法 |
| --- | --- |
| 先发典型最长停顿，主比较 D−C | 对每条先发请求，取结束时刻严格晚于触发点的完整相邻输出间隔（ITL），包括跨触发点的区间。先取每条最大值，再取 8 条中位数。同时报告 8 条的最大值及所有合格间隔合并的 P95 |
| 重算 token，主比较 D−B | 同一请求每次执行区间与历史执行位置并集求交，累计交集大小。同一位置重复多次则多次计入。用总处理量减 `16×311+2111=7,087` 交叉检查 |
| 首字时间 TTFT 与完成时延 | 从各自计划到达算到第一个和最后一个输出可见。长请求单列，后发 8 条报中位数和 P95，完成 P95 基于 17 条。P95 做线性插值，8 条样本的尾部对单条请求敏感 |
| 整轮吞吐 | 1,088 个输出 token 除以从先发到达到最后完成的秒数，包含触发前的时间，排除加载与预热 |

## 5　RTX 4090 实测结果

[正式验收](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/formal/analysis/checks.json)覆盖 36/36 轮，612/612 条请求完成，39,168 个输出 token，失败和超时均为 0。每轮都达到对应的逻辑块容量上限，最终全部归还。下表各格取三轮的中位数。时间为 ms，吞吐为输出 token/s。“停顿”列是先发典型最长停顿，本批 12 格的先发最长停顿最大值中位数也与该列相同。“抢占”同时为该格每轮唯一受害请求数。

| 容量·策略 | 停顿 | ITL P95 | 长首字 | 后发首字中位 / P95 | 抢占 / 重算 | 完成 P95 | 整轮耗时 | 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J33·A | 125.85 | 4.92 | 61.97 | 106.35 / 120.88 | 4 / 1,024 | 661.90 | 880.42 | 1235.77 |
| J33·B | 35.16 | 34.47 | 260.37 | 416.52 / 526.13 | 4 / 1,008 | 1004.39 | 1223.91 | 888.96 |
| J33·C | 97.49 | 4.90 | 62.60 | 245.28 / 398.75 | 0 / 0 | 634.30 | 847.32 | 1284.06 |
| J33·D | 34.99 | 34.39 | 260.42 | 525.59 / 655.07 | 0 / 0 | 885.00 | 1109.02 | 981.05 |
| J41·A | 125.22 | 4.85 | 61.54 | 105.66 / 120.29 | 0 / 0 | 661.85 | 679.71 | 1600.67 |
| J41·B | 34.81 | 34.27 | 259.02 | 413.10 / 520.40 | 0 / 0 | 1003.88 | 1075.75 | 1011.38 |
| J41·C | 126.33 | 4.85 | 62.01 | 106.58 / 121.37 | 0 / 0 | 659.54 | 677.40 | 1606.15 |
| J41·D | 35.10 | 34.39 | 260.69 | 415.24 / 523.11 | 0 / 0 | 1004.42 | 1076.29 | 1010.88 |
| J25·A | 124.54 | 4.91 | 61.24 | 104.98 / 119.55 | 8 / 2,016 | 641.16 | 872.74 | 1246.65 |
| J25·B | 34.94 | 32.97 | 260.71 | 545.21 / 561.54 | 0 / 0 | 759.23 | 1017.28 | 1069.52 |
| J25·C | 67.74 | 4.77 | 62.63 | 381.38 / 395.92 | 0 / 0 | 595.17 | 840.16 | 1294.99 |
| J25·D | 35.10 | 33.20 | 261.19 | 547.11 / 563.09 | 0 / 0 | 762.16 | 1018.20 | 1068.56 |

![图 2　分容量对比四策略，点为各次实测](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage04/stage04-4090-002/formal/analysis/capacity-tradeoffs.png)

### 5.1　J33 的两个主问题

| 同轮比较 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 中位数 | 三轮方向 |
| --- | ---: | ---: | ---: | ---: | --- |
| D−C 先发停顿（ms） | −62.24 | −62.47 | −62.73 | −62.47 | 全降 |
| D−B 重算（token） | −1,008 | −1,008 | −1,008 | −1,008 | 全降 |
| D−B 后发首字 P95（ms） | +128.50 | +131.08 | +134.94 | +131.08 | 全升 |
| D 相对 B 的吞吐 | +11.90% | +10.16% | +9.31% | +10.16% | 全升 |

**动态调度保护了哪种等待？** D 相对 C 的停顿下降率中位数为 64.14%。所有轮次中，8 条先发请求都与长 P 有重叠。A/C 用两步完成长 P，中间没有先发 Decode。B/D 用八步，七个间隙都执行了先发 Decode。J33 的 D 在触发后约 0.20 ms 开始长 P、260.42 ms 完成，C 对应 0.20 和 62.60 ms。D 并未等先发全部结束才处理长提示。

连续长阻塞被分散到更多输出间隔，典型最长停顿下降的同时，先发 ITL P95 增加 29.49 ms。相对 C，D 的长首字增加 197.82 ms，后发首字 P95 增加 256.31 ms，吞吐下降 23.53%。因此，最长停顿改善不能代表所有输出都更流畅。

![图 3　首个完整 J33 四元组，以进度触发点对齐](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage04/stage04-4090-002/formal/analysis/timeline-J33.png)

**KV 预留何时值得？** J33 的 B 和 D 分别在触发后 265.36 和 265.47 ms 首次服务后发组，差别主要出现在后续请求。D 避免了 B 每轮四次抢占，完成时延 P95 下降 117.47 ms，先发停顿仅变化 −0.34 ms。收益集中于减少重复工作，等待主要由队尾承担。表中各策略单独取中位数，二者相减与先配对再取中位数可能不同。

| J33 辅助比较，三轮配对中位数 | 先发停顿 ms | 重算 token | 后发首字 P95 ms | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: |
| B−A | −90.72 | −16 | +403.81 | −27.93% |
| C−A | −28.82 | −1,024 | +277.88 | +2.93% |
| D−A | −91.06 | −1,024 | +534.19 | −21.00% |

对同一停顿指标逐轮算 `(D−C)−(B−A)` 得 +28.48 ms（+26.96 至 +28.96）。正号表示已有预留时，动态调度额外缩短的停顿变少。C 自身已减少一部分阻塞，不能把 B、C 单独的改善相加预测 D。[逐请求](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/formal/analysis/per-request.csv) · [逐轮配对](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/formal/analysis/paired.csv)

### 5.2　为什么更小的池反而没有重算？

| 容量 | D−C 停顿 ms，中位数〔最小，最大〕 | D−B 重算 token | D 相对 B 吞吐，中位数〔最小，最大〕 |
| --- | ---: | ---: | ---: |
| J41 | −91.77〔−92.71，−88.74〕 | 0 | +0.19%〔−0.15%，+0.48%〕 |
| J33 | −62.47〔−62.73，−62.24〕 | −1,008 | +10.16%〔+9.31%，+11.90%〕 |
| J25 | −32.48〔−33.45，−31.14〕 | 0 | +0.49%〔−0.71%，+3.01%〕 |

J41 能容纳全部峰值，预留没有拦截新请求。J25 下 C/D 暂缓的队首为 9 号。[J25 的 B 首轮](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/formal/run-01-J25-B.json)中，长 P 最后一块在第 21 步完成，剩一个空闲块。第 22 步长请求 Decode 用去最后一块，后发请求只能等待已有请求完成。B 首次服务后发组的三轮中位数为触发后 499.35 ms，远晚于 J33。小池在这条执行路径上自然限制了并发。J25 的 A 仍有 8 次抢占，说明容量与准入时机共同决定风险。两端容量下 B 已无重算，D 对 B 的吞吐变化都跨零。

**如何选择。** 在这组 J33 负载中，若优先后发首字，A 的 P95 最低。若优先吞吐且希望避免重算，C 达到 1,284.06 token/s。若优先缩短先发最坏停顿且能承担后发等待，D 兼顾短停顿和零重算。这里没有给所有负载指定统一默认策略。

## 6　正确性、服务与复现

### 6.1　把功能测试与性能测量分开

- **Mac CPU 合成验证。** 从实测运行包重新解压，68 个包内文件与测试提交一致，120 项测试通过。覆盖 H=0 时 D 与 B 逐步对照、四组消融（C 仅启用预留）、临界等号、前缀引用、部分 P、重入、进度触发、池回收、日志异常及 HTTP 回环。另跑 36 次合成回放，612 条请求全部完成。合成执行不做真实模型前向，时间与吞吐列留空，仅作功能与计数证据。
- **GPU 正确性。** [15 个冒烟任务](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/smoke/smoke-checks.json)中，四策略各自开关观测后的输出 ID 匹配，四组小样本贪心输出一致。另用 480 输入、40 输出、4 块的恢复用例。A 和 D 均发生一次抢占，均复用了自己的完整前缀并重算 256 个位置，恢复后贪心输出一致。16 个位置的前瞻无法覆盖整个生成期，D 仍可能抢占。小样本一致性不能证明所有浮点路径和随机采样结果都相同。
- **返回后核验。** 核对 ZIP 外层摘要、包内清单、源码指纹、设备、输入、执行策略、输出与回收。重建预跑和正式的 8 份 CSV，逐字节一致。[独立复算脚本](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage04/audit_002.py)使用标准库集合按绝对位置核对重复执行，从输出事件重建触发时刻和延迟。48 轮各核对 15 项逐轮指标，其中 14 项再核对配对与汇总。原始数据、分析结果与附加解释图分开保存。

### 6.2　真实单引擎双请求

[服务实现](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/flowinfer/serve.py)在一个进程加载一个模型。HTTP 线程读写请求，主线程串行管理分词、入队、引擎步进和块回收。空闲时最多等 10 ms 汇合并发请求，运行时在步间接纳新请求。服务使用对话模板与正常 EOS。仅监听回环地址，提供 `GET /health`、`POST /generate` 和 `GET /trace`。请求总上限 32，超限返回 429。客户端超时后，已进入引擎的有界生成仍会执行至释放。

![图 4　由真实 GPU 服务逐步日志重建的请求与空闲块采样](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage04/demo-002.png)

| 提示主题 / 请求前缀 | 输入 / 输出 token | 服务端 TTFT | 服务端完成 | 客户端完整响应 |
| --- | ---: | ---: | ---: | ---: |
| Prefill 与 Decode · `e508a66e` | 44 / 128 | 251.86 ms | 596.96 ms | 636.69 ms |
| KV Cache · `caa232e5` | 40 / 128 | 229.41 ms | 574.51 ms | 636.11 ms |

两条响应的 `engine_id` 同为 `9240c105595f4086acd0462913ac47e6`。第一步同时处理两个提示，之后 127 步 Decode 均有两个请求参与。首步前空闲 41 块，首步结束 39 块，末步后恢复至 41 块，服务退出码 0。图中棕点为采样值。两条请求的接收时刻不同，所以同一步产出首字也会有不同 TTFT。接口一次返回完整文本，服务端 TTFT 包含排队和分词，不能作为客户端流式首字时间。

第一条回答开头为 “In an LLM (Large Language Model) serving system, **prefill** and **decode** are two core techniques used to process input text, with distinct roles and workflows.” 两个回答都在句中达到 128 token 上限。本次验证请求确实共享引擎并正常回收资源，未对回答质量或持续负载能力评分。

[实际回答](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/demo/attempt-1/responses.json) · [逐步参与者](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/demo/attempt-1/trace.json) · [并发校验](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/demo/demo-checks.json) · [进程状态](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/service-process.json) · [演示与复跑说明](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/docs/demo.md)

### 6.3　从干净目录复算

[实测代码](https://github.com/LuoHaowen0/FlowInfer/commit/eb44835114694810da85a7d36af490225903e62a)为 `eb44835`，[原始归档](https://github.com/LuoHaowen0/FlowInfer/commit/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e)为 `71b7446`，下列复算版本 `33f4f6a` 增加独立检查与图 1、4，不改运行源码。先在新目录执行以下命令，无需 GPU 或模型。

```bash
git clone https://github.com/LuoHaowen0/FlowInfer.git
cd FlowInfer
git checkout --detach 33f4f6a87da2025bca1a575a66a0948e77643296
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q -ra tests
python results/stage04/audit_002.py
python -m benchmarks.analyze_stage04 --input results/stage04/stage04-4090-002/formal --out runs/recheck
python results/stage04/plot_002.py --out runs/figures
python scripts/run_stage04_cpu.py --out runs/synthetic
```

重新上机使用独立工作树和[固定 GPU 依赖](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/requirements-gpu.txt)，按[上机说明](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/docs/stage04.md)准备模型和环境。实测为 Linux x86-64、单张 RTX 4090、驱动 610.57.04、Python 3.12.11、PyTorch 2.8.0+cu128、BF16、FlashAttention 2.8.3、Triton 3.4.0、Transformers 4.57.1。以下 GPU 命令在对应环境执行，输出目录每次新建。

```bash
git worktree add --detach ../FlowInfer-gpu eb44835114694810da85a7d36af490225903e62a
cd ../FlowInfer-gpu
export MODEL_DIR="$HOME/models/Qwen3-0.6B-c1899de"
CUDA_VISIBLE_DEVICES=0 python scripts/run_stage04_gpu.py --model "$MODEL_DIR" --backend cuda --out runs/stage04-4090-replay
```

该命令依次执行预检、冒烟、服务、预跑、正式实验并生成回传 ZIP 和摘要。单独演示时，先结束压测，在同一工作树的两个终端分别运行以下命令。

```bash
CUDA_VISIBLE_DEVICES=0 python -m flowinfer.serve --model "$MODEL_DIR" --policy D --logical-blocks 41 --port 8000
# 第二个终端
python scripts/demo_stage04.py --url http://127.0.0.1:8000 --out runs/demo
```

## 7　失败记录、贡献与局限

**失败也影响结论的可信度。** PR2 首次冒烟中进程分得 624 与 626 块，检查中止。保留原阈值重跑，所有进程均为 626，最初波动原因未确定。PR3 [首批预检](https://github.com/LuoHaowen0/FlowInfer/blob/33f4f6a87da2025bca1a575a66a0948e77643296/results/stage03/stage03-4090-001/return-status.json)发现 tokenizer 配置哈希不符，更正模型文件后另开批次。PR4 的 001 现场记录显示，无观测 worker 成功时省略 `error`，汇总器直接取键而退出。修正精简记录解析并补回归测试后，以 002 全量重跑。001 缺少本次可核验的原始回传，未计入统计。

**项目贡献与实验分工。** 本人选定单卡推理调度与显存管理问题，组织分阶段实验及课程提交。项目新增的工作包括进度触发回放、逐 token 与块事件记录、动态调度、准入和联用、四组对照、单引擎服务及复核工具。Codex 辅助编写和修改代码。第一阶段由我提供实验命令，他人在 PPU-ZW810E 上执行，第二、三、四阶段由本人租用优云智算实例并执行。第四阶段按[运行记录](https://github.com/LuoHaowen0/FlowInfer/blob/71b7446d5a04e4eb78f62c4dfa1bb6065ef46c7e/results/stage04/stage04-4090-002/provenance.json)列示，提供方、执行人、费用和实际计费时长未记录。002 于 2026-12-31 UTC 运行，脚本耗时约 48 分 23 秒，包含初始化和验证。

**证据边界。** 物理 KV 池为 626 块。J25/J33/J41 控制的是调度器可见容量。正式运行的 PyTorch 峰值分配约 18.29 GiB、峰值保留约 18.37 GiB，不能据此声称节约了相同比例的显存。单卡、小模型、无跨请求共享起始前缀的受控流量、三次重复，均限制了外推范围。预跑专门确认了 J33 的冲突机制，正式结论只针对这类负载。下一步可用固定到达率和自然结束长度复测，分别约束先发停顿与后发首字 P95，再扫描前瞻长度，检查队首阻塞和饥饿风险。
