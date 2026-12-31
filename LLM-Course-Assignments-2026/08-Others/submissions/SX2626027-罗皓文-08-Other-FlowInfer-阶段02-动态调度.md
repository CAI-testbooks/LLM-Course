# 基于动态请求调度与显存管理的轻量级大语言模型推理引擎设计与实现

**FlowInfer 第二阶段 · 动态请求调度**

罗皓文 · SX2626027 · 08 其他相关方向 · 个人项目 · 2026-12-26

在单张 RTX 4090 上，当 16 条短请求都完成至少 8 次解码后插入长输入，动态调度 B 将短请求的典型最长停顿从 67.02 ms 降至 37.67 ms。按同轮 A/B 配对，停顿下降率中位数为 **45.16%**，代价是长请求首字多等 **200.81 ms**，整轮输出吞吐下降 **31.79%**。三轮变化方向一致。

[独立项目](https://github.com/LuoHaowen0/FlowInfer) · [第一阶段 PR #216](https://github.com/CAI-testbooks/LLM-Course/pull/216) · [测试代码 dea04e10095fd7f362679e2a44ca0d1c2aa22db1](https://github.com/LuoHaowen0/FlowInfer/tree/dea04e10095fd7f362679e2a44ca0d1c2aa22db1) · [数据归档 c8645feda8c19cd927a6c37ede602a85f9357945](https://github.com/LuoHaowen0/FlowInfer/tree/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02)

## 1. 为什么按生成进度插入长请求

多人共享推理引擎时，读入一篇长文档可能让其他人的回答暂时停住。第一阶段在 PPU-ZW810E 上将长请求安排在第 50 ms，实际到队列时已是 277.86–289.75 ms。引擎只能在步间接收请求，两次长预填充都发生在第一轮解码前。若只看这条轨迹，很难判断生成已经稳定时的表现。[阶段 01 原始数据](https://github.com/LuoHaowen0/FlowInfer/tree/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01)

本阶段沿用固定时刻插入的 M，并增加进度触发的 T。预填充（P）处理输入，最后一块产生首个输出，随后每次有效解码（D）再生成一个 token。T 仅在 D 步确实产生新输出时给对应短请求计数，取 16 条请求的最小值。第一次达到 8 时，每条都还活跃且已有至少 9 个输出。记录该步完成时刻，在下一次调度前释放长请求。T 控制生成进度，实际触发时间允许不同。A 和 B 在本次同一卡上重新测量。

## 2. 改动与基线

Sarathi-Serve 将预填充分块，设计批次以便在加入请求时维持既有解码。FlowInfer 的固定版 nano-vLLM 已支持分块，每个引擎步只接收一个阶段标志。原版 A 在可执行时优先 P，只有批首可分块。B 复用这个机制，在步与步之间选择阶段和输入预算。未与其他系统做同机性能比较。[Sarathi-Serve，OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [上游调度器](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py) · [引擎步进](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py)

每一步只读当前队列、可执行性、计时和已完成步数。调度器看不到实验标签、未来到达或剩余输出长度。

```text
双方都空时由回放器等待下一次到达
仅 P 可执行 → P，预算 1024
仅 D 可执行 → D，每序列 1 token
双方都能推进时，按顺序选第一条命中规则
  连续竞争 P 达 1 步 → D
  连续竞争 D 达 2 步，或队首已等 40 ms → P
  距上次生成服务已满 10 ms → D
  其余 → P
竞争下选 P，活跃数 ≥ 8 或生成间隔 ≥ 10 ms 时预算 256，否则 1024
执行结束后更新计时与竞争步数，单侧执行时清零连续计数
```

队首从入队或上次分块完成计时。首轮 D 前以首次活跃输出为计时起点。10 ms 是步边界的检查阈值，单个内核仍需运行完毕。B 沿用上游前缀复用、按需跨块、抢占与释放路径。首次 P 建立块表，后续分块继续用它，因此减少单步计算量并不保证减少显存分配。[决策函数](https://github.com/LuoHaowen0/FlowInfer/blob/dea04e10095fd7f362679e2a44ca0d1c2aa22db1/benchmarks/policy.py) · [调度实现](https://github.com/LuoHaowen0/FlowInfer/blob/dea04e10095fd7f362679e2a44ca0d1c2aa22db1/benchmarks/dynamic_scheduler.py) · [MIT 许可](https://github.com/LuoHaowen0/FlowInfer/blob/dea04e10095fd7f362679e2a44ca0d1c2aa22db1/tests/upstream/LICENSE)

## 3. 实验条件与复现

使用 Qwen3-0.6B，模型与 tokenizer 固定为 `c1899de289a04d12100db370d81485cdf75e47ca`。单卡 BF16，Linux x86-64，驱动 610.57.04，Python 3.12.11，torch 2.8.0+cu128，Triton 3.4.0，FlashAttention 2.8.3，Transformers 4.57.1。上限为每步 1,024 个输入 token、32 条序列和 4,096 上下文。KV 池 626 块，每块 256 token。固定种子 42、温度 0.7，压测忽略 EOS。[环境](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/provenance.json) · [冻结配置](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/frozen-stage02.json) · [运行顺序和指纹](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/manifest.json)

- S 的 16 条短请求均在 0 ms 到达，各输入 128、输出 64 token。输入由固定词表和种子生成并编码。
- M 在 S 上增加一条输入 2,048、输出 64 token 的请求，计划第 50 ms 到达。T 只更换释放条件。两策略按请求 ID 共用输入。[S](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/workload-S.json) · [M](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/workload-M.json) · [T](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/workload-T.json)
- 每次独立进程加载，同一预热请求生成 16 个 token，预热后重置策略状态和采样种子。先做冒烟、六轮预跑，再冻结参数。正式顺序依次为 SMT（AB）、TMS（BA）、MTS（AB），逐场景配对。回放限时 60 秒，进程限时 360 秒。

在指定测试提交、已配置的 CUDA 环境和本地模型目录下执行。下载版本、依赖、校验和回传方法见[复现说明](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/docs/stage02.md)。

```bash
python -m pytest -q -ra
python -m benchmarks.stage02 --config configs/stage02.json --dry-run
python scripts/run_stage02_gpu.py --config configs/stage02.json --model "$MODEL_DIR" --backend cuda --out runs/stage02-4090-001
python -m benchmarks.analyze_stage02 --input runs/stage02-4090-001/formal --out runs/recheck-4090
```

## 4. 结果

主指标先取每条短请求触发后最大的相邻输出间隔，再对 16 条取中位数。只要后一个输出晚于触发点，跨越触发点的间隔也完整计入。全程指标用全部间隔。TTFT 从计划到达（T 长请求用触发时刻）计至首个可见 token。短 ITL P95 汇集轮内全部短请求的相邻间隔。输出吞吐按成功输出总数除以从首个计划到达到最后完成的秒数计算。

每组均完成 3/3 轮，S 每策略 48/48 条，M、T 每策略各 51/51 条。下表为三轮中位数（最小–最大），时间单位 ms，吞吐单位 token/s，— 表示不适用。[逐请求](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/analysis/per-request.csv) · [逐轮](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/analysis/per-run.csv) · [汇总](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/analysis/summary.csv)

| 场景 / 策略 | 全程短最大 ITL 中位数 | 触发后短最大 ITL 中位数 | 短 TTFT P95 | 短 ITL P95 | 长 TTFT | 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| S / A | 19.11（19.08–22.04） | — | 242.69（242.67–261.33） | 3.35（3.34–3.36） | — | 2238.55（2178.65–2276.09） |
| S / B | 33.77（33.72–33.89） | — | 340.27（336.13–344.63） | 3.50（3.41–3.56） | — | 1873.37（1850.26–1875.30） |
| M / A | 82.34（81.51–82.61） | — | 241.05（237.70–242.49） | 4.91（4.82–4.99） | 252.86（248.78–254.66） | 1813.42（1798.72–1821.84） |
| M / B | 37.83（35.95–38.39） | — | 347.23（341.46–348.53） | 33.62（32.97–33.95） | 567.32（559.06–567.58） | 1215.30（1205.38–1217.40） |
| T / A | 67.02（66.64–68.69） | 67.02（66.64–68.69） | 242.17（241.15–243.65） | 4.89（4.81–4.98） | 62.03（61.52–63.65） | 1768.11（1762.05–1784.54） |
| T / B | 37.67（35.53–37.78） | 37.67（35.53–37.78） | 341.21（338.49–343.90） | 33.12（33.02–33.33） | 264.46（262.06–264.94） | 1212.22（1205.98–1212.47） |

S、M 比较全程停顿，T 比较触发后停顿。用未舍入原值逐轮计算下降率 100 × (A − B) / A、首字增量 B − A 和吞吐变化率 100 × (B / A − 1)，再汇总配对变化。负下降率表示停顿变长。M、T 的 A 和 B 每轮均有 16/16 条短请求的输出间隔与长 P 步存在正长度交集。[九组配对](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/analysis/paired.csv)

| 轮次 | A 停顿 ms | B 停顿 ms | 停顿下降率 | 长 TTFT 增量 ms | 吞吐变化率 |
|---|---:|---:|---:|---:|---:|
| S01 | 19.11 | 33.72 | -76.44% | — | -13.92% |
| S02 | 19.08 | 33.89 | -77.62% | — | -18.71% |
| S03 | 22.04 | 33.77 | -53.20% | — | -16.31% |
| M01 | 82.61 | 38.39 | +53.53% | +312.92 | -33.53% |
| M02 | 82.34 | 37.83 | +54.05% | +306.20 | -32.32% |
| M03 | 81.51 | 35.95 | +55.90% | +318.55 | -33.29% |
| T01 | 66.64 | 37.78 | +43.30% | +203.42 | -32.07% |
| T02 | 68.69 | 37.67 | +45.16% | +200.81 | -31.19% |
| T03 | 67.02 | 35.53 | +46.99% | +200.03 | -31.79% |

![第一轮 T 的 A/B 时间线，以各自触发为零点](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/analysis/timeline-T.png)

**读第一轮真实轨迹。** A 在第 10 步后触发，接着两步各处理 1,024 个长输入 token。B 在第 16 步后触发，最快的短请求已经完成 11 次 D，最慢的刚完成 8 次。第 17 步以 256 的预算开始长 P，第 18 步因 protect_decode 给 16 条短请求各生成一个 token。到第 31 步完成第八块，七个块间各插入一次 D。橙色表示长 P，红线为长首字。[01-T-A](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/run-01-T-A.json) · [01-T-B](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/run-01-T-B.json)

![T 三轮停顿、长首字和吞吐的配对变化，黑线为中位数](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/analysis/tradeoffs.png)

**峰值下降与等待次数。** T 的短 ITL P95 从 4.89 升至 33.12 ms。每轮短请求共有 1,008 个间隔。A 的两次连续长 P 落在每条短请求的同一个间隔里，B 的八次长 P 分散在八个间隔里。受影响间隔由 16 个增加至 128 个，足以改变 P95。T 长请求首次获服务等待的中位数仅从 0.10 增至 0.14 ms，长首字主要耗在开始服务之后。第一轮 B 的首块耗时约 29.60 ms，与 A 的 29.51 ms 接近，处理量却只有四分之一。具体内核开销仍需剖析。整轮耗时中位数从 615.35 增至 897.53 ms。

**不同到达条件。** M 长请求实际入队比计划迟约 157–166 ms。首次长 P 前的短请求最少 D 次数，A 为 0，B 为 1。M 停顿配对下降率中位数为 54.05%，长首字增加 312.92 ms。S 没有长请求，首批 8 条完成 P 也会触发小预算。首批短 TTFT P95 的三轮中位数从 212.31 变为 210.69 ms，后批从 242.69 升至 340.27 ms。S 吞吐配对下降 16.31%。因此当前规则适用于重点控制混合负载最长停顿的研究目标，普通负载也承担了代价。

## 5. 正确性、迭代与分工

Mac 的 66 项 CPU 测试全部通过，失败和跳过均为 0。固定上游队列和块管理器配合合成模型核对 token 归属、分块、抢占重入与回收。真机冒烟的自然回答可读，固定批次 A、B 各自开关观测时输出 ID 逐条一致，测试专用 argmax 的跨策略小样本也完全一致。正式随机采样的批次顺序可能改变，按请求检查观测输出和引擎结束序列。[测试](https://github.com/LuoHaowen0/FlowInfer/tree/dea04e10095fd7f362679e2a44ca0d1c2aa22db1/tests) · [冒烟对照](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/smoke/smoke-checks.json)

第一次独立冒烟中，自然请求进程分配 624 块，其余六个进程分配 626 块，环境检查中止。保留原记录，沿用相同代码和阈值重新启动完整批次。重跑中所有进程均为 626 块，波动原因未记录。六轮预跑单独保存。18 个正式任务共完成 300/300 条请求、19,200 个输出 token，失败、超时均为 0，每轮回收至 626 个空闲块。活跃块占用峰值为 25/626（3.99%），设备已分配和保留显存峰值分别约 18.29、18.37 GiB。抢占次数与重算量未采集。Mac 验证两份回传包及包内摘要，从归档重建的预跑与正式共八份 CSV 逐字节一致。[首次冒烟](https://github.com/LuoHaowen0/FlowInfer/tree/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-smoke-mirror/smoke) · [预跑](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/pilot/analysis/checks.json) · [正式验收](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/analysis/checks.json)

项目新增轮间动态调度、进度触发、配对分析和校验脚本。Codex 辅助实现代码、测试、打包、复算与文稿整理。单卡环境和命令执行由本人租用优云智算平台24gb显存4090完成，回传记录未注明提供方、执行人和费用。两次脚本用时分别为 300.18 秒和 1,217.55 秒，计费时长未记录。

## 6. 局限与下一步

本次只测一张卡、一个模型和固定长度的合成负载。三轮用于描述变化方向，同步生成的 16 条请求共享执行步。A/B 同时改变交替顺序和预算，无法拆分各自贡献。下一阶段计划在受控 KV 容量下比较 A/C，之后再验证联合策略、部署与演示。
