# 基于动态请求调度与显存管理的轻量级大语言模型推理引擎设计与实现

**FlowInfer 第三阶段 · KV 块预留与请求准入**

罗皓文 · SX2626027 · 08 其他相关方向 · 个人项目 · 2026-12-29

在单张 RTX 4090 的 K16 逻辑块预算下，策略 C 在三轮中均将原版 A 的每轮 8 次抢占和 2,048 个重算 token 降为 0。按同轮 A/C 配对，整轮吞吐提升 **9.00%**，完成时延 P95 缩短 **65.46 ms**，首字延迟 P95 增加 **194.89 ms**，均为三轮配对变化的中位数。C 让后半批请求先排队，换取已开始生成的请求能连续执行到完成。

[独立项目](https://github.com/LuoHaowen0/FlowInfer) · [基线评测 #216](https://github.com/CAI-testbooks/LLM-Course/pull/216) · [动态调度 #231](https://github.com/CAI-testbooks/LLM-Course/pull/231) · [测试源码](https://github.com/LuoHaowen0/FlowInfer/tree/bf34b95aedb668377392390fef784918e03b2afe) · [数据归档](https://github.com/LuoHaowen0/FlowInfer/tree/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03)

## 1. 为什么要做块池压力实验

PR1 建立了请求到达回放、逐 token 观测和块回收检查。PR2 测量了动态调度 B 对长短混跑的影响，但其 4090 正式实验的活跃 KV 峰值约为 25/626 块。为研究容量紧张时的抢占，本阶段构造能同步跨块的负载，在同一物理池上设置三档可见的逻辑块数，只比较原版 A 和独立策略 C。[PR2 逐轮数据](https://github.com/LuoHaowen0/FlowInfer/blob/c8645feda8c19cd927a6c37ede602a85f9357945/results/stage02/stage02-4090-001/formal/analysis/per-run.csv)

PagedAttention 采用分页管理以降低 KV Cache 碎片并支持基于块的共享。固定版 nano-vLLM 已提供前缀哈希、引用计数、按需追加和抢占后的重新预填充。FlowInfer 在既有分配路径上加入短期增长预测和首次准入检查，并记录实际执行过的位置，便于追踪抢占及其重复工作。[PagedAttention 论文](https://arxiv.org/abs/2309.06180) · [上游 Scheduler](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py) · [上游 BlockManager](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py) · [MIT 许可](https://github.com/LuoHaowen0/FlowInfer/blob/bf34b95aedb668377392390fef784918e03b2afe/tests/upstream/LICENSE)

## 2. C 策略

A 用固定上游 Scheduler。C 保持 FIFO、可执行 Prefill 优先、每步的输入预算和 Decode 的抢占顺序。对持有 `b` 块、已经写入 `k` 个缓存位置的序列，C 用 `max(0, ceil((k+H)/256)−b)` 预测未来新增块数，预测位置截断到上下文上限。H 固定为 16 个 Decode 步。同批已经选中的序列用执行该步后的缓存位置，并按请求去重。候选自身从完整提示处理结束时开始估算。

```text
等待队首 → 当前容量检查 → 首次分配前检查未来预算
                                   ├─ 满足预算 → 分配实际需要的块并执行 Prefill
                                   └─ 暂缓     → 保留队首，执行已选 Prefill 或原版 Decode
已有块表的分块继续执行，抢占后按原容量规则重入
序列在 Decode 跨块时实际分配，完成时释放
```

记当前空闲数为 `F`、本次分配净占用为 `need`、活跃与同批需求为 `R`、候选自身需求为 `Q`。C 在 `F−need ≥ R+Q` 时接受候选。活跃共享命中只增加引用，命中已归还的前缀块仍要占回一个空闲名额。全空闲且队首通过单条可行性检查时，允许空闲例外启动。预留约束用于决定是否准入，实际空闲队列在分配时更新。

248-token 提示先用一块，Prefill 产生的首个输出要等下一步才作为输入写入 KV。接下来的八次 Decode 填到 256 个位置，第九次需要第二块。K16 准入第八条时，`F=9`、`need=1`、`R=7`、`Q=1`，两边正好相等。尝试第九条时，申请后只剩 7 块，未来需求为 9 块。队首被暂缓时，已有工作继续前进。[准入实现](https://github.com/LuoHaowen0/FlowInfer/blob/bf34b95aedb668377392390fef784918e03b2afe/benchmarks/reservation_scheduler.py) · [纯函数与前缀估计](https://github.com/LuoHaowen0/FlowInfer/blob/bf34b95aedb668377392390fef784918e03b2afe/benchmarks/reservation.py)

## 3. 实验与复算口径

使用单张 RTX 4090 24 GB、Linux x86-64、驱动 610.57.04、Python 3.12.11、torch 2.8.0+cu128、Triton 3.4.0、FlashAttention 2.8.3。模型为 Qwen3-0.6B 固定 revision `c1899de289a04d12100db370d81485cdf75e47ca`、BF16、seed 42、温度 0.7。引擎每步最多 1,024 个输入 token、32 条序列，上下文 4,096。上游固定提交为 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`。[运行环境](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/provenance.json)

从 PR1 的 S 输入生成 16 条不同首 token 的 248-token 提示，固定 ID 和入队顺序，在 0 ms 同时到达，各输出 64 token 并忽略 EOS。K32、K24、K16 各配对测三次。两组均先完成物理 KV 池初始化，再装入该场景的逻辑块管理器，预热后重置前缀元数据。每个任务独立进程，同卡串行。回放限时 60 秒，含模型加载的进程限时 360 秒。9 个冒烟和 6 个预跑与正式 18 轮独立保存。[正式矩阵与输入指纹](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/manifest.json)

抢占以真实 `preempt` 调用计数。重算取每次实际执行区间与该请求历史执行区间并集的交集长度。直接复用的前缀没有执行事件。固定负载的基础工作量是 `16×(248+64−1)=4,976` token，最后一个输出无需再次送入模型。逐轮同时用实际工作量减基础工作量、用区间并集，以及在 Mac 用独立逐位置集合，复核三种口径是否一致。

TTFT 和完成时延均从计划到达计时。吞吐按成功输出 token 除以首个计划到达到最终完成的耗时。后 8 条固定为 `short-09` 至 `short-16`，同样在 0 ms 到达。配对变化先用未舍入原值计算，再取同容量三轮的中位数和范围。三轮及共享执行步内的请求仅作描述性比较。[校验与复算代码](https://github.com/LuoHaowen0/FlowInfer/blob/bf34b95aedb668377392390fef784918e03b2afe/benchmarks/checks_stage03.py)

## 4. RTX 4090 实测结果

正式 18 轮完成 **288/288** 条请求，共输出 **18,432** token，无失败或超时。每个单元的完成数跨轮累计，其他列为三轮中位数（最小值至最大值）。抢占和重算在同一单元三轮一致。

| 容量 | 策略 | 完成/总数 | 抢占次数 | 重算 token | TTFT P95（ms） | 完成 P95（ms） | 输出 token/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K32 | A | 48/48 | 0 | 0 | 365.47（355.48–391.80） | 595.74（584.37–621.22） | 1,718.87（1,648.36–1,752.30） |
| K32 | C | 48/48 | 0 | 0 | 358.72（356.53–397.49） | 587.12（581.00–651.05） | 1,744.11（1,572.85–1,762.48） |
| K24 | A | 48/48 | 4 | 1,024 | 368.04（351.69–378.65） | 802.50（785.30–817.90） | 1,276.01（1,251.98–1,303.96） |
| K24 | C | 48/48 | 0 | 0 | 571.19（564.76–586.09） | 748.77（742.51–764.76） | 1,367.57（1,338.99–1,379.10） |
| K16 | A | 48/48 | 8 | 2,048 | 361.75（350.78–374.39） | 807.70（792.92–817.88） | 1,267.79（1,252.02–1,291.42） |
| K16 | C | 48/48 | 0 | 0 | 545.67（543.70–572.94） | 727.46（726.12–755.13） | 1,407.64（1,356.06–1,410.24） |

![图 1 各容量下 A/C 的抢占和重算](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/analysis/preemption-recompute.png)

图 1。每条连线连接同轮 A/C。三轮的抢占和重算计数完全重合。K32 的两组均未观察到抢占，其重算下降率省略。

![图 2 首个 K16 配对的空闲逻辑块时间线](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/analysis/free-blocks-K16.png)

图 2。横轴为各策略的引擎步。A 的第 13 步一次抢占后 8 条请求，之后用它们释放的块完成本步跨块，空闲数仍为 0。C 在第 3 步首次暂缓 `short-09`，前 8 条在第 65 步完成并释放全部 16 块，后 8 条在第 66、67 步分两批执行 Prefill。K16 和 K24 的 C 每轮均有 9 次预算暂缓和 54 次逻辑池容量不足，直接触发预算暂缓的都是同一个队首请求。其后的请求也受队列等待影响。[K16 第 1 轮 A](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/run-01-K16-A.json) · [K16 第 1 轮 C](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/run-01-K16-C.json)

| K16 配对 | 重算 token 变化 | TTFT P95 变化（ms） | 后 8 条 TTFT 中位数变化（ms） | 完成 P95 变化（ms） | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | −2,048 | +181.96 | +181.85 | −81.59 | +11.24% |
| 02 | −2,048 | +194.89 | +194.63 | −65.46 | +9.00% |
| 03 | −2,048 | +198.55 | +197.66 | −62.75 | +8.31% |

**等待移到了首字之前。** K16 后 8 条的 TTFT 中位数配对增加 194.63 ms，轮内单请求最长 ITL 的中位数从 A 的 146.06 ms 降至 C 的 18.08 ms（分别取三轮中位数）。A 让后 8 条先输出一部分，再抢占并恢复。C 让它们等前一批释放资源，开始生成后连续推进。C 实际执行从 7,024 降至 4,976 token，步数由 124 增至 130。整轮耗时的配对中位数缩短 65.46 ms。少重算与更短耗时在此负载中同时出现，实验没有分离批大小、调度开销与内核执行的各自贡献。

**不同压力下的变化。** K24 每轮少重算 1,024 token，吞吐配对变化中位数为 +6.95%（+4.88% 至 +8.08%），首字 P95 增加 207.43 ms。K32 的两组都在首次 Decode 前接纳全部 16 条，均执行 4,976 token，三轮吞吐变化为 +0.58%、+1.47%、−4.58%。因此宽松场景下未观察到一致的吞吐收益。所有正式环境的物理池均为 626 块。每轮逻辑池均达到过满占用并完整释放，设备显存峰值约为已分配 18.29 GiB、保留 18.37 GiB。实验结论限于固定物理池上的逻辑容量与调度权衡。[逐请求](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/analysis/per-request.csv) · [逐轮](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/analysis/per-run.csv) · [九组配对](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/analysis/paired.csv) · [汇总](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/analysis/summary.csv)

## 5. 正确性、调试与局限

首次批次 `001` 在预检时因 `tokenizer_config.json` 的 SHA-256 与固定 revision 不一致而停止。保留其错误包，使用相同源码和配置启动新批次 `002`，四个模型文件均通过哈希检查。成功批次的自然输出样例可读，A、C 各自开关观测时的输出 ID 一致，跨策略 argmax 与抢占恢复样例也通过。恢复冒烟中，A 的被抢占请求复用首块，从位置 256 恢复执行，实际重算 256 token。预跑及正式各四份 CSV 通过 Mac 逐字节复算，全部 24 轮又以独立位置集合核验模型工作量。[首次失败](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-001/return-status.json) · [冒烟检查](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/smoke/smoke-checks.json) · [正式验收](https://github.com/LuoHaowen0/FlowInfer/blob/0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc/results/stage03/stage03-4090-002/formal/analysis/checks.json)

Mac 上 95 项 CPU 测试通过，覆盖 H=0 等价、分块、共享前缀、抢占重入、块回收和失败诊断。视窗外的 F16 为合成执行器诊断，输入 224 token，第 33 次 Decode 才跨块。在 H=16 时 A/C 都有 8 次抢占和 2,048 个重算 token。H=32 仍漏过该边界，H=64 在 CPU 诊断中可以提前限制准入。F16 和 H 参数对照未纳入 RTX 4090 正式矩阵。真实实验只覆盖一个模型、一张卡、固定长度和同步到达。更长视窗、非同步到达及混合长度仍需单独测量。

## 6. 复现、分工与下一步

测试源码提交为 `bf34b95aedb668377392390fef784918e03b2afe`，包含正式数据的归档提交为 `0d5ed81cc81019d32bb43b9f38a9f6569d27d3dc`。以下命令可以在归档提交运行。本人制定阶段指南、租用优云智算实例并执行 GPU 实验。Codex 辅助实现、测试、打包、复算和整理文稿。成功批次脚本经过 1,406.14 秒，约 23 分 26 秒。实际计费时长和费用未记录。[复现说明](https://github.com/LuoHaowen0/FlowInfer/blob/bb1fc1a913c60a705fc2b5de800892797c144f27/docs/stage03.md)

```bash
python -m pytest -q -ra
python -m benchmarks.stage03 --config configs/stage03.json --dry-run
CUDA_VISIBLE_DEVICES=0 python scripts/run_stage03_gpu.py --config configs/stage03.json --model "$MODEL_DIR" --backend cuda --out runs/stage03-reproduction
python -m benchmarks.analyze_stage03 --input results/stage03/stage03-4090-002/formal --out runs/stage03-recheck
```

前两阶段分别建立了生成停顿和 KV 压力的测量方法。下一阶段将单独验证 B 与 C 联合后是否互相改变竞争条件，再补齐部署和演示。
