# FlowInfer 第一阶段 · 基线评测

罗皓文 · SX2626027 · 08 其他相关方向 · 个人项目 · 2026-12-23

课程题目为《基于动态请求调度与显存管理的轻量级大语言模型推理引擎设计与实现》。在单张 PPU-ZW810E 上，插入一个 2048-token 长提示后，短请求最大生成间隔的逐轮中位数，从 S 组的 27.64 ms 增至 M 组的 113.37 ms（三轮分别取中位数再汇总）。两组共六轮均通过。公开提交保存了本次代码、实测清单和图表。[独立项目](https://github.com/LuoHaowen0/FlowInfer) · [本次代码与结果版本](https://github.com/LuoHaowen0/FlowInfer/commit/fc570f0f6496b303c14d392c6794b4e565a21651) · [实测清单](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/manifest.json)

## 1. 研究问题

长提示词插入后，同一批短请求相邻输出之间的最长间隔会增加多少？Prefill 处理提示词并建立 KV Cache，decode 利用缓存逐步生成后续 token。所选上游默认优先调度可执行的 prefill，长提示词可能连续占据多个引擎步。实验同时记录短请求的逐 token 输出时刻和长请求的 prefill 区间。

## 2. 项目实现与上游复用

nano-vLLM 提供模型执行、注意力、分块 prefill、默认调度及 KV 块管理。FlowInfer 实现固定种子的输入生成、开放式到达回放、逐 token 观测和按轮分析。回放记录真实的上游序列 ID，通过 `postprocess` 完成 token 数的变化识别输出，同时用引擎返回的整条序列校验输出的归属、长度与 token ID。上游调度与缓存策略保持原样。阶段代码和草稿使用 Codex 辅助，实测由他人提供的现有算力实例代跑，结果在本地复核。[固定上游提交](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8) · [MIT 许可](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/LICENSE) · [PagedAttention 论文](https://arxiv.org/abs/2309.06180)

## 3. 环境与工作负载

| 项目 | 实测值 |
| --- | --- |
| 硬件与精度 | 单张 PPU-ZW810E，96 GiB，BF16 |
| 系统 | Linux x86-64，Python 3.12.3 |
| 兼容栈 | torch 2.13.0+v0.1.0.ppu2.2.0，Triton 3.7.0+v0.1.0.ppu2.2.0，FlashAttention 2.7.4.post1+v0.2.0.ppu2.2.0 |
| 兼容接口读数 | `torch.version.cuda = 13.0`，驱动字段 `1.5.1-1d747a` |
| 引擎参数 | 1,024 token 步级预算，32 并发上限，4,096 有效上下文，2,754 个 KV 块，每块 256 token |
| 模型与输入 | Qwen3-0.6B，种子 42，温度 0.7，压测固定输出 64 token |

| 场景 | 到达偏移 | 数量 | 每条输入 token | 每条输出 token |
| --- | ---: | ---: | ---: | ---: |
| S 和 M 的共同短请求 | 0 ms | 16 | 128 | 64 |
| M 的额外长请求 | 50 ms | 1 | 2,048 | 64 |

种子 42 生成不同前缀的词序列，编码后截取目标长度。两组共用短请求的 ID、输入 token ID、到达偏移和输出上限。上游固定为 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`，模型与 tokenizer 固定为 `c1899de289a04d12100db370d81485cdf75e47ca`。[冻结配置](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/frozen-stage01.json) · [S 输入](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/workload-S.json) · [M 输入](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/workload-M.json) · [Qwen3-0.6B 固定版本](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

## 4. 复现步骤

在相同 PPU 兼容栈、固定依赖及模型文件已就绪的 Linux 单卡环境，从 FlowInfer 根目录运行以下命令。首次预跑覆盖 16/16 条短请求，正式配置沿用 50 ms 插入偏移和 64 token 输出。正式顺序为 S/M、M/S、S/M，每轮使用新的引擎进程与同一预热请求。计时从预热结束后开始。[完整复现说明](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/docs/stage01.md)

```bash
python -m benchmarks.replay --config configs/stage01.json --model "$MODEL_DIR" \
  --smoke --out runs/stage01-smoke
python -m benchmarks.workload --config configs/stage01.json \
  --tokenizer "$MODEL_DIR/tokenizer.json" --out workloads/stage01
python -m benchmarks.replay --config configs/stage01.json --model "$MODEL_DIR" \
  --workloads workloads/stage01 --pilot --out runs/stage01-pilot
python -m benchmarks.analyze --input runs/stage01-pilot
python -m benchmarks.replay --config configs/stage01.json --model "$MODEL_DIR" \
  --workloads workloads/stage01 --out runs/stage01-formal
python -m benchmarks.analyze --input runs/stage01-formal

# 在 Mac 或 Linux 上从归档日志重算
python -m benchmarks.analyze --input results/stage01 --out runs/stage01-recalculated
```

代跑时补齐了回放器中遗漏的 `import json`，修复已纳入本次公开提交。代跑启动器放宽了 NVIDIA 版本断言及复用环境下的全局依赖检查，以使用现有 PPU 栈。六轮实测的 `benchmarks/*.py` 指纹为 `0ce6afbd2e3b106016394d63c06389a1f0b885fca05cc4f4144d3ff015b67da9`，与本次公开提交中的源码一致。[源码指纹与正式轮次](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/manifest.json)

## 5. 实测结果

TTFT 从计划到达计至首个可见 token，ITL 为同一请求的相邻输出间隔。TTFT、ITL 和最大停顿仅统计两组共同短请求。每轮短请求有 16 个 TTFT、1,008 个 ITL 和 16 个最大 ITL 样本。吞吐按整轮计算，S 每轮输出 1,024 token，M 为 1,088 token。

| 轮次 | 完成 | 短请求 TTFT P95 (ms) | 短请求 ITL P95 (ms) | 短请求最大 ITL 中位数 (ms) | 短请求最大 ITL 最大值 (ms) | 整轮吞吐 (token/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01-S | 16/16 | 366.14 | 2.96 | 27.64 | 51.48 | 1,857.33 |
| 01-M | 17/17 | 332.58 | 4.65 | 113.37 | 134.81 | 1,538.43 |
| 02-M | 17/17 | 323.23 | 5.56 | 128.69 | 149.76 | 1,507.11 |
| 02-S | 16/16 | 317.43 | 2.91 | 24.38 | 45.24 | 2,054.72 |
| 03-S | 16/16 | 440.74 | 3.38 | 42.75 | 73.77 | 1,575.84 |
| 03-M | 17/17 | 320.35 | 7.54 | 111.79 | 133.05 | 1,536.48 |

下表为每场景三轮的中位数及最小–最大范围。

| 指标 | S | M |
| --- | ---: | ---: |
| 短请求 TTFT P95 (ms) | 366.14（317.43–440.74） | 323.23（320.35–332.58） |
| 短请求 ITL P95 (ms) | 2.96（2.91–3.38） | 5.56（4.65–7.54） |
| 短请求最大 ITL 中位数 (ms) | 27.64（24.38–42.75） | 113.37（111.79–128.69） |
| 短请求最大 ITL 最大值 (ms) | 51.48（45.24–73.77） | 134.81（133.05–149.76） |
| 整轮输出吞吐 (token/s) | 1,857.33（1,575.84–2,054.72） | 1,536.48（1,507.11–1,538.43） |
| KV 块峰值占用率 | 0.58% | 0.91% |

![图 1 同一轮次编号、同一短请求 ID 的最大生成间隔配对比较](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/analysis/maximum-pauses.png)

图 1。48 个配对的最大生成间隔均增加，配对增量中位数为 85.73 ms，范围 59.28–104.52 ms。同一批次内的多个请求共享输出时刻，图中部分配对线重合。

![图 2 第一轮混合场景的逐 token 时间线与长请求预填充区间](https://raw.githubusercontent.com/LuoHaowen0/FlowInfer/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/analysis/mixed-timeline.png)

图 2。橙色区间是长请求的两个 prefill 步。第一轮分别为 332.61–374.19 ms 和 374.21–419.43 ms。三轮均在 16 条短请求已有首个 token 后、首个 decode 步之前执行长 prefill。48 个混合场景的短请求最大间隔均覆盖对应轮次的这两个 prefill 区间。

六轮完成 99/99 条请求，共输出 6,336 token，失败、超时和未完成均为 0。每轮结束恢复到 2,754 个空闲 KV 块。兼容栈报告峰值已分配显存约 76.48 GiB，峰值保留约 76.58 GiB，包含预分配缓存池。它们与 KV 池内的活跃块占用率分别统计。自然语言冒烟返回了关于键值缓存用途的可读文本。固定双请求批次比较打开和关闭观测时，逐条 token ID 一致。Mac 上 17 项 CPU 测试通过，逐轮表、逐请求表及汇总表从原始记录重算后与回传文件逐字节一致。[正式原始日志](https://github.com/LuoHaowen0/FlowInfer/tree/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/) · [逐轮表](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/analysis/per-run.csv) · [逐请求表](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/analysis/per-request.csv) · [汇总表](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/analysis/summary.csv) · [冒烟记录](https://github.com/LuoHaowen0/FlowInfer/blob/fc570f0f6496b303c14d392c6794b4e565a21651/results/stage01/smoke/smoke-checks.json)

## 6. 结论与局限

本配置下，M 组短请求的最长生成停顿明显增加，整轮吞吐的三轮中位数较 S 低 17.3%。长请求计划在 50 ms 到达，实际入队时为 277.86–289.75 ms。开放式回放在引擎步之间提交到达请求，首个短请求 prefill 步占用了大部分迟滞。观测到的停顿因此位于首个和第二个 token 之间，稳态 decode 中途插入的效果仍待测。

M 多一个请求并增加 2,048 个输入 token，S/M 差异包含额外工作量。S 的三轮 TTFT P95 波动较大，M 的长 prefill 在短请求产生首 token 后才开始，因而使用 ITL 与逐步时间线判断本次生成停顿。结果适用于本次单卡 PPU 兼容栈、工作负载和配置。跨硬件表现、等请求数对照及优化收益待后续实验。

## 7. 下一阶段

保留本阶段 A 组日志，在同一硬件和冻结轨迹上比较 A/B 动态调度，再评估 A/C 动态预留及 A/B/C/D 的联合效果。另设长请求在多步 decode 之后到达的负载，检验稳态生成期间的停顿。
