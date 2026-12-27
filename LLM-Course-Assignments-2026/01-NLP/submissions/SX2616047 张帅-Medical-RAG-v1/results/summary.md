# 全版本实验结果汇总（V0–V3）

## 1. 主基准对比（30 条领域内 + 20 条 OOD）

| 版本 | 模型后端 | 领域回答率 | 字符 F1 | 引用 F1 | OOD 拒答率 | OOD 前置拦截率 | 幻觉率 | 平均延迟 | 平均总 Token |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0-baseline` | DeepSeek-Chat | 80.00% | `0.1902` | `0.9633` | 100.0% | — | 0.0% | 1569.38 ms | 1119.6 |
| `v1-core` | DeepSeek-Chat | 73.33% | `0.2199` | `0.9367` | 100.0% | 75.0% | 0.0% | 1342.16 ms | 1000.8 |
| `v2-retrieval` | DeepSeek-Chat | 76.67% | `0.2228` | `0.9689` | 100.0% | 95.0% | 0.0% | 1493.53 ms | 945.1 |
| `v3-qwen3-base` | Qwen3-4B (MLX) | 96.67% | `0.2153` | `0.9356` | 100.0% | 95.0% | 0.0% | 6058.51 ms | 1211.1 |
| `v3-lora` | Qwen3-4B + LoRA | 96.67% | `0.2686` | `0.9233` | 100.0% | 95.0% | 0.0% | 3725.18 ms | 1078.6 |

## 2. 专项实验关键结论

- **>32k 长上下文压测（V1）**：离线构造 `36,531` tokens 与超限 `63,455` tokens 截断保护全部通过；线上真实发送 `35,517` prompt tokens（总 `35,588` tokens），准确命中深层隐藏药物禁忌并给出有效引用，延迟 `1401.12 ms`。
- **Embedding 三路对比（V2）**：`local/bge-base-zh-v1.5` 域内/OOD 区分度 Margin 达 `0.3048`，优于 `bge-small-zh-v1.5`（`0.2332`）与云端 `dashscope-text-embedding-v3`（`0.2140`），且本地单次查询仅 `10.94 ms`。
- **本地 4B LoRA 微调（V3）**：基于真实 V2 混合检索 + DeepSeek 多证据蒸馏数据（`n=252`，零泄漏），经 8 层 Gentle LoRA（`lr=1.5e-5`，80 steps）微调后，字符 F1 较未微调基座从 `0.2153` 提升至 `0.2686`（`+24.8%`），同时平均延迟从 `6058.51 ms` 降至 `3725.18 ms`（提速 `38.5%`）。

## 3. 可视化图表清单

- `results/charts/version_evolution.png`
- `results/charts/latency_and_tokens.png`
- `results/charts/embedding_and_multiturn.png`
- `results/charts/lora_training_curve.png`
