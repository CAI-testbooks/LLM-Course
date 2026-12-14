# 方向 02 · 多模态视觉语言助手 —— 第 3 周进度：指令微调与 LoRA 秩消融

| 项目 | 内容 |
|---|---|
| 提交方式 | 小组共同完成，每周提交一份独立进度文档 |
| 小组成员 | 黄帅、程学凯、谭益豪 |
| 每人贡献 | 黄帅：LoRA 策略与算力；程学凯：训练清单与记录；谭益豪：LoRA 注入与 adapter 保存重载 |
| 提交人 | SX2616088 程学凯 |
| 周次 | 第 3 周（阶段一 · 模型选择与微调） |
| 小组代码仓库 | https://github.com/Yun-hshs/sglang-vlm-budget |
| 固定版本 | https://github.com/Yun-hshs/sglang-vlm-budget/tree/phase1-v1.0.0 |

> 本周在 W1 的固定训练集上完成小规模 LoRA 微调，先用冒烟样本验证 adapter 可保存 / 重载 / 生成，再跑 rank 8 与 rank 16 两组正式训练。两组配置除秩外完全相同，验证选点与正式测试分别放在 W4。

---

## 1. 微调方案

- **冻结范围**：视觉编码器、视觉投影层与基座权重全部冻结；只训练语言注意力 q/k/v/o 投影上的 LoRA 参数。
- **损失掩码**：用聊天模板构建样本，屏蔽用户问题与视觉 token 的损失，只监督助手答案与回合结尾。
- **训练数据**：128 条 Human + 128 条 Augmented，共 256 条；两组共用同一批样本、同一顺序。
- **图像预算**：训练图像预算 200,704 像素。

## 2. 训练配置（两组完全一致的部分）

| 参数 | 取值 |
|---|---|
| 随机种子 | 42 |
| 优化器 | AdamW |
| 学习率 | 1e-4 |
| 最大梯度范数 | 1.0 |
| batch | 每步一条样本 |
| epoch | 1 |
| 精度 | BF16 基座 |
| checkpoint | 第 128 步、第 256 步各保存一次 |
| `alpha / rank` | 固定为 2 |

## 3. 每人贡献

| 成员 | 本周实际完成的工作 | 对应仓库证据 |
|---|---|---|
| 黄帅 | 确定 LoRA 目标层为语言注意力 q/k/v/o、alpha/rank 固定为 2 的冻结策略；提供训练算力 | `configs/ablation.json`、`configs/lora-smoke.json` |
| 程学凯 | 固定 256 条训练清单，核对逐题输出，整理两组训练参数、用时与显存记录 | `reports/ablation/train-rank-8.json`、`train-rank-16.json`、`reports/lora-smoke/` |
| 谭益豪 | 实现 LoRA 注入与 adapter 保存、重载，完成冒烟逐题对比 | `vl_assistant/train_lora.py`、`vl_assistant/adapter.py`、`scripts/run_lora_smoke.sh` |

## 4. 两组消融配置与训练开销

| 配置 | LoRA rank | Alpha | 可训练参数 | 训练与保存用时 | PyTorch 峰值分配 |
|---|---:|---:|---:|---:|---:|
| LoRA-8 | 8 | 16 | 5,046,272 | 177.87 秒 | 16,681 MiB |
| LoRA-16 | 16 | 32 | 10,092,544 | 181.86 秒 | 16,739 MiB |

用时不含基座加载。两组峰值显存接近，rank 16 的可训练参数约为 rank 8 的两倍。

## 5. 冒烟验证（正式训练前）

- 用少量样本先训练并保存 adapter，再重载生成，确认 adapter 可加载、输出可复现；
- 冒烟阶段逐题对比基座与 LoRA 输出，确认损失掩码只监督助手答案；
- 记录：`reports/lora-smoke/base-summary.json`、`lora-summary.json`、`comparison-summary.json`、`train-steps.jsonl`、`train-summary.json`。

## 6. 本周问题与处理

| 问题 | 处理方式 |
|---|---|
| 显存可能不足 | 先冻结视觉侧、只训练语言侧 adapter；BF16 下 batch 为 1，必要时再降图像预算，不中途换量化方式 |
| 两组不可比风险 | 固定同一训练集、同一顺序、同一种子、同一 alpha/rank 比例，只有秩不同 |
| checkpoint 选择可能过拟合验证集 | 预置规则：按验证集总正确数选点，同分取较早 checkpoint，选点在测试启动前锁定并附权重哈希 |

