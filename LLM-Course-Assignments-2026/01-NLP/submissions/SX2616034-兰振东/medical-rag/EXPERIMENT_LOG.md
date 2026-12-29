# 实际实验迭代记录

作者：SX2616034 兰振东。日期：2026-11-29。下列次数是实测实验版本，不能当作 GitHub commit/PR 更新次数。

| 版本 | 实际执行（UTC） | 变更与观察 | 回执 |
|---|---|---|---|
| 数据准备 | 09:20 | 6,000 个训练 QA；23,976 块；官方划分隔离 | data_manifest.json |
| LSA 基线 | 09:31 | 测试候选 Top-1=28.13% | retrieval_lsa/metrics.json |
| 长输入验证 | 09:35 | 实际 33,796 tokens；中间针找回成功 | long_context.json |
| BGE 与开发选参 | 09:43 | BM25 权重最优为 0；BGE 测试 Top-1=79.69% | dev_tuning.json；retrieval_bge_dense/metrics.json |
| 自由生成 | 09:49 | 功能准确率 55%；引用 F1=0 | qa_baseline/metrics.json |
| BGE 调参测试 | 09:51 | Top-1 相同，MRR 未继续提升 | retrieval_bge_tuned/metrics.json |
| 来源选择 v1 | 10:04 | 引用机制可核验，但覆盖率仅 27.5% | qa_optimized/metrics.json |
| 来源选择 v2 | 10:36 | 明确否定结论也可以引用；覆盖率 35% | qa_source_v2/metrics.json |
| 来源选择 v3 | 11:05 | 加入 NONE 选项与非医学示例；准确率 72.5%，引用 F1=0.6778 | qa_source_v3/metrics.json |
| 来源核查 | 本次实际核查 | 基线 3/55 不支持；v3 199 原文片段机械匹配 | 对应 claim_audit_summary.json |
| Web 补充检查 | 本次页面检查 | 保存真实问答、多轮失败/成功、个人用药拒答；修正拒答旁的历史治疗片段展示 | demo/；validation.json |

提示词版本在自建功能集上开发，结果不作为独立盲测。UTC + 8 小时是本机时间。所有 commit 应按真实完成时间创建；后续 Colab/LoRA 更新需附新回执、数据指纹、报告差异和新的真实提交。
