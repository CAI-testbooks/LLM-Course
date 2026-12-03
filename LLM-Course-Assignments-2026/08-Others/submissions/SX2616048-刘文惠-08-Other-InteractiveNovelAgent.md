# 基于角色记忆与剧情状态约束的交互式小说模拟系统

学号：SX2616048
姓名：刘文惠
方向：08-Other
项目仓库：[interactive-novel-agent](https://github.com/yuchao1516/interactive-novel-agent)
报告性质：阶段进度报告

## 项目概述与选题理由

本项目研究如何让互动小说 Agent 在多轮剧情中检索旧线索、限制角色可知内容，并使生成结果服从权威剧情状态。团队原型已包含迷雾古堡、星舰危机和江湖秘闻三个原创世界，以及模型接口、角色记忆、剧情状态校验、反馈修正、网页和存档。

## 团队分工与个人贡献

1. 陈煜超（SX2616021，yuchao1516）完成项目原型和基模相关实现。
2. 刘文惠（SX2616048，lwh）负责本阶段小说记忆测试集、检索与生成对照、运行记录和报告整理。
3. 张兴磊（SX2616022）提交 PR #4，为《星舰危机》新增两项移动规则回归测试，覆盖非法跨房间移动和合法相邻移动。PR 目前尚未合并。



## 数据与方法

经授权的小说文本被整理成 35 道问答案例，其中 30 道可答事实回忆题、5 道证据不足拒答题。测试集为 21 条事实记忆建立共享检索库；数据保留来源行定位和哈希，不收录原文段落。

使用项目已有 novel.memory.retrieve 比较字符 n-gram 与固定修订版 BGE。真实生成小样本在不包含游戏世界设定的独立 JSON RAG 提示下比较 M0（无检索）、M2（BGE 向量检索）和 M3（加权检索），每组运行同一批 11 个案例。

## 实验结果

### 检索结果

| 检索向量器                            | Recall@5 |   MRR | 可答样本 |
| ------------------------------------- | -------: | ----: | -------: |
| 字符 n-gram                           |    96.7% | 0.881 |       30 |
| BAAI/bge-small-zh-v1.5，固定 revision |   100.0% | 0.936 |       30 |

该评测集由同一批标注事实和问题构成，规模较小，困难负例有限，结果只说明本批问题能检回对应事实。

### Mock 与真实模型对照

| 方法             | 可答题自动字符串命中 |     可答题逐题语义核对 | 证据不足题拒答 |
| ---------------- | -------------------: | ---------------------: | -------------: |
| 确定性 Mock 回声 |                  3/6 | 不适用（仅复述 Top-1） |            0/5 |
| M0 无检索        |                  0/6 |                    0/6 |            5/5 |
| M2 BGE 向量检索  |                  3/6 |                    6/6 |            5/5 |
| M3 加权检索      |                  3/6 |                    6/6 |            5/5 |

自动字符串指标把“不能正常使用/不能，很快无法使用”“无人区/周围是无人区”“半米/约半米”判为不命中。Mock 只复述检索列表第一项，不具备综合答案和可靠拒答能力；其用途是检查排序干扰。

隔离提示的 qwen-plus 对照共 33 次请求，输入 10,060 Token、输出 659 Token，按记录价格估算 0.009366 元；平台账单尚未核对。另一次 33 请求运行把古堡游戏设定混入小说问答提示，已作为污染诊断单独保留，不纳入上表有效生成结果。当前两批共 66 次云端请求，费用估算 0.048230 元。


## 复现方式

安装基础依赖；使用 BGE 时另安装 requirements-semantic.txt 并获取配置指定的模型 revision。

    .\.venv\Scripts\python.exe scripts/evaluate_novel_memory.py --embedding char --top-k 5
    .\.venv\Scripts\python.exe scripts/evaluate_novel_memory.py --embedding bge --top-k 5
    .\.venv\Scripts\python.exe scripts/evaluate_novel_generation.py --backend mock --embedding bge --limit-per-class 6 --methods M0 M2 M3

真实模型复现需在本地 .env 配置兼容 API。实验参数、来源哈希和原始结果见团队仓库的[验证目录](https://github.com/yuchao1516/interactive-novel-agent/tree/lwh/docs/verification/dragon-lwh-20261202/)和[实验清单](https://github.com/yuchao1516/interactive-novel-agent/blob/lwh/docs/verification/dragon-lwh-20261202/manifest.json)。API 密钥不随项目提交。


