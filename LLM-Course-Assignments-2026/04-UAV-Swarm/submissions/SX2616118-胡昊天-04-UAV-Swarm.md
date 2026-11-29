# 版本1 大模型任务解析与三机协同搜索仿真

SX2616118 胡昊天 · 方向 04 无人机集群

选题为「基于LLM的无人机集群协同区域搜索系统」。

## 本次完成

- 在 AirSim Blocks 中搭建三机分区搜索。每架模拟无人机执行独立的往返路线，支持分时起降、间距暂停、覆盖记录和固定目标模拟发现。
- 接入本地 DeepSeek-R1-Distill-Qwen-1.5B。将任务文本解析为优先区域、可用机编号和约束，由规则生成并校验航点。无效输出、超时或端点不可达时回退规则基线，并提供离线回放样例。
- 在正常通信和固定种子的延迟丢包条件下分别验证规则基线与 R3 优先规划。四次运行均覆盖 24/24 个网格、发现 3/3 个模拟目标，飞行搜索段未出现新增碰撞标志。R3 规划使 Drone3 先起飞，随后三机并行搜索。

每个条件目前运行一次。后续将补充重复实验与展示材料。

## 代码与复现

- [本次提交对应的代码版本](https://github.com/huhaotian00/UAV-Swarm-Search/tree/159c023fbfa3e66b4f2c8ff3ae993aa644b7890a)
- [本地 AirSim 复现说明](https://github.com/huhaotian00/UAV-Swarm-Search/blob/159c023fbfa3e66b4f2c8ff3ae993aa644b7890a/baseline/README.md)
- [实验对照表](https://github.com/huhaotian00/UAV-Swarm-Search/blob/159c023fbfa3e66b4f2c8ff3ae993aa644b7890a/evidence/comparison.csv)
