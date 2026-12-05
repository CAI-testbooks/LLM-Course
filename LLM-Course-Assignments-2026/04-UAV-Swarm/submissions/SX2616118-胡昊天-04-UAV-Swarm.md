# 区域划分与三机覆盖航线规划

本次更新实现了按可搜索网格数分配三机任务区域，并为每架无人机比较逐行和逐列的往返扫掠路线，按航程和转弯次数选取覆盖航线。

在 AirSim Blocks 中，三架无人机分别沿各自航线完成搜索，共覆盖 **76/76 个可搜索网格**。

![三机完成分区覆盖搜索后的 AirSim Blocks 场景](https://raw.githubusercontent.com/huhaotian00/UAV-Swarm-Search/f0d76cb41996a25ea83021a0c587c6159bef0062/coverage/blocks.png)

[版本二代码](https://github.com/huhaotian00/UAV-Swarm-Search/tree/f0d76cb41996a25ea83021a0c587c6159bef0062/coverage)