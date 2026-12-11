# 固定障碍绕行与双场景复测

本次更新将大模型任务解析、区域划分、三机覆盖航线与固定障碍绕行整合到同一个演示入口。遇到已知固定障碍时，使用 A* 重新连接受阻航段。

在 AirSim Blocks 中，开阔区和固定障碍区各复测三轮，全部通过。开阔区每轮覆盖 **76/76 格**，固定障碍区每轮覆盖 **67/67 格**，搜索期间均未检测到碰撞。

![AirSim Blocks 开阔区与固定障碍区仿真截图](https://raw.githubusercontent.com/huhaotian00/UAV-Swarm-Search/b5f74b134bf0273bdc0d3248bc905a0d13878640/integrated/blocks.png)

[版本三代码与演示包](https://github.com/huhaotian00/UAV-Swarm-Search/tree/b5f74b134bf0273bdc0d3248bc905a0d13878640/integrated)