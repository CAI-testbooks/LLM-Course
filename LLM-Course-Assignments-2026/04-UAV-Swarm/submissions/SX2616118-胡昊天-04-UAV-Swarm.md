# 城市街区搜索与规则协同支援

本次更新加入十栋错位建筑和三根电线杆组成的城市街区。起飞前解析任务并生成三机覆盖航线，飞行中通过机间消息共享搜索进度。先完成任务的无人机可按规则接手剩余网格，交接时检查双方航线的通行格是否互斥。

两组在 AirSim Blocks 使用同一地图、初始计划、速度和通信参数。起飞前意图使用离线样例。各组执行一次，搜索用时按末次搜索位置采样统计。

| 策略 | 覆盖 | 搜索用时（秒） | 全队航程（米） | 交接格 | 搜索阶段碰撞样本 |
|---|---:|---:|---:|---:|---:|
| 无支援 | 86/86 | 490.6 | 157.3 | 0 | 0 |
| 规则支援 | 86/86 | 250.8 | 151.6 | 8 | 0 |

规则组中，Drone3 接手 Drone2 的 8 格。转出机进入交接格 0 次，交接后双方实际访问的网格重叠 0 格。

首轮无支援试跑在覆盖 85 格后触及原仿真步数上限。正式对照提高了步数上限，两组使用相同的上限。表中只列完整飞行。
![规则支援实测截图](https://raw.githubusercontent.com/huhaotian00/UAV-Swarm-Search/01bc22ae03832bb9d44d9f4aa8572e23323c9a71/urban/rule-handoff.jpg)

[版本4代码与对照数据](https://github.com/huhaotian00/UAV-Swarm-Search/tree/01bc22ae03832bb9d44d9f4aa8572e23323c9a71/urban) · [完整演示 MP4](https://github.com/huhaotian00/UAV-Swarm-Search/releases/download/v4/urban-demo.mp4)