# 具身智能机器人系统 V0.1 阶段性进度报告

贺俊元 · SZ2615045 · 方向 03 智能体及具身智能 · 2026 年 11 月 24 日

[独立项目仓库及运行说明](https://github.com/Atelas-loyce/Embodied-Robot-HIL)

## 项目目标与架构

项目拟让机器人在 Gazebo 中执行自然语言导航任务。上层 LLM 根据场景观测分解任务，通过 ROS 2 工具发出移动指令，依据反馈决定继续执行还是重新规划。真实 STM32F103RCT6 运行 FreeRTOS，经串口与主机交换控制量和反馈量。本阶段先验证微控制器任务调度和板到主机的数据通路。

## 当前成果

| 环节 | 进展与依据 |
| --- | --- |
| 固件与调度 | 已完成 CubeMX 外设和 FreeRTOS 配置。MotorTask 和 SensorTask 各维护一个软件计数器，循环延时为 10 和 100 tick。StartCommunicationTask 经 USART1 发送两个计数值后延时 500 tick。内核时基为 1 kHz。 |
| 上板与接收 | 已使用 Fire-Debugger、OpenOCD 烧录并在线调试真实 STM32。Python 脚本通过 pyserial 以 115200、8N1 逐行接收文本并显示主机时间戳。作者此前板上观察的计数频率约为 100 Hz 和 10 Hz，上报频率约为 2 Hz。 |
| 反向链路 | 已配置 USART1 中断优先级 5、128 个单字节元素的 RxByteQueue 和 UartRxTask。接收完成回调包含入队、重挂单字节接收及失败计数。首次启动接收、任务出队、命令解析和应答仍待开发。 |

以上计数用于观察任务调度。本阶段尚未接入电机速度反馈、传感器采样、PID、Gazebo 或 LLM。频率为板上观察的近似值，本次提交未附原始采样日志。

## 后续开发与评估

1. 在调度启动后使能首次中断接收，实现命令解析、应答和超时处理；用主机记录正常帧、错误帧和丢包情形。
2. 接入速度目标与反馈，实现 PID；建立 ROS 2 串口桥和 Gazebo 运动模型，采集目标与反馈随时间变化的轨迹。
3. 利用仿真生成带指令、观测、工具动作和结果的导航轨迹，接入多模态感知、LLM 多步规划与失败恢复。
4. 在固定场景和未见场景分别统计任务成功数与总数，按完成任务的实际步骤与参考步骤比较效率，记录失败原因。模拟器 Demo 视频与成功率表将在具备可执行任务后提交。

阶段自评集中在过程迭代和底层工程复现。Agent 技术深度与任务表现留待闭环实验评估。

## V0.2 阶段更新（2026 年 12 月 6 日）

本阶段完成 ROS 2 导航底座和真实 STM32 双轮硬件在环闭环。运行环境为 WSL2 Ubuntu 24.04、ROS 2 Jazzy 和 Gazebo Sim。V0.2 源码已在原项目仓库发布。相比 V0.1，累计变更包括固件与主机双向通信、底盘仿真和运动学校准、AMCL、Nav2、巡检、单轮 HIL、双轮台架、双轮 Gazebo HIL 与独立撤力保护。

- [V0.2 完整项目源码](https://github.com/Atelas-loyce/Embodied-Robot-HIL/tree/75183e9)
- [V0.1 到 V0.2 的全部差异](https://github.com/Atelas-loyce/Embodied-Robot-HIL/compare/2016d43...75183e9)
- [复现说明、验收报告和测量数据](https://github.com/Atelas-loyce/Embodied-Robot-HIL/tree/75183e9/ros2_ws/docs)

| 环节 | 本阶段结果 |
| --- | --- |
| 自主导航 | 校准差速底盘，使用已有地图和 AMCL 定位。Gazebo 中一次 Nav2 端到端测试实际移动约 0.646 m，距目标约 0.146 m，动作返回 SUCCEEDED。 |
| 巡检接口 | 实现基于 YAML 和 NavigateToPose 的巡检任务管理，可启动、取消并发布任务状态。 |
| 双轮 HIL | Gazebo 分别反馈两轮实测角速度，经 COM5 送给真实 STM32F103RCT6；两路 PI 分别返回 PWM，上位机用独立电气模型计算左右转矩，由 Gazebo 计算运动。 |
| 低速验收 | 双轮正转直行 8.13 cm，反转直行 7.83 cm，差速弧线和逆时针转向方向正确。原地转向约 0.496 rad，中心平移约 3.2 mm。零速阶段末两轮均低于 0.006 rad/s。 |
| 安全与可复现性 | 独立墙钟看门狗在桥进程被强杀后约 100 ms 内将两轮转矩清零。暂停后恢复需新鲜反馈和新目标。三个 ROS 2 包构建成功，34 项自动化测试通过，纯软件仿真、单轮 HIL 及独立双轮串口台架完成回归。 |

这次更新的重点是验证实际控制链和故障撤力，并为后续智能体提供可验证的执行接口。纯软件导航与双轮 HIL 已分别运行，二者尚未完成联调。自然语言任务分解、LLM 工具调用、失败恢复、跨场景任务成功率和最终 Demo 仍待完成，因此本次提交为第二次阶段进度。


---

## V0.3 阶段进展 · LeKiwi 自主移动抓取与回收

贺俊元 · SZ2615045 · 03-Agent-Embodied
原题《基于大语言模型与软硬件联合仿真的具身智能机器人系统设计与实现》

[独立仓库](https://github.com/Atelas-loyce/Embodied-Robot-HIL) · [V0.3 代码快照](https://github.com/Atelas-loyce/Embodied-Robot-HIL/tree/8900eccee5c608872e58d56d08a6e03cfdd17921) · [运行说明](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/README.md)

### 从轮速闭环到任务闭环

[V0.1](https://github.com/Atelas-loyce/Embodied-Robot-HIL/tree/2016d43) 打通 STM32 实时任务与遥测，[V0.2](https://github.com/Atelas-loyce/Embodied-Robot-HIL/tree/75183e9) 让真实控制板参与 Gazebo 双轮底盘的速度闭环。本阶段换用三轮全向 LeKiwi 和 MuJoCo，关注一个可以直接验收的问题。让机器人“回收两个黄色方块，优先最近的”，它能否在第一次投放后根据新位置重新选择目标，并在满足数量要求时停止？

[演示视频](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/compact.mp4) · [同次决策日志](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/demo.txt) · [三房间五轮数据](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/baseline/summary.csv)

![固定近距 SIL 实验，机器人夹持第一件物体返航](https://raw.githubusercontent.com/Atelas-loyce/Embodied-Robot-HIL/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/carry.png)

视频用本次仿真采样的关节与物体位姿离线渲染。近距场景固定，图中为返航阶段。另用三房间实验评估长距离导航与回收。

### 系统如何分工

```mermaid
flowchart TD
  U["中文任务和语义记忆"] --> Q["本地 Ollama / Qwen2.5-VL 3B"]
  Q --> C["候选目标、数量和技能校验"]
  C --> T["任务执行器"]
  R["规则调度"] --> T
  T --> N["WSL2 · ROS 2 Jazzy · 前沿探索与 Nav2"]
  T --> P["视觉复核、精细对准和 PPO"]
  N -->|TCP| B["底盘 SIL 或 STM32 HIL"]
  P --> B
  B --> S["Windows · MuJoCo"]
  P -->|关节与夹爪| S
  S -->|扫描、里程计与 TF| M["SLAM Toolbox"]
  M --> N
  S --> V["RGB-D、OpenCV 与目标跟踪"]
  V --> U
  V --> T
  T -->|执行结果| Q
```

**导航与感知。** Windows 通过 TCP 向 WSL2 提供 360° 二维扫描和里程计。SLAM Toolbox 建图后，探索器从已知空地和未知区的交界选取候选点。Nav2 全局规划使用 0.31 m 半径，局部避障使用含机械臂的八边形轮廓，旋转检查半径 0.43 m。轮廓仍是平面近似。

OpenCV 按 HSV 提取黄块和绿垫，用深度和相机位姿反投影到 odom，融合多次观测，导航时通过 TF 转到 map。记忆保存目标位置和状态，允许机器人离开后再回来复核。重复建轨可能让同一物体出现多个候选编号。

**抓取与合成数据。** 自研 PyTorch 框架在多个 MuJoCo 进程采样，RolloutBuffer 保存轨迹，用 GAE 估计优势，通过 PPO Clip 更新 Actor-Critic。策略从 29 维车体相对观测输出 9 维动作，包括底盘三轴速度、五个机械臂关节及夹爪。训练采样与评测轨迹分开。公开的五轮轨迹为降采样评测数据，保留阶段切换，无法替代完整训练集。

**执行与恢复。** `--explore` 用于探索，`--collect` 支持边探边收，`--survey-collect` 先调查再回收。执行器接近目标、停车复核、对准、抓取、后退、返航、放置并验证结果。复核失败可返回搜索。夹持和落点判定依赖 MuJoCo 反馈。

**控制与硬件。** 默认 SIL 在主机运行三轮 PID。HIL 接口经 115200 8N1 串口将目标及反馈轮速发往 STM32F103RCT6，由 FreeRTOS 下的控制任务计算输出。保留三轮固件模块，需要集成至板端工程。当前 Agent 仅支持 SIL，完整三轮 HIL 回收和实体机器人尚未验收。

### 语言模型实际做了哪些决策

本地 Ollama 运行 qwen2.5vl:3b。Agent V1 接收任务文本、结构化候选和执行反馈，程序校验技能、目标编号及数量，异常时可回退。模型没有直接读取相机像素或生成电机指令。最近按机器人与目标的平面距离定义，未考虑绕墙代价或到回收区的距离。

本次近距运行中，首次选择时三个候选约距机器人 0.456、0.538、0.834 m。模型选择目标 1，投放后剩余候选约为 0.235、0.509 m，随后选择目标 2。两次选择均有模型返回记录。程序也约束优先级，单次结果无法单独衡量模型贡献。对照[历史双件日志](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/agent-two.txt)，相同指令的先调查标志出现差异，说明任务解析仍有波动。

### 实验结果与失败分析

| 测试 | 结果 | 证据与适用范围 |
|---|---|---|
| 近距 Agent SIL | 2/2，单次完成指定数量 | [本次记录](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/demo.txt)，固定近距布局 |
| 三房间历史 SIL，seed 42 | 发现 3 件，接近 4 次，复核失败 1 次后恢复，抓取 3 次，DONE verified=3/3 | [事件日志](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/seed42-sil.txt)，历史说明约 6 分 17 秒，日志本身不足以精确计时 |
| 独立底盘仿真 | fine 前进目标 0.25 m/s，实测 0.24674 m/s，误差约 1.30% | [八工况数据](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/chassis.csv) |
| 早期独立视觉抓取 | 17/18，约 94.4%，平均举高约 10 cm | 项目历史记录，缺逐次原始记录，未独立复核 |
| 早期 STM32 台架 | RTT 约 7.74 ms | 历史记录，缺原始采样，本轮未复测 |

下表来自另一批[规则调度基线](https://github.com/Atelas-loyce/Embodied-Robot-HIL/blob/8900eccee5c608872e58d56d08a6e03cfdd17921/lekiwi/docs/evidence/baseline/summary.csv)。固定三房间结构，随机摆放三个黄块及回收区，墙钟预算 600 秒。各轮源码提交和工作区存在差异，保留对应元数据。这组结果用于定位工程瓶颈，不能当作同一提交的严格对照。

| 种子 | 墙钟秒 | 仿真秒 | 已核验回收 | 现象 |
|---|---:|---:|---:|---|
| 42 | 304.6 | 281.1 | 3/3 | 完成，与上方历史日志分属两次运行 |
| 43 | 458.2 | 410.2 | 3/3 | 发生滑落，共举起 4 次 |
| 44 | 490.1 | 434.3 | 3/3 | 接近阶段耗时 311.1 秒 |
| 45 | 600.0 | 542.3 | 1/3 | 超时，记录到 6 条目标轨迹 |
| 46 | 600.0 | 528.7 | 2/3 | 超时，返航耗时 281.3 秒 |

五轮有三轮全部完成（60%），共回收 12/15 件（80%），完成轮平均墙钟 417.6 秒。举起后仍可能滑落或在返航时超时。单轮 3/3 和独立抓取 17/18 都不能代表全系统成功率，也未验证新地图泛化。

### 阶段自评与下一步

已验证受限中文任务的工具选择、执行反馈与连续投放。长程任务仍以规则调度为主。下一阶段计划固定代码和种子对比规则与 Agent，统计任务完成率、耗时、回退次数及重复轨迹，加入多轮指令修订和动态失败重规划，再进行三轮 HIL 整体验证。ACT、VLA 和真机部署均未完成。

本阶段使用 AI 编程助手辅助代码开发、排障、实验整理和文字起草。结论以所列实验范围和证据为限。
