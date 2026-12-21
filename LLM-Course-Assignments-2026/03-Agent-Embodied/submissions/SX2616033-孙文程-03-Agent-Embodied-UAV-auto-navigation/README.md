# 基于 AirSim 的无人机自主导航

**GitHub 仓库** · [bingbang123/Agent-Embodied-UAV-auto-navigation](https://github.com/bingbang123/Agent-Embodied-UAV-auto-navigation)

本项目在 AirSim 中研究无人机如何根据自然语言指令和机载传感器观测完成点到点导航。实验分为三步，先用强化学习策略 SAC 采集飞行示范，再通过行为克隆训练视觉语言动作模型（VLA），最后让模型在测试航线上独立飞行，评估导航表现。

![AirSim 日本街道仿真场景](picture/aerovla_japanese_street.png)

## 快速开始

在已安装 Python 和 NumPy 的环境中，克隆仓库并查看命令行入口。

```bash
git clone https://github.com/bingbang123/Agent-Embodied-UAV-auto-navigation.git
cd Agent-Embodied-UAV-auto-navigation
python -m vla_nav --help
```

### 1. 准备场景与任务

仓库未附带场景注册表、任务清单和 SAC 权重。运行下方示例前，请准备与本地 AirSim 环境匹配的场景资源，安装仿真客户端、PyTorch 等运行依赖，并在 [机器配置文件](airsim_rl/settings_folder/machine_dependent_settings.py) 中将 `aerovla_registry` 改为本机的 `registry.json` 路径。

在项目根目录创建 UTF-8 编码的 `tasks.json`。下面展示一条任务的格式，需将场景名、航线名和指令替换为实际内容，并为完整实验分别准备 `train`、`val` 和 `test` 任务。

```json
[
  {
    "id": "train_001",
    "scene": "your_scene",
    "route": "your_route",
    "instruction": "沿街道向前飞，在路口的红色建筑前停下。",
    "split": "train",
    "yaw_rad": 0.0
  }
]
```

也可以用 `start` 和 `goal` 两个三维坐标数组替换 `route`，并用 `yaw_rad` 指定初始航向（弧度）。坐标采用 AirSim NED 坐标系，Z 轴向下为正。同一场景中，起终点相同或互换的航线必须放在同一数据划分中。

先离线检查场景、航线和数据划分。

```bash
python -m vla_nav check-tasks --tasks tasks.json
```

### 2. 采集示范并训练模型

将示例中的 `weights/sac.pt` 替换为本地可信的 SAC 权重路径。每次实验请为 `--out` 指定新目录。默认设备为 `cuda:0`。

```bash
python -m vla_nav collect --tasks tasks.json --teacher weights/sac.pt --out runs/demo
python -m vla_nav train --dataset runs/demo --out runs/vla
```

训练默认使用 RGB、深度图和激光雷达观测，采用门控融合。训练目录中的 `metrics.json` 记录验证指标，`best.pt` 和 `last.pt` 分别保存验证表现最佳和最后一轮的模型。

### 3. 闭环评估

在相同测试任务上分别运行 VLA 和 SAC，比较两种策略的飞行表现。

```bash
python -m vla_nav evaluate --tasks tasks.json --model runs/vla/best.pt --split test --out runs/test_vla
python -m vla_nav evaluate --tasks tasks.json --teacher weights/sac.pt --split test --out runs/test_sac
```

查看各输出目录中的 `summary.json` 获取汇总指标，或通过 `rollouts.jsonl` 检查单次飞行记录。评估 VLA 时，可以追加 `--language blank` 清空指令，或追加 `--drop-modalities lidar` 屏蔽激光雷达，用于分析各输入对导航的影响。

## 代码索引

| 目录 | 主要内容 |
| --- | --- |
| [vla_nav](vla_nav/) | 命令行入口、任务校验、传感器同步与策略模型 |
| [airsim_rl](airsim_rl/) | AirSim 环境封装、场景配置与强化学习算法 |
| [collection](collection/) | SAC 示范轨迹采集 |
| [training](training/) | 数据集加载、行为克隆训练与验证 |
| [evaluation](evaluation/) | 闭环评估与逐回合结果记录 |

## 致谢

本项目基于 [jzstudent 的无人机强化学习导航与目标跟踪项目](https://github.com/jzstudent/UAV-auto-navigation-and-object-tracking-based-on-RL) 开发，使用 [Microsoft AirSim](https://github.com/microsoft/AirSim) 进行仿真。
