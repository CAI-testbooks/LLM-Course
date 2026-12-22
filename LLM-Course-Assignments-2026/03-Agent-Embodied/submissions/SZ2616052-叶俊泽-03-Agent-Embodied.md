# ScanHarness：面向自主三维扫描与具身计量的智能体系统

> **方向 03：智能体及具身智能综合大作业** · **学号**：`SZ2616052` · **姓名**：叶俊泽

| 项目入口 | 链接与说明 |
| :--- | :--- |
| **独立公开代码仓库** | [MasterToycode/ScanHarness (`main`)](https://github.com/MasterToycode/ScanHarness/tree/main) |
| **最新研究预览 Release** | [v0.2.0-preview — H-v3 Research Preview](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.2.0-preview) |
| **历史基线 Release（含公开源码与测试）** | [v0.1.0 — Public Baseline & Real-Physics Demo](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0) |
| **最新 1080p 演示视频（直链下载）** | [ScanHarness_H-v3_demo_2026-12-17.mp4 (21.8 MB)](https://github.com/MasterToycode/ScanHarness/releases/download/v0.2.0-preview/ScanHarness_H-v3_demo_2026-12-17.mp4) |
| **基线 1080p 演示视频（NASA X-57）** | [demo_m5_floor_fix_tsdf.mp4 (14.3 MB)](https://github.com/MasterToycode/ScanHarness/releases/download/v0.1.0/demo_m5_floor_fix_tsdf.mp4) |
| **公开项目说明与演示边界** | [README.md](https://github.com/MasterToycode/ScanHarness/blob/main/README.md) · [docs/demo/README.md](https://github.com/MasterToycode/ScanHarness/blob/main/docs/demo/README.md) |

> **开源与论文边界说明**：本课程仓库仅提交报告、可视化图表与公开入口，完整基线代码与版本历史保存在独立仓库 [MasterToycode/ScanHarness](https://github.com/MasterToycode/ScanHarness)。由于相关论文尚未发表、实验仍在推进，最新核心研究模块（内部提示词、评分权重、候选生成细节及原始运行清单）暂未公开；公开仓库中保留了完整的 `v0.1.0` 基线实现与可运行测试，供课程核验工程工作量与系统架构。

---

## 1. 项目摘要

**ScanHarness** 是一个面向复杂三维物体自主扫描与精密计量的具身智能体系统（Embodied Agent），在 **NVIDIA Isaac Sim** 高保真物理仿真中构建**感知 → 空间记忆 → 多步规划 → 可行性与安全检验 → 表面重建 → 离线独立审计**闭环。

项目沿两条具身形态路线完成迭代与验证：

1. **大尺度移动扫描基线（`v0.1.0`）**：Nova Carter 移动底盘 + UR10e 机械臂，扫描全尺寸 `2.71 m` 翼展 NASA X-57 Maxwell 飞机模型，完成四臂双因素消融实验，相对 Direct VLM 取得 **+71.0 pp** 在线体素召回提升（4/4 象限覆盖、0 GT 穿透）。
2. **固定工位精密计量预览（`H-v3` / `v0.2.0-preview`）**：固定底座 UR10e + 单轴转台，扫描复杂工业减速器壳体，将在线观察与精细补扫、转台避碰和 1 mm 稠密 TSDF 重建打通，达到 **93.57% Full-GT R@2cm**、**74.09% R@1mm**、**99.46% 点云精度@1mm**、**0.148 mm 中位反向误差** 和 **0/0 离散穿透事件**。

### 核心成果速览（`H-v3` 固定工位精测站）

| 决策步数 | 有效采集帧 | 最终 TSDF 点数 | Full-GT R@2cm | Full-GT R@1mm | 精度 P@1mm | 中位反向误差 | Chamfer L1 | 离散穿透审计 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **175** | **147** | **2,413,220** | **93.57%** | **74.09%** | **99.46%** | **0.148 mm** | **2.735 mm** | **0 外 / 0 自** |

---

## 2. 对照课程大作业要求的完成情况

| 课程考核维度 | 本项目对应实现与可核验证据 |
| :--- | :--- |
| **数据准备** | 使用高保真仿真合成多视角 RGB-D 观测轨迹，测试资产覆盖开源 **NASA X-57 Maxwell**（`2.10 × 2.71 × 0.76 m`）与复杂工业减速器壳体；GT 网格仅用于离线评估（`seed=0` 均匀采样），严禁回流在线规划。 |
| **模型选择** | 采用 **VLM + 结构化工具/动作契约（Harness）** 范式，而非无约束直接生成底层关节或位姿指令；与纯规则几何贪心（0-VLM）及直接 VLM 控制（Direct GPT）进行了同条件消融对比。 |
| **核心功能** | 具备**多步长程规划**（175 步自主决策）、**工具化执行与可行性筛查**（机器人/转台运动学与碰撞边界检查）、**主动补扫与错误恢复**（识别弱证据区域后定向回访、运动不可达时受限回退与重选）。 |
| **迭代优化** | 引入三维空间状态与观测质量记忆；从 `v0.1.0` 移动底盘扫描演进到固定 UR10e + 单轴转台精测站；迭代 `H-旧` → `H-v3` 将 `R@1mm` 从 `70.08%` 提升至 **`74.09%`**（**+4.01 pp**）、Chamfer L1 降至 **`2.735 mm`**。 |
| **仿真部署与视频** | 在 Isaac Sim 6.2 中完整运行并录制 1080p 真实物理回放视频，同步叠加 1 mm TSDF 逐帧生长过程与 HUD 指标（见第 4 节动图与 Release 直链）。 |
| **多维评估** | 评估维度覆盖**任务完整性**（`R@2cm / R@1mm / R@0.5mm`）、**表面精度**（`P@1mm / bwd p50 / Chamfer L1`）、**步骤与时间效率**（同 7200 s 预算切片与收敛曲线）、**物理安全性**（离散外/自穿透审计）与**跨物体泛化**（飞机模型 + 工业壳体）。 |

---

## 3. 系统架构与方法演进

下图展示仓库 `v0.1.0` 公开基线的闭环系统架构（对应 `MasterToycode/ScanHarness` 中已公开的模块边界与离线审计隔离机制）：

![ScanHarness v0.1.0 公开基线闭环架构图](assets/v01_architecture.jpg)

### 关键设计原则

1. **规划与执行解耦**：上层智能体基于空间覆盖与观测质量状态在合法候选动作中决策，禁止直接输出无约束电机或自由空间位姿命令；底层运动学、转台协同与安全约束在执行前独立检验。
2. **粗到细主动补扫**：先建立全局轮廓覆盖，再针对高曲率、凹槽、边缘等几何证据不足的区域定向回访与精细补扫。
3. **离线评估严格隔离**：真值网格（GT）与穿透审计模块仅作只写离线评价，避免在线“偷看真值”导致虚高指标。
4. **从移动扫描到固定精测站**：固定 UR10e 底座配合单轴转台消除了移动底盘定位漂移对毫米级计量的干扰，形成可重复的标定边界。

| 演进阶段 | 具身形态 | 测试对象 | 重建粒度 | 核心里程碑 |
| :--- | :--- | :--- | :--- | :--- |
| **`v0.1.0` 基线** | Carter 移动底盘 + UR10e | NASA X-57 Maxwell（2.71 m） | 5 mm 稀疏 TSDF | 4/4 象限覆盖，相对 Direct VLM **+71.0 pp**，2,057 单元测试通过 |
| **`H-v3` 预览（`v0.2.0-preview`）** | 固定 UR10e + 单轴转台 | 工业减速器壳体 | 1 mm 稠密 TSDF | 147 帧 / 241.3 万点，**R@1mm 74.09%**，**P@1mm 99.46%**，**0/0 离散穿透** |

---

## 4. 演示视频与动画预览

> **完整 1080p 视频直链**：[点击下载 ScanHarness_H-v3_demo_2026-12-17.mp4 (21.8 MB)](https://github.com/MasterToycode/ScanHarness/releases/download/v0.2.0-preview/ScanHarness_H-v3_demo_2026-12-17.mp4)

![H-v3 ScanHarness 自主三维扫描动态预览](https://raw.githubusercontent.com/MasterToycode/ScanHarness/main/docs/demo/images/h_v3_demo_preview.gif)

*动图由 1080p 真实仿真回放浓缩生成（覆盖第 0/147 帧至第 147/147 帧完整扫描周期）。左侧为 Isaac Sim 6.2 固定 UR10e + 单轴转台运动回放，右侧为四视角同步生长的 1 mm TSDF 重建结果。*

![H-v3 演示关键帧截图](assets/ScanHarness_H-v3_demo_preview.jpg)

*说明：视频为仿真回放，用于展示闭环扫描、精细补扫、转台避碰及表面逐步生长过程；它不是真机录像，也不构成独立计量认证或连续碰撞安全证明。*

---

## 5. 定量实验与消融对比

### 5.1 固定工位精测站（`H-v3`）多方法对照消融

同一工业减速器壳体、同一 1 mm TSDF 重建管线、同一 300,000 点均匀 Full-GT 离线评价（`seed=0`）：

| 方法 / 条件 | 有效帧 | Full-GT R@2cm | Full-GT R@1mm | Full-GT R@0.5mm | Chamfer L1 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `D-7200s`（Direct GPT，无 Harness） | 164 | 37.08% | 22.71% | 13.83% | 29.593 mm | 帧数最多但约 60 帧后停滞 |
| `H-Greedy@83`（纯几何贪心切片） | 83 | 87.50% | 64.93% | 40.93% | 4.200 mm | 同帧数离线切片（非独立长跑） |
| `H-Greedy@7200`（纯几何贪心，0-VLM） | 107 | 89.01% | 67.86% | 43.13% | 3.780 mm | 6180 s 无可行视角早停 |
| `H-旧`（上一版 `H-14400s`） | 123 | 93.33% | 70.08% | 44.17% | 2.859 mm | 迭代前基线 |
| **`H-v3`（当前最优，`analytic selfsafe`）** | **147** | **93.57%** | **74.09%** | **47.52%** | **2.735 mm** | **`STOP_SATURATED`，0 外 / 0 自穿透** |

> 相比纯几何贪心终局 `H-Greedy@7200`，`H-v3` 突破其早停上限，取得 **`R@2cm +4.56 pp`**、**`R@1mm +6.23 pp`**、**`R@0.5mm +4.39 pp`**、**`Chamfer L1 -1.045 mm`**；相比上一版 `H-旧`，`R@1mm` 提升 **`+4.01 pp`**。

![H-v3 与多基线 Full-GT 召回与 Chamfer L1 对比](assets/h_v3_ablation_comparison.jpg)

![三方法准确率随有效帧数收敛曲线](assets/h_v3_convergence_curves.jpg)

*收敛曲线解读*：在 7200 s 同预算时刻，`H-v3` 已采集 80 帧（`R@2cm 84.62%` / `R@1mm 57.10%`）且仍处于持续攀升阶段；`H-Greedy` 在 107 帧早停触顶；`Direct GPT` 虽拍摄 164 帧却自第 60 帧后完全停滞，表明仅靠堆叠采样帧数或直接提示大模型无法替代结构化 Harness 约束。

### 5.2 跨物体与跨构型泛化基线（公开 `v0.1.0` Release）

为验证方法并非针对单一工业件调参，下表引用独立仓库 [`v0.1.0` Release](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0) 中已公开的 **NASA X-57 Maxwell（2.71 m 翼展、移动底座 Carter + UR10e）** 基准结果：

| 方案（`v0.1.0` 公开基线） | 在线体素 R@2cm | 5 mm TSDF R@2cm | 关键指标与安全性 |
| :--- | :---: | :---: | :--- |
| `H·GPT-6Astra`（`n=2`, `lift=0.45 m`） | **89.20% ± 3.50%** | **86.30% ± 5.33%** | 4/4 象限，0 GT 穿透（较 Direct VLM **+71.0 pp**） |
| `H·DeepSeek`（`lift=0.45 m`） | — | **92.10%** | 53 帧自主 `STOP_NO_PROGRESS`，F@2cm 95.36%，Chamfer 5.32 mm，20,780 tick 0 穿透 |
| `H·GPT-6Astra`（`lift=0.65 m`） | **92.42%** | — | 32 帧自主停机，底面 `-Z` 召回提升 **+14.0 pp** 至 92.22%（体素）/ 89.05%（TSDF） |

---

## 6. 三维点云重建与误差可视化

### 6.1 三种方法 3D 点云重建效果对比

![Direct GPT vs H-Greedy vs H-v3 点云对比](assets/h_v3_pointcloud_comparison.jpg)

*在统一前后斜轴测视角与相同误差色标下，Direct GPT 大面积缺失（`>20 mm` 达 62.9%），纯几何贪心在底部与局部凹槽仍有明显空洞（11.0%），而 `H-v3` 将缺失区压缩至 6.4%，整体散热肋片与法兰端面达到 `≤1 mm` 精扫。*

### 6.2 `H-v3` 重建 vs 真实工业件表面覆盖分级

![H-v3 与参考 GT 网格四视角对比](assets/h_v3_gt_reconstruction.jpg)

*300,000 个均匀 GT 采样点显示：`≤1 mm` 精扫达标占比 **74.09%**，`1–5 mm` 占比 **7.90%**，`5–20 mm` 占比 **11.58%**，仅底部夹具遮挡接触区占主要缺失（`>20 mm` 占比 **6.43%**）。*

### 6.3 全量 241 万点四视角表面误差图

![H-v3 四视角重建误差热力图](assets/h_v3_error_heatmap.jpg)

*对全部 2,413,220 个 TSDF 点计算到参考网格的精确最近距离：中位误差 `p50 = 0.148 mm`、`p90 = 0.380 mm`、`p95 = 0.488 mm`、`p99 = 0.759 mm`，**99.46%** 的重建点落在 `1 mm` 以内（`>1 mm` 仅 12,928 点，占 0.536%）。*

---

## 7. 工作量与工程可核验记录

- **独立代码仓库与持续提交历史**：[MasterToycode/ScanHarness](https://github.com/MasterToycode/ScanHarness) 包含完整模块架构、配置、演示入口与 `git` 提交轨迹。
- **工程质量与测试基线**：`v0.1.0` 公开基线包含 **2,057 项通过的单元测试**（脱离 Isaac Sim 可独立验证）。
- **版本与公开交付整理**：
  - [`v0.1.0`](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)：发布移动扫描基线源码、NASA X-57 基准结果与 1080p 演示视频。
  - [PR #1](https://github.com/MasterToycode/ScanHarness/pull/1) / [PR #2](https://github.com/MasterToycode/ScanHarness/pull/2)：完成主页 README 展示重构、内嵌 H-v3 动图与三张结果图，并清理 189 个过时阶段 Markdown（保留基线运行必需的 `agent_harness/prompts/global_reconstruction_v6.md`）。
  - [`v0.2.0-preview`](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.2.0-preview)：发布 H-v3 精测站研究预览 Release，附带 1080p MP4、循环 GIF 与三张全量点云/误差图。
- **跨场景实验工作量**：涵盖大尺度飞行器（`2.71 m`）与复杂工业减速器壳体两类物体、移动底盘与固定转台两类具身工位，以及 Direct VLM / 几何贪心 / 多版本 Harness 的系统消融实验。

---

## 8. 当前限制与后续计划

### 当前限制（诚实边界）

1. **仿真与真机差距**：当前所有结果与视频均来自 Isaac Sim 同源仿真，尚未完成真机标定、真实传感器噪声测试与独立计量认证。
2. **夹具物理遮挡**：工业件最低高度（夹具接触面）仍受遮挡，是 `>20 mm` 缺失区的主要来源。
3. **终止状态含义**：`STOP_SATURATED` 表示实测新增观测收益饱和，**不等同于**任务完全无遗漏的最终完成门。
4. **安全审计范围**：当前“0 外部 / 0 自身穿透”基于离散关键帧/stride 运动审计，不等同于连续时间轨迹形式化碰撞保证。

### 后续计划

- **降低夹具遮挡**：验证更窄夹具或第二装夹姿态（翻面/二次标定），补全底面覆盖。
- **多工业件泛化评测**：在更多带深腔、薄壁与高反射特征的工业件上统一评估指标与失败模式。
- **真机迁移验证**：将固定 UR10e + 单轴转台协议迁移至实体设备，评估真实手眼标定与点云噪声影响。
- **论文发布后完整开源**：在论文发表并冻结实验协议后，向 [MasterToycode/ScanHarness](https://github.com/MasterToycode/ScanHarness) 补充最新核心代码、复现实验脚本与正式引用。
