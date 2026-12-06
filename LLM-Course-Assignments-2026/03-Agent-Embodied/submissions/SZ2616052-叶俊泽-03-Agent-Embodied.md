# ScanHarness：面向复杂 3D 目标主动扫描重建的具身智能体系统

**叶俊泽 · SZ2616052 · 方向 03 智能体及具身智能 · 2026 年 12 月 7 日（进度更新）**

- **独立公开代码仓库**：[https://github.com/MasterToycode/ScanHarness](https://github.com/MasterToycode/ScanHarness)（最新代码快照固定：[`3c08fbf`](https://github.com/MasterToycode/ScanHarness/tree/3c08fbf94c688dd0521fd5f2aa73be73a11c514d)）
- **版本发布页（GitHub Release）**：[https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)
- **真实物理仿真与 5 mm 稀疏 TSDF 实时重建高清视频**：[demo_m5_floor_fix_tsdf.mp4 (14.31 MB, H.264 Main@L4.0 1080p 30fps)](https://github.com/MasterToycode/ScanHarness/releases/download/v0.1.0/demo_m5_floor_fix_tsdf.mp4)

![ScanHarness 核心指标总览](https://raw.githubusercontent.com/MasterToycode/ScanHarness/3c08fbf94c688dd0521fd5f2aa73be73a11c514d/docs/assets/kpi_strip.png)

---

## 1. 阶段性工作完成度总结与核心成果

截至 **2026 年 12 月 7 日**，本项目已完成仿真阶段的全部核心闭环建设、大规模单元测试、整机零穿模安全审计与**四组双消融实验闭环**，整体工程与实验完成度已达到可向真实硬件部署过渡的成熟状态：

- **全物理仿真闭环全面跑通**：在 **NVIDIA Isaac Sim 6.2.0** 真实物理引擎下完成 Carter 移动底盘 + UR10e 机械臂 + 腕部 RGB-D 相机对全尺寸 **NASA X-57 Maxwell**（`2.10 × 2.71 × 0.76 m`，表面积 `4.744 m²`）的自主 360° 主动扫描与在线 5 mm 稀疏 TSDF 重建。
- **工程健壮性与可复现性完备**：独立公开仓库 `MasterToycode/ScanHarness`（MIT 开源）内置 **2,057 项无仿真依赖单元测试**全量通过（0 失败 / 0 错误），并配套确定性随机种子（`seed=0`）的 100k GT 评测与 400k 点只写整机净空审计管线。
- **52,165 物理步 100% 整机零穿模**：在 `lift = 0.45 m` 主基准全部 5 个回合（累计 **52,165 个真实物理步**）中实现 **0 次整机 GT 穿模**，最小净空保持在 `+39.9 mm` 至 `+165.9 mm`。
- **毫米级高精度 5 mm 稀疏 TSDF 重建**：`H·DeepSeek` 在 53 个有效视角下自主收敛触发 `STOP_NO_PROGRESS`，达到 **R@2cm = `92.10%`、P@2cm = `98.85%`、F@2cm = `95.36%`、Chamfer L1 = `5.32 mm`、中位反向误差 `bwd p50 = 2.20 mm`**（165,763 点 / 312,263 三角面）。
- **四组双消融实验严格闭环（2026-12-06 补齐 `H·Greedy` 0-VLM 消融）**：
  - **`+Harness` 消融（`H·GPT-6Astra` vs. `D·GPT-6Astra`）**：在线 2 cm 体素 R@2cm 提升 **`+71.0 pp`（4.9×）**，5 mm TSDF R@2cm 提升 **`+72.3 pp`（6.2×）**，证明结构化具身 Harness 是真实物理可执行性的核心前提。
  - **`+VLM` 消融（`H·GPT-6Astra` / `H·DeepSeek` vs. `H·Greedy`，0 VLM）**：纯几何贪心策略虽 0 穿模，但消耗 2 倍视点（40 vs. 20–22）仍困于 `+X` 近侧局部极小（仅 `2/4` 象限）；引入 VLM 全局规划后仅需**一半视点数**即跳出局部极小，完成 `4/4` 象限 360° 环绕，远侧 **`Back (-X)` 暴涨 `+29.7 pp`（均值）至 `+33.5 pp`（DeepSeek）**，底面 **`Bottom (-Z)` 提升 `+11.3 pp` 至 `+18.1 pp`**。

---

## 2. 课程 6 项核心要求实现映射

| 课程要求维度 | 本系统实现方案（ScanHarness `v0.1.0` @ `3c08fbf`） | 关键验证证据 |
| :--- | :--- | :--- |
| **1. 数据准备** | 全尺寸 **NASA X-57 Maxwell** 高精度物理场景（`aircraft_full_scene.usd`），在线合成 RGB-D 观测流、2 cm 双层体素地图与 5 mm 稀疏 TSDF 轨迹 | 100k 确定性 GT 采样（`seed=0`）+ 400k 点整机净空只写审计 |
| **2. 模型选择** | **VLM + 结构化具身 Harness 工具调用闭环**（支持 `GPT-6Astra`、`DeepSeek` 多后端），完成四组双消融（对比无 Harness Direct VLM 与无 VLM 纯几何 `H·Greedy`） | `+Harness` 提升 **`+71.0 pp`（4.9×）** Voxel / **`+72.3 pp`（6.2×）** TSDF；`+VLM` 以 `0.5×` 视点数跳出 `2/4` 象限局部极小 |
| **3. 核心功能** | `CoarseToFinePolicy` 粗到细规划、2D A\* 避障导航 + UR10e 6-DoF 逆解、严格 5 动作工具契约、执行失败自动回退恢复 | `4/4` 象限 360° 环绕；5 回合累计 **52,165 物理步 0 次整机 GT 穿模** |
| **4. 迭代优化** | 无先验 `GenericSpatial` 空间抽象、Fail-Closed `CompletionGateV2` 防早停门控、地面/夹具避障修复、2026-12-06 补齐 `H·Greedy` 公平消融与无闪烁视频重构 | `H·DeepSeek` 自主收敛 **TSDF F@2cm = `95.36%`、`bwd p50 = 2.20 mm`**；**2,057 项**无仿真单元测试全过 |
| **5. 部署** | **NVIDIA Isaac Sim 6.2.0** 真实物理部署 Carter + UR10e + 腕部 RGB-D，同屏渲染 Open3D 5 mm TSDF 实时生长，下一步向真实采集硬件实地测试推进 | Release `v0.1.0` 提供无闪烁 1080p 30fps H.264 视频与内嵌动态 GIF |
| **6. 评估** | 覆盖率（R@1/2/4cm）、精度（P@2cm）、F-score（F@2cm）、几何误差（Chamfer L1 / bwd p50）、四象限/底面/背面分面覆盖、整机净空与 Token/耗时多维评测 | 2026-12-05/06 四组双消融 + `lift = 0.65 m` 夹具高度受控消融完整数据 |

---

## 3. 系统架构与核心技术创新

Direct VLM 在真实 3D 物理仿真中直接输出连续 6-DoF 位姿时，极易因空间尺度失真、机械臂奇异与遮挡偏差连续触发规划失败。为此，ScanHarness 设计了**闭环解耦的具身智能体架构**：

![ScanHarness 闭环系统架构图](https://raw.githubusercontent.com/MasterToycode/ScanHarness/3c08fbf94c688dd0521fd5f2aa73be73a11c514d/docs/assets/fig1_architecture.png)

*图 1：ScanHarness 闭环系统架构。左侧为 Isaac Sim 6.2 真实物理平台与纯 NumPy 双层体素感知；中间为无物体语义先验的 VLM Harness（`GenericSpatial`、`CoarseToFinePolicy` + 严格 5 动作契约、Fail-Closed `CompletionGateV2`）；右侧虚线框为严格隔离的离线 GT 评测与 400k 点整机净空审计层（零在线 GT 泄露）。*

1. **无物体语义先验的空间抽象（`GenericSpatial`）与粗到细策略（`CoarseToFinePolicy`）**：不依赖目标类别先验，基于在线 2 cm 占据/前沿体素自动估计目标包围盒、四象限覆盖率与局部空洞，先完成 360° 宏观环绕建立骨架，再转入高曲率与底面（`-Z`）精细补扫。
2. **严格 5 动作 VLM 工具契约（Strict 5-Action VLM Contract）**：将连续控制空间收敛为经过前置运动学与避障预检的 5 类高层语义工具（`SELECT_VIEW`、`REVISIT_REGION`、`EXPAND_CANDIDATES`、`STOP_COMPLETE`、`STOP_BLOCKED`），禁止 VLM 直接输出脆弱的底层电机指令。
3. **Fail-Closed 防早停门控（`CompletionGateV2`）**：基于 5 项几何证据支柱拦截 VLM 的视觉幻觉早停，并反馈结构化缺口诊断，仅在边际增益真正收敛时触发自主终止（`STOP_NO_PROGRESS`）。
4. **零泄露离线评测与整机零穿模审计（Isolated `offline_eval` & `audit`）**：GT 网格评测与 400k 点整机碰撞净空监控严格隔离于只写审计层，杜绝任何在线 GT 信息泄露。

---

## 4. 四组双消融基准与 5 mm TSDF 实验结果（2026-12-05/06）

![2026-12-05/06 四组双消融基准与 5 mm 稀疏 TSDF 定量评测结果](https://raw.githubusercontent.com/MasterToycode/ScanHarness/3c08fbf94c688dd0521fd5f2aa73be73a11c514d/docs/assets/fig2_benchmark.png)

*图 2：四组双消融定量结果总览。(a) `lift = 0.45 m` 下四组双消融（`D·GPT-6Astra` / `H·Greedy` / `H·GPT-6Astra` / `H·DeepSeek`），同步呈现 `+Harness`（`+71.0 pp` Voxel / `+72.3 pp` TSDF）与 `+VLM`（`4/4` 象限、`0.5×` 视点数）双重收益，52,165 物理步 0 穿模；(b) `H·GPT-6Astra` 夹具高度受控消融（`0.45 m` vs `0.65 m`，底面 `-Z` 跃升 `+14.0 pp`）；(c) `H·Greedy` vs `H·DeepSeek` 的 5 mm 稀疏 TSDF 全维精度剖面对比。*

![ScanHarness 出版级定量汇总表](https://raw.githubusercontent.com/MasterToycode/ScanHarness/3c08fbf94c688dd0521fd5f2aa73be73a11c514d/docs/assets/fig_table_card.png)

*表 1（出版级图版）：NASA X-57 零穿模四组双消融（`lift = 0.45 m`）与夹具高度受控消融（`lift = 0.65 m`）完整定量指标。注：`lift = 0.65 m` 消融在早期一次线性关节空间回撤中出现 1 次 `19.9 mm` 保守肘部包络球擦碰（实际肘部轴线仍位于机身蒙皮外 `+60.1 mm`），后续将通过分段插值回撤消除。*

<details>
<summary>展开查看完整原始定量指标与算力消耗表（可复制文本版）</summary>

#### A. 主基准（`lift = 0.45 m`，5 回合 52,165 物理步 0 次 GT 穿模）与夹具高度消融（`lift = 0.65 m`）

| 实验配置 | 有效视角 / VLM 调用 | 象限 | 穿模（`min_clear`） | 2 cm Voxel R@2cm | Back (`-X`) / Bottom (`-Z`) | 5 mm TSDF R@2cm / P@2cm / F@2cm | Chamfer L1 / bwd p50 | 终止状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D·GPT-6Astra`（无 Harness） | 1 / 3 | 1/4 | 0 (`+165.9 mm`) | `18.24%` | `13.8%` / `9.9%` | `13.99%` / `99.98%` / `24.55%` | `157.12` / `1.00 mm` | `STOP_EXECUTION_FAILURE` |
| `H·Greedy`（Fair v3，0 VLM） | 40 / 0 | 2/4 | 0 (`+132.2 mm`) | `82.28%` | `65.7%` / `67.0%` | `79.62%` / `94.27%` / `86.33%` | `11.86` / `5.58 mm` | `STOP_NO_PROGRESS` |
| `H·GPT-6Astra` (`n=2` 均值) | `21.0±1.4` / `31` | 4/4 | 0 (`+39.9..+154.9`) | `89.20±3.50%` | `95.4%` / `78.3%` | `86.30±5.33%` / `88.29%` / `87.28%` | `10.38` / `6.81 mm` | `BLOCKED / EXEC_FAIL` |
| `H·DeepSeek`（位姿回放 TSDF） | 53 / 71 | 4/4 | 0 (`+124.9 mm`) | `90.38%` | **`99.3%`** / `77.2%` | **`92.10%`** / **`98.85%`** / **`95.36%`** | **`5.32`** / **`2.20 mm`** | `STOP_NO_PROGRESS` |
| `H·GPT-6Astra` (`lift=0.65m`) | 32 / 49 | 4/4 | 1 处保守包络擦碰 | **`92.42%`** | `94.2%`*(TSDF)* / **`92.2%`** | `89.91%` / `95.81%` / `92.77%` | `8.50` / `5.44 mm` | `STOP_NO_PROGRESS` |

#### B. 本地算力、软件环境与单回合资源消耗

- **硬件与环境**：单卡 NVIDIA GeForce RTX 5070 Ti（16 GB VRAM）、NVIDIA Isaac Sim 6.2.0、Python 3.12、Open3D；仓库内置 **2,057 项无仿真单元测试**全量通过（耗时 ~133 s）。
- **单回合耗时与 Token**：`H·Greedy`（`58.8 min` / `0` 调用 / `0` tokens）；`H·GPT-6Astra`（`53.0–57.7 min` / `30–32` 调用 / `0.91M–0.97M` tokens）；`H·DeepSeek`（`113.7 min` / `71` 调用 / `1.93M` tokens）。

</details>

---

## 5. 真实物理仿真动态预览与 5 mm 稀疏 TSDF 点云可视化

> 完整 1080p 30fps 无闪烁高清演示视频（H.264 `Main@L4.0`，`14.31 MB`）：[`demo_m5_floor_fix_tsdf.mp4` (Release `v0.1.0`)](https://github.com/MasterToycode/ScanHarness/releases/download/v0.1.0/demo_m5_floor_fix_tsdf.mp4)

![Isaac Sim 6.2 真实物理仿真与 Open3D 5mm 稀疏 TSDF 实时同屏重建动态预览](https://raw.githubusercontent.com/MasterToycode/ScanHarness/3c08fbf94c688dd0521fd5f2aa73be73a11c514d/docs/assets/demo_preview.gif)

*图 3：真实物理仿真与 5 mm 稀疏 TSDF 实时生长同屏动态预览（`H·DeepSeek`，53/53 有效视角、92.1% R@2cm、165,763 点、0 次穿模、自主 `STOP_NO_PROGRESS`）。*

![5 mm 稀疏 TSDF 多视角重建与 Direct VLM 对比图版](https://raw.githubusercontent.com/MasterToycode/ScanHarness/3c08fbf94c688dd0521fd5f2aa73be73a11c514d/docs/assets/fig3_pointcloud_plate.png)

*图 4：5 mm 稀疏 TSDF 多视角科研图版（按 GT 表面误差着色）。(a) 等轴测全局视图；(b) 机身与尾翼侧视图；(c) 机身与机翼底面（`-Z`）仰视图；(d) 同尺度 `ScanHarness` 与 `Direct VLM` 并排对比，直观呈现 Direct VLM 在翼尖、螺旋桨与尾翼的大面积缺失。*

---

## 6. 下周工作计划（更换采集设备与实地测试）

在仿真闭环与四组双消融已充分验证的基础上，**下周的核心工作将正式转入 Sim-to-Real 硬件升级与实地物理扫描测试**：

1. **更换与升级三维采集设备**：替换/升级现有传感器采集硬件，完成新深度相机/扫描模组的驱动接入、同步触发、深度噪声特性实测以及与 ScanHarness 感知管线（`rgbd_recon` 在线 2 cm VoxelMap + 5 mm 稀疏 TSDF）的接口适配。
2. **手眼标定与外参精度校验**：在真实工作台/移动平台上完成新采集设备的内参复检与手眼（Hand-Eye / Base-Camera）外参标定，并将实测机械包络与安全裕量导入碰撞校验模块，确保实地测试延续仿真阶段的零碰撞安全约束。
3. **实地物理扫描测试与 Sim-to-Real 对比验证**：选取真实多部件三维目标开展多视角实地采集与闭环扫描测试，记录真实环境光照、反光/弱纹理深度缺失条件下的覆盖率、重投影误差与重建完整度，形成 Sim-to-Real 对比评估并同步更新至 `v0.2.0`。
4. **同步代码主线合并**：将本地在研分支 `feat/m5-nav-guard-tsdf` 的导航安全护栏与分段关节回撤优化合并至 `main`，消除高位夹具（`lift = 0.65 m`）线性回撤的保守包络擦碰问题。

---

## 7. 自评得分点

| 评分维度（满分） | 自评核心亮点与支撑证据 |
| :--- | :--- |
| **过程性迭代（30 分）** | 完成从基线原型到零穿模具身 Harness 的完整迭代；规范发布 `v0.1.0` 后于 2026-12-06 补齐 `H·Greedy`（0-VLM）公平消融形成四组双消融闭环（`3c08fbf`），修复视频伪影并明确下周硬件更换与实地测试计划，全程可追溯。 |
| **技术深度与创新（30 分）** | 无先验 `GenericSpatial` + `CoarseToFinePolicy` + 严格 5 动作契约 + Fail-Closed `CompletionGateV2` + 零泄露 `offline_eval`；四组双消融同时定量证明 `+Harness`（**`+71.0 pp` Voxel / `+72.3 pp` TSDF**）与 `+VLM`（**`0.5×` 视点数跳出 `2/4` 象限局部极小、`Back -X +29.7~+33.5 pp`**），52,165 物理步 0 穿模。 |
| **项目完整性与复现性（20 分）** | 独立公开仓库 [`MasterToycode/ScanHarness`](https://github.com/MasterToycode/ScanHarness)（MIT 协议），含 `requirements.txt`、**2,057 项无仿真单元测试**全量通过、确定性 `seed=0` GT 评测与 400k 整机净空审计脚本。 |
| **报告质量（15 分）** | 顶会/顶级开源项目排版水准：以 300 DPI KPI 横幅、出版级 `booktabs` 汇总图版、系统架构图、四组双消融图与多视角点云图版替代拥挤宽表，辅以折叠原始数据与透明局限性披露。 |
| **Demo 与展示效果（5 分）** | 报告与仓库主页均内嵌无闪烁实时扫描动态预览 GIF，Release `v0.1.0` 提供 100% 真实物理回放的 1080p 30fps H.264 `Main@L4.0` 高清分屏视频。 |
