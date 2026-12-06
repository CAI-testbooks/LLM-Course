# ScanHarness：面向复杂 3D 目标主动扫描重建的具身智能体系统

**叶俊泽 · SZ2616052 · 方向 03 智能体及具身智能 · 2026 年 12 月 6 日**

- **独立公开代码仓库**：[https://github.com/MasterToycode/ScanHarness](https://github.com/MasterToycode/ScanHarness)（代码快照固定：[`020803e`](https://github.com/MasterToycode/ScanHarness/tree/020803e)）
- **版本发布页（GitHub Release）**：[https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)
- **真实物理仿真与 5 mm 稀疏 TSDF 点云实时重建演示视频**：[demo_m5_floor_fix_tsdf.mp4 (14.31 MB, H.264 Main@L4.0 1080p 30fps)](https://github.com/MasterToycode/ScanHarness/releases/download/v0.1.0/demo_m5_floor_fix_tsdf.mp4)

> **版本说明**：本报告对应项目首个公开发布里程碑 **`v0.1.0`**（最新代码快照 `020803e`，含 **2026-12-06 新增 `H·Greedy` 0-VLM 纯几何消融**），聚焦 2026 年 12 月 5–6 日最新完成的**零穿模（Zero-Clipping）四组双消融基准测试与 5 mm 稀疏 TSDF 点云重建结果**。项目处于持续迭代中，后续多随机种子复现、跨物体泛化与 `v0.2.0` 改进将继续在独立仓库与课程后续进度中更新。

---

## 1. 任务背景与课程要求映射

主动三维扫描重建（Active 3D Scanning & Reconstruction）要求移动操作机器人在**未知或无语义先验**的物理环境中，自主规划底盘移动与机械臂末端观测位姿，规避整机碰撞穿模，以尽量少的视角和交互步数获得高完整度、毫米级精度的 3D 表面点云。

针对课程《方向 03：智能体及具身智能综合作业》的 6 项核心要求，本系统的实现映射如下：

| 课程要求维度 | 本系统实现方案（ScanHarness `v0.1.0`） | 关键验证证据 |
| :--- | :--- | :--- |
| **1. 数据准备** | 采用全尺寸 **NASA X-57 Maxwell** 电动验证机高精度物理场景（`aircraft_full_scene.usd`，包围盒 `2.10 × 2.71 × 0.76 m`，真实表面积 `4.744 m²`），并在仿真中在线合成 RGB-D 观测流、2 cm 体素地图与 5 mm 稀疏 TSDF 点云轨迹数据 | 100,000 点确定性 GT 采样（`seed=0`）+ 400,000 点整机零穿模安全监控基准 |
| **2. 模型选择** | 采用 **VLM + 结构化具身 Harness 工具调用闭环**（支持 `GPT-6Astra`、`DeepSeek` 等多模型后端），并完成**四组双消融**（对比无 Harness 的 Direct VLM 与无 VLM 的纯几何 `H·Greedy`） | `+Harness` 提升 **`+71.0 pp`（4.9×）** Voxel / **`+72.3 pp`（6.2×）** TSDF；`+VLM` 以一半视点数跳出 `2/4` 象限局部极小，远侧 `Back(-X)` 提升 **`+29.7~+33.5 pp`** |
| **3. 核心功能** | 多步粗到细规划（`CoarseToFinePolicy`）、移动底盘 A\* 避障导航 + UR10e 6-DoF 机械臂逆解与安全规划、严格 5 动作工具契约、执行失败自动回退与错误恢复 | 4 象限 360° 全向环绕扫描；在 `lift = 0.45 m` 全部 5 个主基准回合（累计 **52,165 物理步**）中实现 **0 次整机 GT 穿模** |
| **4. 迭代优化** | 面向具身空间约束持续重构 Harness：引入无物体先验 `GenericSpatial` 空间抽象、防早停门控 `CompletionGateV2`、地面/夹具几何避障修复、以及隔离式离线评估管线 | `H·DeepSeek` 自主触发 `STOP_NO_PROGRESS`，5 mm TSDF **R@2cm = `92.10%`、F@2cm = `95.36%`、bwd p50 = `2.20 mm`**；仓库包含 **2,057 项**无仿真依赖单元测试全部通过 |
| **5. 部署** | 在 **NVIDIA Isaac Sim 6.2.0** 真实物理引擎中部署 Carter 移动底盘 + UR10e 机械臂 + 腕部 RGB-D 相机系统，录制 100% 真实物理回放与 Open3D 5 mm TSDF 实时生长同屏视频 | Release `v0.1.0` 提供 1920×1080 高清分屏演示视频 `demo_m5_floor_fix_tsdf.mp4` |
| **6. 评估** | 构建覆盖率（R@1cm/2cm/4cm）、精度（P@2cm）、综合 F-score（F@2cm）、几何误差（Chamfer L1、bwd p50）、四象限完成度、底面（Bottom -Z）盲区覆盖、安全性（整机最小净空 `min_clear` 与穿模次数）及步数/Token 效率的多维评测体系 | 2026-12-05 完整基准对比表 + `lift = 0.65 m` 夹具高度受控消融实验 |

---

## 2. 系统架构与核心技术创新

Direct VLM 在真实 3D 物理仿真中直接输出连续 6-DoF 位姿或底层运动指令时，极易因空间尺度失真、机械臂奇异/自碰撞、遮挡视角估算偏差而连续触发运动规划失败。为此，ScanHarness 设计了**闭环解耦的具身智能体架构**：

![ScanHarness 闭环系统架构图](https://raw.githubusercontent.com/MasterToycode/ScanHarness/020803e/docs/assets/fig1_architecture.png)

*图 1：ScanHarness 闭环系统架构。左侧为 Isaac Sim 6.2 真实物理平台与纯 NumPy 双层体素感知；中间为无物体语义先验的 VLM Harness（`GenericSpatial`、`CoarseToFinePolicy` + 严格 5 动作契约、Fail-Closed `CompletionGateV2`）；右侧虚线框为严格隔离的离线 GT 评测与 400k 点整机净空审计层（零在线 GT 泄露）。*

### 四项核心技术亮点

1. **无物体先验的通用空间抽象（`GenericSpatial`）与粗到细策略（`CoarseToFinePolicy`）**
   - 系统不依赖任何“机翼/机身/尾翼”等物体类别语义先验，仅基于在线累积的 2 cm 占据/前沿体素地图自动估计目标包围盒、四象限观测覆盖率与局部未观测空洞（Holes）。
   - `CoarseToFinePolicy` 先驱动底盘完成 360° 四象限宏观环绕，建立完整全局几何骨架，再自动转入精细阶段，针对高曲率区域与机身底面（Bottom `-Z`）生成低位仰拍候选视点。

2. **严格 5 动作 VLM 工具契约（Strict 5-Action VLM Contract）**
   - 将高维连续机器人控制空间收敛为语义清晰、物理可达、经过前置运动学与避障预检的 **5 类离散高层工具动作**，让 VLM 专注全局信息增益推理而非脆弱的数值坐标回归；动作执行失败时由底层 Harness 自动触发安全回退与重规划。

3. **Fail-Closed 完工门控（`CompletionGateV2`）**
   - 针对 VLM 在仅扫描局部后容易出现“视觉幻觉早停”的问题，`CompletionGateV2` 采用 Fail-Closed 原则：只要四象限覆盖、新增有效体素增益或底面观测未达标，即强制拦截早停请求并向 VLM 反馈结构化缺口诊断；仅当连续多步边际信息增益真正收敛时，才允许触发自主终止（`STOP_NO_PROGRESS`）。

4. **零泄露隔离评估与整机零穿模审计（Isolated `offline_eval`）**
   - 所有真实网格（GT Mesh）评测与 400,000 点整机碰撞净空监控严格隔离在只写审计层（`offline_eval`），**绝不向规划器或 VLM 泄露任何 GT 信息**，确保实验结果的真实性与可复现性。

---

## 3. 2026-12-05/06 最新四组双消融与 5 mm TSDF 实验结果

以下仅展示 **2026 年 12 月 5–6 日最新完成的零穿模具身 Harness 四组双消融（`D·GPT-6Astra` / `H·Greedy` / `H·GPT-6Astra` / `H·DeepSeek`）与 5 mm 稀疏 TSDF 点云重建结果**。全部实验在全尺寸 **NASA X-57 Maxwell** 物理场景（`2.10 × 2.71 × 0.76 m`，表面积 `4.744 m²`）下运行，采用统一 100k 确定性 GT 采样（`seed=0`）与 400k 点整机净空审计。

![2026-12-05/06 四组双消融基准与 5 mm 稀疏 TSDF 定量评测结果](https://raw.githubusercontent.com/MasterToycode/ScanHarness/020803e/docs/assets/fig2_benchmark.png)

*图 2：四组双消融基准定量结果总览。(a) `lift = 0.45 m` 下的四组双消融对比：既验证 `+Harness` 相对 Direct VLM 的决定性收益（`+71.0 pp` / 4.9× Voxel、`+72.3 pp` / 6.2× TSDF），也验证 `+VLM` 相对纯几何 `H·Greedy`（0 VLM）跳出 2/4 象限局部极小的优势（仅需一半视点数，52,165 物理步全程 0 穿模）；(b) `H·GPT-6Astra` 夹具高度受控消融（`0.45 m` vs `0.65 m`，底面 `-Z` 覆盖率跃升 `+14.0 pp`）；(c) `H·Greedy` vs `H·DeepSeek` 的 5 mm 稀疏 TSDF 全维精度剖面对比（`Back -X` 从 `62.6%` 跃升至 `94.7%`，Chamfer L1 降至 `5.32 mm`）。*

### 3.1 四组双消融主基准结果（`lift = 0.45 m`，全 5 回合 52,165 物理步 0 次整机 GT 穿模）

在默认夹具高度 `lift = 0.45 m` 下，四组双消融主基准共完成 5 个独立回合、累计 **52,165 个真实物理仿真步**，所有回合均实现 **0 次整机 GT 穿模**：

| 实验配置 | 终止状态 | 有效视角 / VLM 调用 | 四象限覆盖 | 整机穿模次数（最小净空 `min_clear`） | 在线 2 cm VoxelMap<br>R@2cm / R@4cm（关键面） | 5 mm 稀疏 TSDF<br>R@2cm / P@2cm / F@2cm | 5 mm TSDF 几何精度<br>bwd p50 / 点数与三角面 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D·GPT-6Astra`**<br>（Direct VLM 基线，无 Harness） | `STOP_EXECUTION_FAILURE`<br>（0/3 次移动尝试成功） | 1 / 3 | 1 / 4 | **0** (`+165.9 mm`) | `18.24%` / `26.11%`<br>*(Back -X: `13.8%`, Bot -Z: `9.9%`)* | `13.99%` / `99.98%` / `24.55%` | `1.00 mm`（仅单视角）<br>`20,112 pts / 35,038 tris` |
| **`H·Greedy`（Fair v3）**<br>（无 VLM 纯几何规则消融，0 API 调用） | `STOP_NO_PROGRESS`<br>（困于 `+X` 近侧局部极小） | 40 / **0** | **2 / 4**<br>*(仅 `+X`)* | **0** (`+132.2 mm`，12,404 步) | `82.28%` / `94.11%`<br>*(Back -X: **`65.7%`**, Bot -Z: **`67.0%`**)* | `79.62%` / `94.27%` / `86.33%`<br>*(Back -X: `62.6%`, Bot -Z: `65.4%`)* | `5.58 mm`（Chamfer L1: `11.86 mm`）<br>`151,395 pts` |
| **`H·GPT-6Astra` (v2)**<br>（ScanHarness + VLM，实时视角 TSDF） | `STOP_BLOCKED`<br>（360° 完整环绕） | 20 / 30 | **4 / 4** | **0** (`+154.9 mm`) | **`91.67%`** / `98.59%`<br>*(Back -X: `94.8%`, Bot -Z: `85.1%`)* | **`90.08%`** / `92.82%` / **`91.42%`** | `6.10 mm`（Chamfer L1: `8.78 mm`）<br>`210,565 pts / 387,239 tris` |
| **`H·GPT-6Astra` (v3 inf-fix)**<br>（ScanHarness + VLM，实时视角 TSDF） | `STOP_EXECUTION_FAILURE`<br>（360° 完整环绕） | 22 / 32 | **4 / 4** | **0** (`+39.9 mm`) | `86.72%` / `96.57%`<br>*(Back -X: `96.1%`, Bot -Z: `71.5%`)* | `82.53%` / `83.76%` / `83.14%` | `7.52 mm`（Chamfer L1: `11.97 mm`）<br>`206,227 pts / 378,372 tris` |
| **`H·GPT-6Astra` 均值 (`n=2`)** | **100% 4/4 象限** | `21.0 ± 1.4` / `31.0` | **4 / 4** | **0** | **`89.20% ± 3.50%`** / **`97.58% ± 1.43%`**<br>*(Back -X: **`95.4%`**, Bot -Z: **`78.3%`**)* | **`86.30% ± 5.33%`** / `88.29%` / `87.28%` | `+Harness`: **`+71.0 pp` (4.9×) Voxel**<br>`+VLM`: **`0.5×` 视点数, Back `+29.7 pp`** |
| **`H·DeepSeek`**<br>（ScanHarness + 轻量 VLM，位姿回放 TSDF） | **`STOP_NO_PROGRESS`**<br>（自主收敛终止） | 53 / 71 | **4 / 4** | **0** (`+124.9 mm`，20,780 步) | **`90.38%`** / **`98.05%`**<br>*(Back -X: **`99.3%`**, Bot -Z: `77.2%`)* | **`92.10%`** / **`98.85%`** / **`95.36%`**<br>*(R@1cm: `84.92%`, Back -X: `94.7%`)* | **`2.20 mm`**（Chamfer L1: **`5.32 mm`**）<br>`165,763 pts / 312,263 tris` |

**「双消融闭环」核心结论**：
1. **`+Harness` 消融（`H·GPT-6Astra` vs. `D·GPT-6Astra`）——解决可执行性与 360° 避障**：在完全相同的底层 VLM 与物理环境下，Direct VLM 在第 1 个出生点后连续 3 次移动失败并提前终止（仅 `1/4` 象限，TSDF R@2cm = `13.99%`）；接入 ScanHarness 后，100% 完成 `4/4` 象限环绕扫描，在线体素 R@2cm 均值跃升至 **`89.20% ± 3.50%`**（**`+71.0 pp` / 4.9×**），5 mm TSDF R@2cm 均值跃升至 **`86.30% ± 5.33%`**（**`+72.3 pp` / 6.2×**）。
2. **`+VLM` 消融（`H·GPT-6Astra` / `H·DeepSeek` vs. `H·Greedy`，0 VLM）——跳出纯几何局部极小**：纯几何贪心规则（`H·Greedy`）虽然同样在 Harness 保护下实现 0 穿模，但即便消耗 **2 倍视点数（40 vs. 20–22）**，仍被困在机身 `+X` 近侧局部极小（仅 `2/4` 象限），最终停滞于 `82.28%` Voxel / `79.62%` TSDF R@2cm；引入 VLM 全局规划后，仅用**一半视点数**即完成 **4/4 象限 360° 全覆盖**，体素总 R@2cm 提升 **`+6.92 pp`（均值） / `+9.39 pp`（v2） / `+8.10 pp`（DeepSeek）**，远侧 **`Back (-X)` 大幅跃升 `+29.7 pp`（均值）至 `+33.5 pp`（DeepSeek）**，底面 **`Bottom (-Z)` 提升 `+11.3 pp`（均值）至 `+18.1 pp`（v2）**，且全部 5 个主基准回合累计 **52,165 物理步全程 0 穿模**。
3. **跨模型通用性与毫米级重建精度**：切换至 `DeepSeek` 后端后，系统在 53 个有效视角下自主收敛并触发 `STOP_NO_PROGRESS`，在 20,780 个物理步内保持 **0 穿模**（最小净空 `+124.9 mm`），5 mm 稀疏 TSDF 达到 **R@2cm = `92.10%`、P@2cm = `98.85%`、F@2cm = `95.36%`、Chamfer L1 = `5.32 mm`、中位反向误差 `bwd p50 = 2.20 mm`**。

### 3.2 夹具高度受控消融实验（`lift = 0.65 m`，`H·GPT-6Astra`）

为验证机身底面（Bottom `-Z`）盲区受限于物理可达空间而非策略缺陷，在 2026-12-05 进行了夹具高度受控消融（将目标抬升高度由 `0.45 m` 增至 `0.65 m`）：

| 消融条件 | 终止状态 | 有效视角 / VLM 调用 | 四象限覆盖 | 在线 2 cm VoxelMap<br>总 R@2cm / F@2cm | Bottom (`-Z`) 覆盖率<br>Voxel / 5 mm TSDF | 5 mm TSDF 精度<br>F@2cm / Chamfer L1 / bwd p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`H·GPT-6Astra` (`lift = 0.65 m`)** | **`STOP_NO_PROGRESS`** | 32 / 49 | **4 / 4** | **`92.42%`** / `88.13%` | **`92.22%`** (`+14.0 pp`) / **`89.05%`** | **`92.77%`** / `8.50 mm` / `5.44 mm` |

- **底面覆盖显著提升**：抬升夹具释放低位仰拍空间后，系统在 32 个有效视角内自主收敛，整体体素 R@2cm 提升至全套实验最高的 **`92.42%`**，**Bottom (`-Z`) R@2cm 大幅跃升 `+14.0 pp` 至 `92.22%`**（5 mm TSDF 达 `89.05%`）。
- **透明安全披露**：该消融回合在早期一次线性关节空间回撤（linear joint-space retract）中记录到 1 次 `19.9 mm` 的保守肘部包络球擦碰（conservative elbow-sphere graze），实际机械臂肘部轴线仍位于机身真实蒙皮外 `+60.1 mm` 处；后续迭代将通过分段路径插值消除该包络裕量回撤擦碰。

---

## 4. 真实物理仿真与 5 mm 稀疏 TSDF 点云可视化展示

### 4.1 真实物理仿真与 5 mm 稀疏 TSDF 动态预览（`H·DeepSeek`，2026-12-05）

> 完整 1080p 30fps 无闪烁高清演示视频（H.264 `Main@L4.0`，`14.31 MB`）请点击：[`demo_m5_floor_fix_tsdf.mp4` (Release `v0.1.0`)](https://github.com/MasterToycode/ScanHarness/releases/download/v0.1.0/demo_m5_floor_fix_tsdf.mp4)

![Isaac Sim 6.2 真实物理仿真与 Open3D 5mm 稀疏 TSDF 实时同屏重建动态预览](https://raw.githubusercontent.com/MasterToycode/ScanHarness/020803e/docs/assets/demo_preview.gif)

*图 3：真实物理仿真与 5 mm 稀疏 TSDF 实时生长同屏动态预览。左屏为 Isaac Sim 6.2.0 中 Carter+UR10e 围绕 NASA X-57 执行 A\* 避障与零穿模扫描的 100% 真实物理回放；右屏为同步生长的 Open3D 5 mm 稀疏 TSDF 点云与相机轨迹（53/53 有效视角、92.1% R@2cm、165,763 点、0 次穿模、自主 `STOP_NO_PROGRESS`）。*

### 4.2 5 mm 稀疏 TSDF 多视角点云重建与 Direct VLM 对比图版

![5 mm 稀疏 TSDF 多视角重建与 Direct VLM 对比图版](https://raw.githubusercontent.com/MasterToycode/ScanHarness/020803e/docs/assets/fig3_pointcloud_plate.png)

*图 4：5 mm 稀疏 TSDF 点云多视角科研图版（按 GT 表面误差着色）。(a) 等轴测全局视图，完整还原主翼、分布式推进吊舱、翼尖螺旋桨与尾翼；(b) 机身与尾翼侧视图；(c) 机身与机翼底面（`-Z`）仰视图；(d) 同尺度 `ScanHarness` 与无 Harness `Direct VLM` 并排对比，清晰呈现 Direct VLM 在翼尖、螺旋桨与尾翼区域的大面积缺失。*

---

## 5. 算力、软件环境与资源消耗说明

- **本地硬件平台**：单卡 **NVIDIA GeForce RTX 5070 Ti（16 GB VRAM）**（Windows 工作站，本地全物理仿真 + 实时 TSDF 融合）
- **仿真与运行环境**：**NVIDIA Isaac Sim 6.2.0** + **Python 3.12** + Open3D（依赖清单见仓库 [`requirements.txt`](https://github.com/MasterToycode/ScanHarness/blob/v0.1.0/requirements.txt)）
- **工程质量与离线可复现性**：仓库 `v0.1.0`（`main` @ `020803e`）内置 **2,057 项无 Isaac Sim 依赖的单元测试**（`python -m unittest discover -s tests -q` 全量通过，耗时约 133 秒，0 失败 / 0 错误），无需 GPU 仿真器即可完整验证空间记忆、规划策略、动作契约与门控逻辑。
- **单回合实测耗时与 Token 消耗**：
  - `H·Greedy`（`lift = 0.45 m`，0-VLM 纯几何消融）：单回合 `58.8 min`，**`0` 次 VLM 调用**，`0` tokens（获得 40 个有效视角，但仅覆盖 `2/4` 象限）。
  - `H·GPT-6Astra`（`lift = 0.45 m`，`n=2`）：单回合 `53.0–57.7 min`，`30–32` 次 VLM 调用，`0.91M–0.97M` tokens（仅 20–22 个视角即完成 `4/4` 象限环绕）。
  - `H·DeepSeek`（`lift = 0.45 m`）：单回合 `113.7 min`，`71` 次 VLM 调用，`1.93M` tokens（获得 53 个有效视角并自主收敛终止）。

---

## 6. 自评得分点

对照《2026 年课程作业评分标准》五个维度，本阶段（`v0.1.0`）核心自评得分点如下：

| 评分维度（满分） | 自评核心亮点与支撑证据 |
| :--- | :--- |
| **过程性迭代（30 分）** | 完成从基线原型到零穿模具身 Harness 的完整工程演进；以规范的语义化版本发布首个里程碑 **`v0.1.0`**，并于 2026-12-06 补齐 `H·Greedy`（0-VLM）公平消融形成完整四组双消融闭环（最新代码快照 `020803e`），配套 2,057 项全量通过的单元测试，并在独立开发分支 `feat/m5-nav-guard-tsdf` 持续推进 `v0.2.0` 优化。 |
| **技术深度与创新（30 分）** | 提出五层解耦的具身扫描 Harness：无物体语义先验的 `GenericSpatial` + `CoarseToFinePolicy`、严格 5 动作 VLM 工具契约、Fail-Closed 防早停门控 `CompletionGateV2` 以及零泄露 `offline_eval`；**四组双消融**同时验证 `+Harness`（**`+71.0 pp` / 4.9× Voxel、`+72.3 pp` / 6.2× TSDF**）与 `+VLM`（**仅需一半视点数跳出 `2/4` 象限局部极小，`Back -X` 提升 `+29.7~+33.5 pp`**），52,165 物理步全程 0 穿模。 |
| **项目完整性与复现性（20 分）** | 独立公开 GitHub 仓库 [`MasterToycode/ScanHarness`](https://github.com/MasterToycode/ScanHarness)，MIT 开源协议，提供 `requirements.txt`、清晰运行脚本、可离线一键运行的 2,057 项单元测试、以及带确定性随机种子（`seed=0`）的 100k GT 评测与 400k 整机净空审计流水线。 |
| **报告质量（15 分）** | 结构清晰、数据全部来自 2026-12-05 实测审计报告，包含课程 6 项要求完整映射表、定量对比与受控消融表、3 张 300 DPI 出版级科研图表（系统架构、基准对比、多视角点云图版）、无闪烁内嵌动态预览、完整算力/Token 消耗统计，并诚实披露 `lift = 0.65 m` 消融中的保守包络擦碰问题。 |
| **Demo 与展示效果（5 分）** | 报告与仓库主页均内嵌无闪烁实时扫描动态预览 GIF，GitHub Release `v0.1.0` 附带 100% 真实物理回放的 1080p 30fps H.264 `Main@L4.0` 分屏视频 [`demo_m5_floor_fix_tsdf.mp4`](https://github.com/MasterToycode/ScanHarness/releases/download/v0.1.0/demo_m5_floor_fix_tsdf.mp4)，同步呈现机器人避障扫描全过程、5 mm 稀疏 TSDF 实时生长曲线与最终收敛指标。 |

---

## 7. 迭代日志、局限性与下一阶段计划（`v0.2.0` Roadmap）

### 近期迭代日志
- **2026-12-06（`020803e`）**：补齐 **`H·Greedy`（0-VLM 纯几何规则，Fair v3）** 完整实验并形成四组双消融闭环（52,165 物理步全程 0 穿模）；升级图 2 为四组双消融与 `H·Greedy` vs `H·DeepSeek` TSDF 剖面对比图；修复 Release `v0.1.0` 演示视频编码与单帧 Open3D 伪影（`H.264 Main@L4.0 30fps`，`14.31 MB`）并新增无闪烁动态预览 GIF。
- **2026-12-05（`v0.1.0` / `ba1087a`）**：发布独立公开仓库 `MasterToycode/ScanHarness` 首个里程碑，完成 NASA X-57 零穿模主基准（`H·GPT-6Astra`、`D·GPT-6Astra`、`H·DeepSeek`）及 `lift = 0.65 m` 夹具高度消融，通过 2,057 项无仿真单元测试。

### 局限性与 `v0.2.0` Roadmap
`v0.1.0` 是本项目首个公开可复现里程碑，当前仍存在以下改进方向，将在 **`v0.2.0`** 中持续迭代并同步更新：

1. **合并导航安全护栏与在线 TSDF 升级分支**：将本地在研分支 `feat/m5-nav-guard-tsdf` 中的增强导航避障与关节回撤分段碰撞检测合并至 `main`，彻底消除高位夹具（`lift = 0.65 m`）线性回撤时的保守包络擦碰风险。
2. **多种子统计显著性与跨模型扩展**：对 `H·GPT-6Astra`、`H·DeepSeek` 及更多开源/闭源 VLM 后端扩展多随机种子（`n ≥ 3`）重复实验，进一步降低方差并量化 Token 效率曲线。
3. **跨物体与多尺度泛化验证**：在保持 `GenericSpatial` 零语义先验的前提下，将测试资产从 NASA X-57 拓展至多类复杂工业件与室内非刚性/多部件目标，全面验证具身扫描 Harness 的跨场景泛化能力。
