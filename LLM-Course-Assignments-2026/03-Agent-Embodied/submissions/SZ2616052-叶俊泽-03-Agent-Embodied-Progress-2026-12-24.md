# ScanHarness 阶段进度更新：三件外部开源复杂件基准突破与机制消融（2026-12-24）

> **方向 03：智能体及具身智能综合大作业 — 迭代进度更新**  
> **学号**：`SZ2616052` · **姓名**：叶俊泽 · **日期**：2026-12-24  
> **独立代码仓库**：[MasterToycode/ScanHarness (`main`)](https://github.com/MasterToycode/ScanHarness/tree/main) · [本次 README 更新 PR #3](https://github.com/MasterToycode/ScanHarness/pull/3)  
> **关联 Release**：[v0.2.0-preview](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.2.0-preview) · [v0.1.0 公开基线](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)

> **开源与论文边界说明**：本报告仅汇报最新公开结果、可视化对比与实验分析。因相关论文尚未发表、实验矩阵仍在补齐，最新核心研究代码、内部提示词、评分权重及原始运行清单暂不公开；独立仓库保留了完整的 `v0.1.0` 公开基线与最新研究预览文档。

---

## 1. 持续迭代时间线（PR 记录可核验）

| 日期 | 阶段 / Pull Request | 核心工作与里程碑 |
| :--- | :--- | :--- |
| `2026-12-06` | [PR #127](https://github.com/CAI-testbooks/LLM-Course/pull/127) | 初版大作业提交（`v0.1.0` 移动底盘 NASA X-57 基准，2,057 项单测通过） |
| `2026-12-06` | [PR #131](https://github.com/CAI-testbooks/LLM-Course/pull/131) | 双消融闭环阶段总结与后续测试计划 |
| `2026-12-22` | [PR #201](https://github.com/CAI-testbooks/LLM-Course/pull/201) | 主提交升级（`H-v3` 固定 UR10e + 单轴转台精测站、五条件消融与视频直链） |
| `2026-12-22` | [PR #203](https://github.com/CAI-testbooks/LLM-Course/pull/203) | 后续工作路线图补充（WP1–WP5 与分阶段验收口径） |
| **`2026-12-24`** | **本 PR（最新进展）** | **扩展至 3 件外部开源复杂水密 CAD 资产统一基准 + `Obj 0` 空间表征×推理强度消融** |

---

## 2. 本轮核心成果总览

在上一阶段（`H-v3` 单一工业减速器壳体）的基础上，本轮完成了**三件外部开源复杂几何资产**的统一闭环实测（固定 UR10e + 单轴转台 + `DF-XEMA-D` 结构光相机，离线 1 mm TSDF 重建，300,000 均匀 GT 采样，**全程零在线真值泄漏**）：

### 宏观均值汇总（3 件外部开源物体，单次 `n=1`）

| 方法 | Full-GT R@1mm ↑ | Visible-GT R@1mm ↑ | 双向 Chamfer L1 ↓ | 物理碰撞 |
| :--- | ---: | ---: | ---: | ---: |
| `Direct-VLM`（纯视觉基线） | 53.39% | 60.17% | 5.423 mm | 0 |
| `Geo-Harness`（纯几何规划） | 60.54% | 68.16% | 4.594 mm | 0 |
| **`VLM-Harness (Ours)`** | **76.72%** | **85.43%** | **2.105 mm** | **0** |

> 相比 `Direct-VLM` 与 `Geo-Harness`，`VLM-Harness` 的完整点云 1 mm 召回均值分别提升 **`+23.3 pp`** 与 **`+16.2 pp`**，双向 Chamfer L1 误差分别降低 **`61.2%`** 与 **`54.2%`**，**全线物理零碰撞**。

![三物体宏观与逐物体量化对比](assets/progress_20261224/main_3obj_bars.jpg)

---

## 3. 逐物体量化结果与无硬门控自主停止验证

### 3.1 逐物体指标明细

| 外部开源物体 | 方法 | 有效帧 | Full-GT R@1mm ↑ | Vis-GT R@1mm ↑ | Full-GT R@2cm ↑ | Chamfer L1 ↓ | 终止行为 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`mars2020_wheel`** | `Direct-VLM` | 71 | 56.06% | 56.52% | 79.65% | 5.03 mm | `model_stop` |
| **`mars2020_wheel`** | `Geo-Harness` | 63 | 65.00% | 65.54% | 85.54% | 3.91 mm | `STOP_NO_PROGRESS` |
| **`mars2020_wheel`** | **`VLM-Harness`** | **145** | **84.38%** | **85.08%** | **96.53%** | **1.50 mm** | `STOP_BUDGET`（末步余 52 处未扫好区域，4.05 h） |
| **`tless_obj08`** | `Direct-VLM` | 43 | 39.20% | 58.70% | 67.41% | 9.27 mm | `model_stop` |
| **`tless_obj08`** | `Geo-Harness` | 44 | 44.64% | 66.56% | 67.90% | 8.32 mm | `STOP_NO_PROGRESS` |
| **`tless_obj08`** | **`VLM-Harness`** | **121** | **59.88%** | **84.88%** | **85.22%** | **4.00 mm** | 自主停止（2.25 h） |
| **`simjeb_bracket6`** | `Direct-VLM` | 34 | 64.92% | 65.28% | 96.15% | 1.97 mm | `model_stop` |
| **`simjeb_bracket6`** | `Geo-Harness` | 42 | 71.99% | 72.38% | 97.14% | 1.55 mm | `STOP_COMPLETE` |
| **`simjeb_bracket6`** | **`VLM-Harness`** | **109** | **85.89%** | **86.33%** | **99.38%** | **0.81 mm** | 自主停止（2.36 h） |

### 3.2 自主停止行为亮点（无外部硬帧数阈值）

- **`tless_obj08`（2.25 h，121 帧）**：深盲孔与窄槽未扫好区域清零后，智能体主动判断完成并停止。
- **`simjeb_bracket6`（2.36 h，109 帧）**：悬挑底拱与镂空耳孔扫净后自主停止。
- **`mars2020_wheel`（4.05 h，145 帧）**：末步仍有 52 处橙/红色未扫好区域，智能体**拒绝误停**并继续满预算深扫。

> 体现出“**该深扫时不误停、扫透时主动收手**”的闭环决策可靠性。

---

## 4. 三维点云重建与误差可视化

### 4.1 三件外部开源测试资产原貌与初始仿真视角

![三件外部开源资产原貌与仿真初始图](assets/progress_20261224/objects_origin.jpg)

- **`mars2020_wheel`**（NASA Science 3D Resources / JPL-Caltech，`560×560×329 mm`，可见 GT 上限 `99.18%`）：深腔轮辐内壁与圆环自遮挡。
- **`tless_obj08`**（BOP / T-LESS，`600×340×194 mm`，可见 GT 上限 `66.32%`）：四个高深径比盲孔与十字窄槽。
- **`simjeb_bracket6`**（MIT SimJEB，`640×379×221 mm`，可见 GT 上限 `99.45%`）：大面积悬挑底拱与镂空拓扑优化支架。

### 4.2 `mars2020_wheel` 三维斜视角误差同步对比

![mars2020_wheel 三维斜视角点云误差对比](assets/progress_20261224/mars2020_wheel_3d_viewer.jpg)

*同一相机视角与误差色标（绿 `≤0.5 mm`、青 `0.5–1.0 mm`、黄 `1–5 mm`、橙 `5–20 mm`、红 `>20 mm`）。`VLM-Harness` 显著填实轮毂深腔与辐条内壁漏扫红区（`R@1mm 84.38%`、`CD 1.50 mm`）。*

### 4.3 三件物体完整 1 mm TSDF 点云与同视角误差热图

![mars2020_wheel 完整点云与误差热图](assets/progress_20261224/mars2020_wheel_full.jpg)
*`mars2020_wheel`（顶视）：`Direct-VLM` 轮毂大面积空洞，`Geo-Harness` 轮缘内壁偏红，`VLM-Harness` 轮辐深腔完整转绿。*

![tless_obj08 完整点云与误差热图](assets/progress_20261224/tless_obj08_full.jpg)
*`tless_obj08`（顶视）：在外部可见上限仅 `66.32%` 的严苛条件下，四个深盲孔内壁从几乎全黑提升至 `Visible-GT R@1mm 84.88%`。*

![simjeb_bracket6 完整点云与误差热图](assets/progress_20261224/simjeb_bracket6_full.jpg)
*`simjeb_bracket6`（低斜仰视）：悬挑底拱与镂空耳孔连续完整，达到 `R@1mm 85.89%`、`R@2cm 99.38%`、`Chamfer L1 0.81 mm`。*

---

## 5. 机制消融：精细空间表征 vs. 模型重思考

在独立开发件 **`Obj 0`**（仅用于机理解析，不进入上述三物体泛化主表）上，完成五组「地图分辨率 × 推理思考强度」对照实验：

![Obj 0 空间表征精度与 VLM 思考强度消融](assets/progress_20261224/obj0_representation_ablation.jpg)

| 实验条件 | Full-GT R@1mm | 累计推理 Tokens | 核心发现 |
| :--- | ---: | ---: | :--- |
| `Direct-VLM · high` | 76.65% | 4,601 | 无结构化空间地图时依赖高强度推理 |
| `2 cm · off` | 73.46% | 838 | 粗图 + 关思考容易漏扫 |
| `2 cm · high` | 80.95% | 6,140 | 粗图条件下 `high` 比 `off` 赢 **`+7.49 pp`** |
| `2 mm · high` | 79.13% | 4,504 | 细图下重思考反诱发保守早停（132 帧） |
| **`2 mm · off (Ours)`** | **86.90%** | **408** | **曲线翻转：`off` 反赢 `high` `+7.77 pp`、领先 Direct `+10.25 pp`，省 token 约 `11×–15×`** |

> **关键机理**：当空间地图足够精细（2 mm 质量表征）时，三维规划从“靠强推理猜缺口”转化为直观空间读数；此时关闭重思考不仅显著降低推理成本，还能减少过度保守导致的提前停机（`2 mm · off` 采集 180 帧 vs. `2 mm · high` 132 帧）。

---

## 6. 当前局限与下一步计划

### 诚实边界

1. **单次探索性快照**：三物体主表当前为 `n=1` 仿真结果，尚无多随机种子方差棒。
2. **真机迁移待完成**：当前指标基于 Isaac Sim 同源仿真，不代表实体传感器噪声/反光/标定下的最终实机精度。
3. **效率与非等预算说明**：`VLM-Harness` 在深腔/复杂物体上主动采集了更多有效帧以换取毫米级完备度，后续将同步补齐更细的预算切面分析。
4. **开发件隔离**：`Obj 0` 仅用于机理解析，后续消融将直接迁移至外部开源物体。

### 下一步执行项

- **多随机种子重复实验（`n=3`）**：在三件外部开源物体上补充不同初始转台角重复试验，输出 `均值 ± 标准差`。
- **外部物体直接消融**：在开源几何族上补齐思考强度与关键模块去留消融。
- **物体库扩展与真机闭环**：扩展至 5–6 件非凸工业件，并推进实体 UR10e + 结构光相机小步闭环验证。
- **完整代码与协议发布**：论文发表并冻结实验协议后，向 [MasterToycode/ScanHarness](https://github.com/MasterToycode/ScanHarness) 补齐最新核心实现与复现脚本。

---

## 7. 课程考核对应与相关入口

- **关联主报告**：[PR #201](https://github.com/CAI-testbooks/LLM-Course/pull/201)（系统架构、五条件消融、H-v3 演示视频直链）
- **关联后续路线图**：[PR #203](https://github.com/CAI-testbooks/LLM-Course/pull/203)（WP1–WP5 规划）
- **独立仓库最新成果主页**：[MasterToycode/ScanHarness (`main`)](https://github.com/MasterToycode/ScanHarness/tree/main) · [PR #3](https://github.com/MasterToycode/ScanHarness/pull/3)
- **演示视频直链（1080p）**：[ScanHarness_H-v3_demo_2026-12-17.mp4 (21.8 MB)](https://github.com/MasterToycode/ScanHarness/releases/download/v0.2.0-preview/ScanHarness_H-v3_demo_2026-12-17.mp4)
