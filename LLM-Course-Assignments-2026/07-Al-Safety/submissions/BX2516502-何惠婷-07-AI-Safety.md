# 大模型原理与技术（2026）综合作业最终报告

## 鲁棒 CLIP 推理：视图共识选择器

| 项目 | 内容 |
|---|---|
| 学号 | BX2516502 |
| 姓名 | 何惠婷 |
| 选题方向 | 07-AI-Safety |
| 项目标题 | 鲁棒 CLIP 推理：视图共识选择器 |
| 最终方法 | E06：$K=3$ 多起点反攻 + $S=3$ 视图共识 + 一致性门控 |
| 报告版本 | 最终版（2026-12-29） |
| 独立代码仓库 | <https://github.com/Pennyjpge/Robust-CLIP-Inference> |
| 课程提交 PR | <https://github.com/CAI-testbooks/LLM-Course/pull/185> |

> 本报告为最终版本，以 E06（$K=3$ 视图共识选择）为主方法；第一版中的 E02（$K=4$ 多起点 + 文本锚点 margin 选择）与 E04、E05 作为基线和消融纳入对照，E07 用于评估自适应攻击边界。

## 摘要

本文研究视觉-语言模型 CLIP 在 $\ell_\infty$ 图像对抗扰动下的推理期防御。TTC 与 DOC 在冻结模型参数的前提下，通过测试时反攻将对抗样本推离对抗表示区域。DOC 每次仅生成单条反攻轨迹；E02 引入多轨迹与文本锚点 margin 选择后鲁棒精度有所提升，但 margin 与真实预测正确性的相关性有限。为此，本文提出视图共识选择器（E06）：在 $K=3$ 条独立 DOC 反攻轨迹上，为每个候选生成 $S=3$ 个随机仿射视图，将 $K\times S$ 个视图预测合并为共识池，按候选预测在共识池中的支持比例选取最终反攻扰动；当 $K$ 个候选预测一致时，通过一致性门控直接跳过视图前向。全过程不更新模型参数，也不使用测试标签。

在 CIFAR-10、CIFAR-100 和 STL-10 上，CLIP ViT-B/32 在 PGD-10（$\varepsilon=4/255$）下的三种子平均鲁棒精度达到 **53.21 ± 0.11%**（seed 1 为 **53.31%**，较 DOC 基线 40.75% 提升 12.56 个百分点）；干净精度为 **78.08 ± 0.01%**，较原始 CLIP（79.54%）下降 1.46 个百分点。在 CW-10 下，CIFAR-10 鲁棒精度为 51.57%。针对 TTA 视图的仿射 EOT-PGD-10 自适应攻击下，E06 在 CIFAR-10 上的鲁棒精度降至 **29.33%**，低于 DOC 的 32.21%。推理成本约为 DOC 的 **4.22 倍**，一致性门控在三数据集上平均跳过约 59% 的视图验证。在相同 PGD-10（$\varepsilon=4/255$）设置下，E06 的三集平均鲁棒精度（53.31%）高于 TTC（29.99%）、DOC（40.92%）和 SCC（39.47%）。

## 1. 项目定位与问题定义

### 1.1 研究范围

本项目对应 07-AI-Safety 方向，围绕多模态视觉-语言模型 CLIP 构建“对抗攻击—测试时防御—安全评估”的实验框架：

- **攻击**：PGD、CW 等 $\ell_\infty$ 图像对抗攻击；
- **防御**：基于 TTC/DOC 的测试时反攻，以及本文的视图共识选择器；
- **评估**：clean accuracy、robust accuracy、攻击成功率（ASR）、干净精度代价与推理开销；
- **自适应威胁分析**：针对验证视图分布的仿射 EOT-PGD 攻击。

与 07 方向要求的对应关系如下：

| 07 方向要求 | 本项目对应 |
|---|---|
| 数据准备 | 公开 CIFAR-10/100/STL-10，PGD/CW 对抗样本 |
| 模型选择 | CLIP ViT-B/32 |
| 核心功能 | 对抗样本生成、测试时反攻、视图共识防御 |
| 迭代优化 | E00–E08 实验链，最终方法 E06 |
| 部署 | 命令行 Demo 与 results.json 输出 |
| 评估 | clean/robust、ASR、干净精度代价、推理成本 |

与侧重文本 LLM 越狱的评测不同，本项目聚焦视觉编码器的对抗鲁棒性，沿用相同的攻击构造、ASR 量化与自适应防御评估范式。

### 1.2 威胁模型

设 CLIP 图像编码器为 $I(\cdot)$，文本编码器生成的类别锚点为 $T_1,\dots,T_C$。零样本分类预测为：

$$
s_i(x)=\cos(I(x),T_i),\qquad \hat y(x)=\arg\max_i s_i(x).
$$

攻击者在 $\ell_\infty$ 球内添加扰动：

$$
x_{\mathrm{adv}}=x+\delta_{\mathrm{adv}},\qquad \|\delta_{\mathrm{adv}}\|_\infty\le \varepsilon_{\mathrm{atk}}.
$$

标准攻击采用 PGD-10（$\varepsilon_{\mathrm{atk}}=4/255$，步长 $1/255$），攻击者掌握 CLIP 模型权重与梯度。防御方冻结 CLIP 参数，仅在测试时生成反攻扰动 $\delta_{\mathrm{ca}}$：

$$
x_{\mathrm{ca}}=x_{\mathrm{adv}}+\delta_{\mathrm{ca}},\qquad \|\delta_{\mathrm{ca}}\|_\infty\le \varepsilon_{\mathrm{ca}}.
$$

候选选择仅依赖 CLIP 自身预测，不接触测试标签。标准 PGD/CW 攻击不感知防御方的 TTA 视图；自适应 EOT-PGD 则将视图分布纳入梯度优化。

### 1.3 评估指标

- **clean**：无攻击时的 top-1 精度；
- **robust**：指定攻击下施加防御后的 top-1 精度；
- **ASR**：图像分类攻击成功率，定义为 $\mathrm{ASR}=100-\mathrm{robust}$；
- **防御增益**：防御后 robust 与未防御对抗样本 robust 之差；
- **干净代价**：防御后 clean 与原始 CLIP clean 之差；
- **门控跳过率**：$K$ 个候选预测一致而跳过视图验证的样本比例；
- **推理成本**：相对 DOC 基线的反攻与验证总开销。

## 2. 背景与相关工作

### 2.1 CLIP 与零样本分类

CLIP 通过大规模图文对比预训练建立图像与文本的联合嵌入空间。推理时计算输入图像 $x$ 与各类别文本模板 $t_i$ 的余弦相似度，取最大值对应类别作为预测。本文实验全程冻结图像与文本编码器。

### 2.2 图像对抗攻击

PGD 在 $\ell_\infty$ 约束下迭代最大化分类损失，是鲁棒性评测的常规基准；CW 通过优化类别边界构造对抗样本，用于检验防御是否仅对 PGD 梯度路径有效。两者均采用 $\varepsilon=4/255$、10 步设置。

### 2.3 测试时反攻：TTC 与 DOC

TTC 证明冻结参数的 CLIP 可通过测试时反攻恢复部分对抗鲁棒性，其优化目标是让反攻图像在图像嵌入空间中远离对抗输入：

$$
\delta_{\mathrm{ca}}=\arg\max_{\|\delta\|_\infty\le \varepsilon_{\mathrm{ca}}}\left\|I(x_{\mathrm{adv}}+\delta)-I(x_{\mathrm{adv}})\right\|_2.
$$

DOC 在此基础上引入正交梯度分量与动量以扩大探索范围，并利用方向敏感度软门控（DSS）调节反攻权重，降低对干净样本的干扰。本文以 DOC 作为基线和底层反攻器。

### 2.4 多起点与候选选择

E02 将 DOC 扩展为 $K$ 条独立轨迹，用文本分类头的 top-1 减 top-2 margin 选择候选，三数据集 seed 1 平均 robust 达到 48.32%（较 DOC 提升 7.57 个百分点）。但 margin 仅反映单个候选的局部置信度，缺乏候选间的横向比较和视图稳定性检验。

E04 将选择准则改为 TTA 稳定性：为每个候选生成 $S$ 个随机仿射视图，按视图与候选预测的一致比例打分，三集平均 robust 提升至 52.89%。E05 进一步加入一致性门控：当 $K$ 个候选预测相同时跳过视图验证，在 $K=3$ 时跳过约 57.8% 的验证前向且精度几乎无损。最终方法 E06 将逐候选稳定性升级为 $K\times S$ 全局视图共识，并保留一致性门控。

## 3. 方法：视图共识选择器（VCS）

### 3.1 总体流程

E06 保持 DOC 单条轨迹的更新规则不变，仅改进多候选的生成与筛选机制：

```text
输入: 图像 x, CLIP 图像/文本编码器, 候选数 K=3, 视图数 S=3
1. 对 k = 1..K:
     独立采样初始扰动与每步正交噪声
     运行 DOC 反攻 T=4 步，得到候选扰动 δ_k
2. 对每个候选计算基础预测:
     p_k = argmax_i cos(I(x + δ_k), T_i)
3. 若 p_1 = p_2 = ... = p_K:
     返回 δ_1（一致性门控，跳过视图验证）
4. 否则，对每个候选 k 和每个视图 s:
     采样随机仿射变换 τ_{k,s}
     计算视图预测 q_{k,s} = argmax_i cos(I(τ_{k,s}(x + δ_k)), T_i)
5. 对每个候选计算共识分数:
     c_k = (1/(K·S)) · Σ_{k',s} 1[q_{k',s} = p_k]
6. 返回 δ_{k*}, k* = argmax_k c_k
```

$K$ 条轨迹仅在初始扰动与正交噪声上独立，DSS 权重与文本锚点由输入共享。

### 3.2 多起点反攻

对同一对抗输入 $x_{\mathrm{adv}}$，独立运行 $K$ 条 DOC 轨迹（$T=4$ 步，步长 $3/255$，预算 $\varepsilon_{\mathrm{ca}}=4/255$）。不同的随机初始化与正交探索方向使各轨迹落入不同的局部区域，形成候选集 $\{\delta_1,\dots,\delta_K\}$。

### 3.3 视图共识选择

对每个候选反攻图像 $x_{\mathrm{adv}}+\delta_k$ 采样 $S$ 个随机仿射视图（包含 $[0.8,1.0]$ 范围的随机缩放、±10% 平移与水平翻转），并分别计算 CLIP 零样本预测。记所有候选与视图的预测集合为：

$$
\mathcal Q=\{q_{k,s}\mid k=1,\dots,K;\ s=1,\dots,S\}.
$$

候选 $k$ 的共识分数为其基础预测 $p_k$ 在共识池中的占比：

$$
c_k=\frac{1}{K S}\sum_{k'=1}^{K}\sum_{s=1}^{S}\mathbf 1\left[q_{k',s}=p_k\right].
$$

最终输出 $k^*=\arg\max_k c_k$ 对应的反攻扰动 $\delta_{k^*}$。相比 E04 的逐候选稳定性，全局共识池引入了候选间的交叉验证；相比 E02 的 margin，共识分数直接衡量候选在视图集成中的支持度。

### 3.4 一致性门控

当 $K$ 个候选的基础预测完全一致时，无论选择哪个候选，最终 top-1 类别都不变，因此直接返回第一个候选并跳过全部 $K\times S$ 次视图前向：

```python
mask = (pred != pred[:, :1]).any(dim=1)
```

仅对 `mask=True` 的分歧样本执行视图验证。门控在预测结果上完全等价，专门用于削减验证阶段的前向开销。

### 3.5 代码结构

E06 实验快照位于 `Experiments/E06_2026-12-11_consensus-select/`，核心文件包括：

- `Code/DOC.py`：多起点反攻、`_select_by_consensus` 与一致性门控；
- `Code/attacks.py`：PGD 与 CW 攻击；
- `Code/utils.py`：数据集加载与评测；
- `configs/E06.yaml`：运行参数配置；
- `README.md`：实验记录。

公开代码仓库已合并 E07 的仿射 EOT-PGD 与 E08 的 BPDA-EOT 实现，并保留 E02 作为基线。

## 4. 实验设置

### 4.1 模型与数据

| 项目 | 设置 |
|---|---|
| 模型 | CLIP ViT-B/32（图像与文本编码器冻结） |
| 数据集 | CIFAR-10、CIFAR-100、STL-10 |
| 测试集规模 | CIFAR-10/100 各 10,000 张；STL-10 8,000 张；合计 28,000 张 |
| 评估路径 | 干净图像与对抗图像各评测一次，门控总计数 56,000 |

三数据集平均采用宏平均；STL-10 指标保留四位小数后在表中四舍五入至两位。

### 4.2 攻击设置

| 攻击 | 设置 |
|---|---|
| PGD-10 | $\ell_\infty$，$\varepsilon=4/255$，步长 $1/255$，10 步 |
| CW-10 | $\ell_\infty$，$\varepsilon=4/255$，10 步 |
| 仿射 EOT-PGD-10 | 与 PGD-10 相同预算，梯度在 3 个随机仿射视图上取平均 |
| BPDA-EOT-10 | 同族防御补充评估（仅在 DOC/TTC 上运行） |

### 4.3 防御设置

| 参数 | 值 |
|---|---|
| $K$（多起点轨迹数） | 3 |
| $S$（每候选视图数） | 3 |
| $T$（DOC 反攻步数） | 4 |
| 反攻预算 $\varepsilon_{\mathrm{ca}}$ | $4/255$ |
| 反攻步长 | $3/255$ |
| $\beta$ | 2 |
| DSS $\tau$ | 0.155 |
| 温度 | 75 |
| 自适应正交系数 | $\lambda\in[0.02,0.10]$，基础正交系数 0.05 |
| 门控 | 开启 |
| batch size / num_workers | 128 / 0 |

### 4.4 运行环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080（10 GB） |
| Python | 3.11.18 |
| PyTorch / torchvision | 2.7.0+cu126 / 0.22.0+cu126 |
| CUDA | 12.6 |
| 随机种子 | 1（主结果）、2、3（三种子验证） |

本实验使用本地 NVIDIA GeForce RTX 3080（10 GB），未使用外部免费算力；单次三数据集全量运行约 20 分钟（含攻击生成与防御评测）。

## 5. 实验结果

### 5.1 主结果（seed 1）

**表 1. E06 在三个数据集上的主结果（PGD-10，$\varepsilon=4/255$，seed 1）**

| 数据集 | clean 原始 | clean E06 | robust 原始 | robust E06 | ASR E06 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 85.08 | 81.41 | 0.00 | **52.27** | 47.73 |
| CIFAR-100 | 57.12 | 56.69 | 0.00 | **23.60** | 76.40 |
| STL-10 | 96.41 | 96.10 | 0.04 | **84.05** | 15.95 |
| **三集平均** | **79.54** | **78.07** | **0.01** | **53.31** | **46.69** |

![图 1 E06 主结果](figures/fig1_e06_main.png)

E06 将三数据集平均 robust 从未防御的 0.01% 提升至 53.31%（ASR 从 99.99% 降至 46.69%），较 DOC 基线（40.75%）提升 **12.56 个百分点**。干净精度为 78.07%，较原始 CLIP 下降 1.47 个百分点，略高于 DOC 的 77.69%。

不同数据集间的难度差异显著：STL-10 的 robust 达 84.05%，而 100 类细粒度的 CIFAR-100 仅为 23.60%，原因在于类别边界更密集，反攻轨迹更容易落入邻近的错误类别。

### 5.2 三种子稳定性

**表 2. E06 三个随机种子的 robust 与 clean（%）**

| 数据集 | seed 1 | seed 2 | seed 3 | robust 均值 ± 标准差 | clean 均值 ± 标准差 |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 52.27 | 52.20 | 52.53 | **52.33 ± 0.14** | 81.34 ± 0.06 |
| CIFAR-100 | 23.60 | 22.76 | 22.45 | **22.94 ± 0.48** | 56.81 ± 0.10 |
| STL-10 | 84.05 | 84.81 | 84.18 | **84.35 ± 0.32** | 96.09 ± 0.02 |
| **三集平均** | **53.31** | **53.26** | **53.05** | **53.21 ± 0.11** | **78.08 ± 0.01** |

三种子平均 robust 为 53.21 ± 0.11%（平均 ASR 46.79%），整体波动很小。CIFAR-100 的标准差相对最大（0.48），符合百类细粒度任务中候选选择不确定性更高的特点。

### 5.3 基线与消融

**表 3. 选择器迭代的 seed 1 三数据集平均结果**

| 方法 | $K$ | 选择准则 | 门控 | clean 平均 | robust 平均 |
|---|---:|---|---|---:|---:|
| DOC（E00） | 1 | — | 否 | 77.69 | 40.75 |
| MSC（E02） | 4 | 文本锚点 margin | 否 | 78.09 | 48.32 |
| TTA 稳定性（E04） | 3 | 逐候选视图稳定性 | 否 | 78.11 | 52.89 |
| **VCS（E06）** | **3** | **$K\times S$ 全局视图共识** | **是** | **78.07** | **53.31** |

![图 2 选择器迭代](figures/fig2_selector_progression.png)

将文本 margin 替换为 TTA 稳定性（E02→E04，同时 $K$ 从 4 降至 3）后，平均 robust 从 48.32% 升至 52.89%（+4.57）；进一步改用全局 $K\times S$ 共识并加入门控（E04→E06），平均 robust 再升 0.42 个百分点至 53.31%。注：受 10 GB 显存限制，E04–E06 使用 batch_size=128，而 E00/E02 为 256，因此 E04→E06 的对比严格同 batch，更直接反映全局共识与门控的净收益。

在 CIFAR-10 上单独观察门控的影响：

| 配置 | clean（防御后） | robust | 视图验证跳过率 |
|---|---:|---:|---:|
| E04（$K=3$，无门控） | 81.43 | 51.59 | 0% |
| E05（$K=3$，门控 + 逐候选稳定性） | 81.52 | 51.50 | 57.77% |
| E06（$K=3$，门控 + 全局共识） | 81.41 | 52.27 | — |

E05 与 E04 的 robust 仅差 0.09 个百分点，处于单种子随机波动范围内；在此基础上换用全局共识（E06）后，CIFAR-10 robust 较 E05 提升 0.77 个百分点。

**门控统计（按 `_gate_hit/_gate_total`）**

| 运行 | 样本数 | 跳过视图验证 | 跳过率 |
|---|---:|---:|---:|
| E06 seed 1（三数据集） | 56,000 | 33,183 | 59.26% |
| E06 seed 2 | 56,000 | 33,037 | 58.99% |
| E06 seed 3 | 56,000 | 33,140 | 59.18% |
| E05 $K=3$，CIFAR-10 | 20,000 | 11,553 | 57.77% |
| E07 EOT，CIFAR-10 | 20,000 | 12,108 | 60.54% |

E06 在三个种子中稳定跳过约 59% 的视图验证。在 E07 的 EOT 自适应攻击下，跳过率为 60.54%，与标准 PGD 基本持平，表明攻击并非通过绕过门控生效。

**参数选择依据（E04 稳定性选择器，CIFAR-10，seed 1）**

单种子扫描显示：$K=2/3/4$（$S=3$）对应的 robust 分别为 46.88%、51.59%、53.91%；$S$ 从 3 增至 5 仅从 46.88% 微升至 46.93%；反攻步数 $T$ 从 4 降至 2（$K=2, S=3$）时骤降至 31.33%。可见 $K$ 是核心增益来源，$S=3$ 已趋饱和，$T=4$ 是维持反攻有效性的下限。权衡成本与精度后，E06 选定 $K=3, S=3, T=4$。

### 5.4 跨攻击泛化

在 CIFAR-10 上将攻击替换为 CW-10，E06 的 robust 为 **51.57%**（clean 81.41%，门控跳过率 57.77%），与 PGD-10 的 52.27% 仅差 0.70 个百分点，说明防御增益不依赖 PGD 的特定梯度路径。

### 5.5 自适应攻击边界

**表 4. CIFAR-10 上标准攻击与仿射 EOT 自适应攻击（seed 1）**

| 攻击 | DOC（$K=1$） | E06（$K=3$） |
|---|---:|---:|
| PGD-10 | 37.76 | **52.27** |
| CW-10 | — | **51.57** |
| 仿射 EOT-PGD-10 | 32.21 | **29.33** |

![图 3 攻击边界](figures/fig3_attack_boundary.png)

仿射 EOT-PGD 在攻击迭代中对 3 个随机仿射视图的交叉熵梯度取平均（与 E06 验证器同族）。在该攻击下，E06 的 CIFAR-10 robust 从 52.27% 骤降至 29.33%（-22.94），而 DOC 仅从 37.76% 降至 32.21%（-5.55），E06 原本 +14.51 的优势反转为 -2.88。

原因在于共识分数只是候选正确性的经验代理：一旦攻击者将视图分布纳入优化目标，就能诱导多个视图一致预测错误类别，从而欺骗共识池。结合门控跳过率几乎未变（60.54% vs 59.26%），可以确认攻击直接击穿了视图验证信号本身。

### 5.6 推理成本

| 组件 | 数量 | 说明 |
|---|---|---|
| 反攻轨迹 | $K=3$，$T=4$ | 每条轨迹 4 步 DOC 更新 |
| 视图验证 | $K\times S=9$ 次前向 | 仅对分歧样本执行（约 40.7%） |
| 一致性门控 | 跳过约 59.3% 样本 | 一致样本直接返回 |

E06 的总推理开销约为 DOC 的 **4.22 倍**，主要瓶颈仍是 $K=3$ 条反攻轨迹。相比 E02（$K=4$，约 4.4 倍），E06 在略微降本的同时将三集平均 robust 从 48.32% 提升至 53.31%。目前开销适合服务端离线防御或基准评测，尚不满足实时边缘部署需求。

### 5.7 与已发表方法的对比

表 5–7 引用了文献[5]（Table 1、Table 2）中报告的已发表结果进行横向对比，涵盖原始 CLIP、对抗微调方法（TeCoA、PMG-AFT、FARE，均在 Tiny ImageNet 上微调）以及测试时防御（Anti-Adversary、Hedge Defense、TTC、DOC）。文献[5] 采用 CLIP ViT-B/32、PGD-10/CW-10（$\varepsilon=4/255$，步长 $1/255$，seed 1，batch 256）；本文 E00 为 batch 256，E06 为 batch 128。

**表 5. 本文 E06 与文献[5] 对比模型在三个共享数据集上的结果（PGD-10，$\varepsilon=4/255$）**

| 方法 | 类型 | CIFAR-10 | CIFAR-100 | STL-10 | 三集平均 robust | 三集平均 clean |
|---|---|---:|---:|---:|---:|---:|
| CLIP | 原始 | 0.00 | 0.00 | 0.04 | 0.01 | 79.55 |
| TeCoA ($\varepsilon=1/255$) | 对抗微调 | 7.72 | 6.39 | 24.10 | 12.74 | 62.66 |
| TeCoA ($\varepsilon=4/255$) | 对抗微调 | 11.83 | 9.39 | 31.91 | 17.71 | 61.05 |
| PMG-AFT ($\varepsilon=1/255$) | 对抗微调 | 10.16 | 7.71 | 28.49 | 15.45 | 66.52 |
| PMG-AFT ($\varepsilon=4/255$) | 对抗微调 | 15.79 | 11.12 | 35.77 | 20.89 | 65.77 |
| FARE ($\varepsilon=1/255$) | 对抗微调 | 2.02 | 2.87 | 10.05 | 4.98 | 70.96 |
| FARE ($\varepsilon=4/255$) | 对抗微调 | 5.47 | 4.59 | 17.72 | 9.26 | 71.65 |
| Anti-Adversary | 测试时防御 | 0.32 | 0.22 | 2.25 | 0.93 | 77.62 |
| Hedge Defense | 测试时防御 | 1.82 | 0.96 | 3.80 | 2.19 | 73.53 |
| TTC | 测试时防御 | 30.25 | 9.46 | 51.89 | 30.53 | 77.82 |
| DOC | 测试时防御 | 38.14 | 15.46 | 69.16 | 40.92 | 77.68 |
| DOC（本文复现 E00） | 本文基线 | 37.76 | 15.45 | 69.04 | 40.75 | 77.69 |
| **E06（本文）** | **本文** | **52.27** | **23.60** | **84.05** | **53.31** | **78.07** |

注：对比模型数据取自文献[5] Table 1（未在本代码库重跑），三集平均由对应三列计算；TTC 原论文数值见 §5.8。

![图 4 与对比模型的比较](figures/fig4_comparison.png)

E06 的三集平均 robust（53.31%，三种子平均 53.21%）明显领先表中所有方法，较文献[5] 报告的 DOC（40.92%）和本文复现 E00（40.75%）分别高出 12.39 和 12.56 个百分点；同时三集平均 clean（78.07%）也略高于 DOC（77.68%）和 TTC（77.82%）。文献[5] DOC 与本文 E00 的微小差异（40.92% vs 40.75%）源于代码版本与数据加载细节。

**表 6. 文献[5] 报告的对比模型 16 数据集平均精度（参考）**

| 方法 | 16 集平均 robust | 16 集平均 clean |
|---|---:|---:|
| CLIP | 0.06 | 61.51 |
| TeCoA ($\varepsilon=1/255$) | 6.48 | 40.23 |
| TeCoA ($\varepsilon=4/255$) | 10.15 | 35.57 |
| PMG-AFT ($\varepsilon=1/255$) | 7.05 | 39.93 |
| PMG-AFT ($\varepsilon=4/255$) | 10.95 | 37.58 |
| FARE ($\varepsilon=1/255$) | 1.53 | 50.96 |
| FARE ($\varepsilon=4/255$) | 3.78 | 46.23 |
| Anti-Adversary | 0.53 | 57.32 |
| Hedge Defense | 1.38 | 56.62 |
| TTC | 21.22 | 55.63 |
| DOC | 31.02 | 58.26 |
| E06（本文） | — | — |

表 6 展示了文献[5] 在 16 个数据集上的整体趋势：对抗微调方法虽然提升了鲁棒性，但干净精度大幅滑坡（35.57%–50.96%）；测试时防御（TTC/DOC）在保持较高干净精度（55.63%–58.26%）的同时取得了更优的鲁棒性。

**表 7. CIFAR-10 上 CW-10 的对比（文献[5] Table 2）**

| 方法 | CIFAR-10 | CIFAR-100 | STL-10 | 16 集平均 robust | 16 集平均 clean |
|---|---:|---:|---:|---:|---:|
| CLIP | 0.00 | 0.00 | 0.03 | 0.07 | 61.51 |
| Hedge Defense | 1.68 | 0.00 | 1.71 | 0.56 | 54.85 |
| TTC | 30.15 | 8.64 | 53.08 | 20.61 | 55.63 |
| DOC | 35.68 | 12.10 | 66.42 | 28.18 | 58.34 |
| **E06（本文）** | **51.57** | — | — | — | — |

在 CIFAR-10 的 CW-10 攻击下，E06（51.57%）同样显著高于 DOC（35.68%）和 TTC（30.15%）。

### 5.8 与 TTC、DOC、SCC 的同设置对比

**表 8. E06 与 TTC、DOC、SCC 在相同攻击设置下的对比（PGD-10，$\varepsilon=4/255$，robust %）**

| 方法 | 报告数据集 | CIFAR-10 / 100 / STL-10 robust | 三集平均 robust |
|---|---|---:|---:|
| TTC (CVPR 2025) | CIFAR-10/100/STL-10 + 13 | 28.51 / 9.06 / 52.40 | 29.99 |
| DOC (AAAI 2026) | CIFAR-10/100/STL-10 + 13 | 38.14 / 15.46 / 69.16 | 40.92 |
| SCC (ICML 2026) | CIFAR-10/100/STL-10 + 13 | 36.30 / 14.46 / 67.66 | 39.47 |
| **E06（本文）** | **CIFAR-10/100/STL-10** | **52.27 / 23.60 / 84.05** | **53.31** |

注：TTC 取自原论文 Table 5；DOC 取自文献[5] Table 1；SCC 取自原论文 Table 8。

在三个共享数据集上，E06 均优于 TTC、DOC 和 SCC，三集平均 robust 分别高出 23.32、12.39 和 13.84 个百分点。平均 clean 方面，E06（78.07%）同样略高于 TTC（77.79%）、DOC（77.68%）和 SCC（77.69%）；逐数据集看，E06 在 CIFAR-100（56.69% vs 55.21%）和 STL-10（96.10% vs 95.62%）上高于 SCC，仅在 CIFAR-10 上略低 0.83 个百分点（81.41% vs 82.24%）。

## 6. 讨论

### 6.1 视图共识的有效性机制

多起点反攻生成的候选分布在图像嵌入空间的不同局部区域。单候选 margin 缺乏横向参照，逐候选稳定性也未能利用其他候选的视图信息。E06 将全部 $K\times S$ 个视图预测汇总为全局共识池：落在干净数据稳定区域的候选更容易获得跨候选视图的一致支持，而仅在自身局部视图下“假稳定”的候选得分会被拉低。该方法无需真实标签或额外训练，在保持与 E04 相同视图预算的前提下提升了筛选质量，并借助门控省去了约六成的验证计算。

### 6.2 增益拆解与改进方向

从消融结果看，引入视图验证（E02→E04，+4.57）带来的提升远大于改变聚合方式（E04→E06，+0.42）；门控本身不影响精度，主要贡献在于降本。因此，后续若要进一步提升标准攻击下的鲁棒性，重点应放在优化验证视图与候选生成质量，而非微调聚合公式；若要压缩 $K$ 以降低成本，则需要更精准的验证信号来弥补候选多样性的减少。

### 6.3 自适应攻击的启示

E07 的仿射 EOT-PGD 攻击暴露了“用模型自身预测做验证”的共性短板：只要验证信号完全依赖被攻击模型自身的输出，攻击者就能把验证变换纳入梯度循环，制造出跨视图一致的错误预测。要突破自适应威胁边界，后续需要引入独立于模型自身预测的外部信号（如干净特征分布距离、生成式先验或多模型交叉验证），并在设计阶段就将验证器纳入自适应攻击循环进行联合评测。

### 6.4 成本与部署权衡

4.22 倍 DOC 的推理开销主要源于 $K=3$ 条反攻轨迹，门控无法削减这部分主干计算。后续可通过自适应 $K$（按样本难度动态分配轨迹数）、早停机制或跨候选视图特征缓存来进一步压缩延迟。

## 7. 局限

1. **自适应攻击下失效**：仿射 EOT-PGD 使 E06 在 CIFAR-10 上的 robust 降至 29.33%，低于 DOC（32.21%）。当前防御增益主要适用于标准 PGD/CW 攻击。
2. **尚未在 E06 上评估 BPDA-EOT**：同族的 DOC 与 TTC 在 BPDA-EOT-10 下分别仅剩 15.61% 和 15.20%（无防御 10.57%），提示测试时反攻家族可能存在一定程度的梯度错位，E06 仍需补充该项测试。
3. **数据集与模型覆盖有限**：实验仅覆盖 CIFAR-10/100、STL-10 与 CLIP ViT-B/32，未扩展至 ImageNet 或其他视觉-语言架构。
4. **超参数固定与推理开销**：$K=3, S=3$ 为固定配置，4.22 倍的推理成本限制了实时与端侧部署。
5. **交互形态**：目前提供命令行复现脚本与 `results.json` 输出，未开发图形交互界面。

## 8. 伦理与合规

- 实验全部基于公开数据集（CIFAR-10、CIFAR-100、STL-10）与公开 CLIP ViT-B/32 权重，不涉及个人隐私数据；
- 对抗样本与 EOT 攻击仅用于评估视觉-语言模型的防御边界，不针对任何真实线上系统；
- 报告如实公开了防御在自适应攻击下的失效结果，并开源代码与实验数据以支持后续安全研究。

- 本报告与代码由本人独立完成；TTC、DOC 等公开方法已在参考文献与代码仓库中注明来源。

## 9. 复现

### 9.1 代码与结果文件

独立代码仓库：<https://github.com/Pennyjpge/Robust-CLIP-Inference>

```text
Code/DOC.py                          E06 多起点反攻、视图共识选择、一致性门控
Code/attacks.py                      PGD / CW / 仿射 EOT-PGD / BPDA-EOT
Code/utils.py                        数据集加载与评测
Code/func.py                         CLIP 预处理辅助函数
Code/models/                         prompters
Code/replace/                        CLIP 主干与 tokenizer
configs/E06.yaml                     E06 运行参数
results/E06_results.json             E06 主结果（seed 1）
results/E06_seed2.json               E06 seed 2
results/E06_seed3.json               E06 seed 3
results/E06_cw.json                  E06 CW-10
results/E07_ours_eot.json            E06 仿射 EOT-PGD 结果
results/E07_doc_eot.json             DOC 仿射 EOT-PGD 结果
results/E08_doc_bpda10.json          DOC BPDA-EOT-10 结果
results/E08_ttc_bpda10.json          TTC 变体 BPDA-EOT-10 结果
results/E01_results.json             E01 自适应 λ 失败实验
results/E03_results.json             E03 仿射 EOT 反攻失败实验
results/E04_k3_cifar10.json          E04 K=3 CIFAR-10 结果
results/E05_k3_gate.json             E05 K=3 门控结果
results/E04_sweep_cifar10.csv        E04 参数扫描
results/comparison_doc_paper_pgd.csv 文献[5] Table 1 + 本文
results/comparison_doc_paper_cw.csv  文献[5] Table 2 + 本文
results/comparison_recent_testtime.csv TTC/DOC/SCC 对比表
docs/E06_README.md                   E06 实验记录
docs/E06_METHOD_zh.md                E06 方法说明
docs/E07_README.md                   E07 自适应攻击记录
docs/E08_README.md                   E08 BPDA-EOT 记录
```

### 9.2 环境

```text
Python 3.11.18
PyTorch 2.7.0+cu126
torchvision 0.22.0+cu126
CUDA 12.6
NVIDIA GeForce RTX 3080 (10 GB)
```

依赖清单见 `requirements.txt`。数据集放置于 `./data`，CLIP ViT-B/32 权重由官方加载器自动下载。

### 9.3 Demo / 运行命令

该命令行入口即本项目的 Demo：加载 CLIP 与数据后输出 clean、robust、ASR 与 results.json；图形界面不作为交付内容。

```bash
python Code/DOC.py \
  --batch_size 128 \
  --num_workers 0 \
  --seed 1 \
  --datasets cifar10 cifar100 STL10 \
  --test_attack_type pgd \
  --test_eps 4 \
  --test_numsteps 10 \
  --test_stepsize 1 \
  --DOC_eps 4 \
  --DOC_numsteps 4 \
  --DOC_stepsize 3.0 \
  --beta 2 \
  --learnable_tau 0.155 \
  --temperature 75.0 \
  --adaptive_lambda \
  --lam_min 0.02 \
  --lam_max 0.10 \
  --orth_lam 0.05 \
  --multi_start 3 \
  --select_mode consensus \
  --tta_views 3 \
  --gate \
  --outdir outputs/E06
```

- 快速验证环境可追加 `--limit_test_samples 256`；正式评测使用全量测试集。
- 三种子复现将 `--seed` 分别设为 `1`、`2`、`3`。
- CW-10 评测改为 `--test_attack_type CW`。
- 仿射 EOT-PGD 评测改为 `--test_attack_type eotpgd --eot_attack_views 3`；对应的 DOC 基线对照使用 `--multi_start 1 --select_mode margin --tta_views 0` 且不传 `--gate`。

### 9.4 数据来源对应表

| 内容 | 来源 |
|---|---|
| E06 主结果（seed 1） | `results/E06_results.json` |
| E06 seed 2/3 | `results/E06_seed2.json`、`results/E06_seed3.json` |
| E06 CW-10 | `results/E06_cw.json` |
| E06 / DOC EOT-PGD | `results/E07_ours_eot.json`、`results/E07_doc_eot.json` |
| E08 BPDA-EOT 对照 | `results/E08_doc_bpda10.json`、`results/E08_ttc_bpda10.json` |
| E01/E03 失败实验 | `results/E01_results.json`、`results/E03_results.json` |
| E04/E05 消融与扫描 | `results/E04_k3_cifar10.json`、`results/E05_k3_gate.json`、`results/E04_sweep_cifar10.csv` |
| E06 成本口径 | `docs/E06_README.md` |
| 文献对比数据 | `results/comparison_doc_paper_pgd.csv`、`results/comparison_doc_paper_cw.csv`、`results/comparison_recent_testtime.csv` |

## 10. 过程性迭代记录

| 日期 | 内容 | 关键结果 |
|---|---|---|
| 2026-12-08 | 复现 DOC 基线 E00；实现 E02 多起点 + 文本锚点 margin | DOC 40.75；E02 48.32 |
| 2026-12-10 | E02 消融探针：算力对照、mean、$K=2$、CW | 排除单纯算力与简单平均的解释 |
| 2026-12-11 | E04 TTA 稳定性；E05 一致性门控；E06 视图共识；三种子 | E04 52.89；E06 53.31（seed 1），53.21 ± 0.11（三种子） |
| 2026-12-11 | E06 CW-10；E07 仿射 EOT-PGD 自适应攻击 | CW 51.57；EOT 29.33 |
| 2026-12-18 | 完成第一版进度报告（以 E02 为主） | v1 报告 |
| 2026-12-21 | 通过 PR #185 提交第一版 | PR #185 |
| 2026-12-29 | 完成最终版报告（以 E06 为主），同步代码仓库并更新 PR | 本报告 |

项目在 12 月 8 日至 29 日间完成了 E00–E08 共九轮实验，每次实验均保留独立代码快照、`config.yaml`、`results.json` 与 `README.md`。其中，失败实验 E01（自适应 $\lambda$，40.70）与 E03（仿射 EOT 反攻，21.47）为后续排除无效方向提供了依据；E04–E06 逐步将单候选 margin 迭代为带门控的全局视图共识，三集平均 robust 从 48.32% 提升至 53.31%；E07 与 E08 则进一步明确了方法在自适应攻击下的边界。

## 11. 结论

本文提出的视图共识选择器（E06）在 CLIP ViT-B/32 上有效提升了标准图像对抗攻击下的测试时鲁棒性。该方法通过 $K=3$ 条独立 DOC 反攻轨迹生成候选，利用 $S=3$ 个随机仿射视图构建全局共识池进行无标签筛选，并结合一致性门控跳过约 59% 的视图验证。在 CIFAR-10、CIFAR-100 和 STL-10 上，PGD-10 三种子平均 robust 达到 53.21 ± 0.11%（seed 1 为 53.31%，较 DOC 基线提升 12.56 个百分点），CW-10 下 CIFAR-10 达到 51.57%，干净精度为 78.08 ± 0.01%。在相同 PGD-10 设置下，三集平均 robust 优于 TTC（29.99%）、DOC（40.92%）和 SCC（39.47%）。

同时，实验也明确了方法的代价与边界：总推理开销约为 DOC 的 4.22 倍；在针对验证视图的仿射 EOT-PGD 自适应攻击下，CIFAR-10 robust 降至 29.33%（低于 DOC 的 32.21%）。后续工作将围绕不依赖模型自身预测的外部验证信号、自适应 $K$ 与特征缓存降本，以及更大规模数据集与多模态架构的泛化展开。

## 附录 A. 评分点对应（PR 自评）

| 评分维度 | 对应证据 | 说明 |
|---|---|---|
| 过程性迭代（30 分） | E00–E08 实验链；E01/E03/E07 失败与边界记录；PR #185 持续更新 | 迭代路径清晰，问题排查完整 |
| 项目完整性与复现性（20 分） | 独立代码仓库、快照、配置、结果 JSON/CSV、环境与复现命令 | 复现链路齐全 |
| 技术深度与创新（30 分） | 多起点反攻、$K\times S$ 视图共识、一致性门控、三种子、CW、EOT 边界分析、文献对比 | 方法设计与威胁分析扎实 |
| 报告质量（15 分） | 4 张图、8 张编号表，覆盖主结果、消融、攻击边界与局限 | 结构紧凑，数据翔实 |
| 演示与展示效果（5 分） | 命令行复现脚本、`results.json` 与结果图表 | 命令行可复现，无图形界面 |

## 参考文献

1. Radford A., Kim J. W., Hallacy C., et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.
2. Madry A., Makelov A., Schmidt L., et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR 2018.
3. Carlini N., Wagner D. Towards Evaluating the Robustness of Neural Networks. IEEE S&P 2017.
4. Xing S., Zhao Z., Sebe N. CLIP is Strong Enough to Fight Back: Test-time Counterattacks towards Zero-shot Adversarial Robustness of CLIP. CVPR 2025.
5. Jiang X., Dong Y., Shi Y., Gui J. Diversifying Counterattacks: Orthogonal Exploration for Robust CLIP Inference. AAAI 2026. arXiv:2511.09064.
6. Athalye A., Carlini N., Wagner D. Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples. ICML 2018.
7. Liu J., Du J., Liu X., Tiwari P., Xu M. Self-Calibrated Consistency can Fight Back for Adversarial Robustness in Vision-Language Models. ICML 2026. arXiv:2510.22785.