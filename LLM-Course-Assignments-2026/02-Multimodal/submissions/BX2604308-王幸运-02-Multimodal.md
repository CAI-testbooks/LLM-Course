# 面向遥感影像跨域语义分割的多尺度参数高效微调方法研究

**王幸运 · BX2604308 · 02-Multimodal（图形图像及多模态）**

[项目代码](https://github.com/Wanglucky0921/MosaicTune-v2) · [实验版本 d6239c2](https://github.com/Wanglucky0921/MosaicTune-v2/tree/d6239c230e84ce84017877e90c74963006f9e785) · [完整指标与逐类 IoU](https://github.com/Wanglucky0921/MosaicTune-v2/blob/d6239c230e84ce84017877e90c74963006f9e785/docs/results/oem-geo-v1.csv)

## 1. 研究问题与结论

同类地物在不同地区的纹理、成像尺度和周边环境可能不同。模型从一个地区迁移到另一个地区时，如何在冻结大部分主干参数的前提下，兼顾道路等细长地物和水域、农田等大面积地物？本项目从两个角度检验这一问题。

- **不接触目标域影像时**，在低秩投影基础上加入多尺度特征混合，目标域平均交并比（mIoU）从 64.46% 提高至 **65.62%**。
- **可使用无标注目标域影像时**，在相同主干上引入查询加权，mIoU 从标准 DACS 的 64.49% 提高至 **66.24%**。水体分割改善明显，农田分割仍有退化。

两组训练能使用的数据不同。以下在各组内部比较方法，避免把接触目标域影像带来的差异归因于单一模块。

## 2. 模型与训练方法

```mermaid
flowchart TD
  I[遥感影像] --> B["DINOv2-L 主干"]
  B --> T["Transformer 层：冻结注意力与前馈网络"]
  T --> A["层后低秩投影与多尺度适配"]
  S["阶段内共享的多尺度空间运算"] --> A
  A --> F["适配后的图像特征"]
  F --> H["Mask2Former 分割头"]
  H --> O["像素级地物类别图"]
```

**多尺度适配。** 每个 Transformer 层后加入低秩投影，同一阶段的适配器共享多尺度空间运算。训练时更新适配器、分割头及部分 LayerNorm 参数。仅保留低秩投影的版本作为域泛化对照，用于考察多尺度混合的增量作用。

**目标域伪标签。** 无监督域适应采用 DACS。指数移动平均教师模型为无标注的目标域影像生成伪标签，再与源域真值混合训练。对于混合图中仅受目标伪标签监督的类别，根据教师查询的类别概率和掩码覆盖程度调整分类损失权重。统一权重对照将相同的总权重均分给这些类别，用于区分权重总量和分配方式的影响。

## 3. 数据与评估协议

采用 OpenEarthMap 的自定义地理划分 **OEM-Geo-v1**，按八类地物评估。源域验证集用于验证，目标测试集包含 **19 个地区的 81 张影像**。各组固定随机种子为 0，统一评估第 20,000 步的学生模型。

| 任务 | 训练数据 | 控制条件 |
| --- | --- | --- |
| 域泛化（DG） | 仅带标注的源域影像 | 比较仅低秩投影与完整模型 |
| 无监督域适应（UDA） | 带标注的源域影像和无标注目标域影像 | 三组共享主干及第 4,000 步预热检查点 |

## 4. 消融结果与分析

各项指标单位为 %。mIoU 为各类交并比的均值，mAcc 为平均类别准确率，aAcc 为总体像素准确率，mF1 为各类 F1 的均值。

| 任务 | 实验设置 | mIoU | mAcc | aAcc | mF1 |
| --- | --- | ---: | ---: | ---: | ---: |
| DG | 仅低秩投影 | 64.46 | 75.85 | 81.58 | 75.91 |
| DG | MosaicTune-v2 完整模型 | **65.62** | **76.45** | **82.10** | **76.51** |
| UDA | 标准 DACS | 64.49 | 75.33 | 81.83 | 75.80 |
| UDA | DACS + 统一权重 | 65.40 | 76.47 | 81.90 | 76.51 |
| UDA | DACS + 查询加权 | **66.24** | **76.75** | **82.40** | **77.41** |

**多尺度混合改善了哪些类别？** DG 完整模型的 mIoU 提高 **1.16 个百分点**。水体 IoU 从 78.20% 提高到 84.59%，农田从 80.22% 提高到 83.29%。道路由 65.99% 降至 65.62%，说明平均指标的提升没有覆盖所有细长地物。

**查询加权的收益有多大？** UDA 查询加权相对标准 DACS 提高 **1.74 个百分点**，相对统一权重提高 **0.84 个百分点**。水体 IoU 从标准 DACS 的 76.80% 提高到 85.32%，农田则从 82.08% 降到 80.68%。差值以 CSV 中未舍入的数据计算。

## 5. 目标域预测对比

每张图从左至右依次为原始影像、人工标注、对照方法、改进方法。下列 IoU 为单图类别指标，和上表的全测试集指标分开统计。[影像、标注来源与许可](https://github.com/Wanglucky0921/MosaicTune-v2/blob/d6239c230e84ce84017877e90c74963006f9e785/THIRD_PARTY.md#分割示例)。

### DG · 乌兰巴托居民区

![乌兰巴托居民区，低秩投影与完整模型对比](https://raw.githubusercontent.com/Wanglucky0921/MosaicTune-v2/d6239c230e84ce84017877e90c74963006f9e785/docs/results/oem-ulaanbaatar_31.png)

右上区域的草地较少被误判为裸地，草地 IoU 从 52.99% 提高到 61.27%。

### UDA · 波兰西里西亚水岸

![西里西亚水岸，标准 DACS 与查询加权对比](https://raw.githubusercontent.com/Wanglucky0921/MosaicTune-v2/d6239c230e84ce84017877e90c74963006f9e785/docs/results/oem-slaskie_38.png)

查询加权减轻了左下方水域被误判为草地的问题，水体 IoU 从 70.96% 提高到 98.21%。这一案例对汇总结果影响较大。去掉这张影像后，在其余 80 张影像上，查询加权相对标准 DACS 的 mIoU 优势缩小至 **0.55 个百分点**。

### DG · 菲律宾 Baybay 村道

![Baybay 村道，低秩投影与完整模型对比](https://raw.githubusercontent.com/Wanglucky0921/MosaicTune-v2/d6239c230e84ce84017877e90c74963006f9e785/docs/results/oem-baybay_53.png)

两种方法均能识别横穿村庄的主路，道路 IoU 从 71.00% 提高到 72.27%。这个局部改善与全测试集道路 IoU 略降同时存在。

### UDA · 波兰波德拉谢农田

![波德拉谢农田，查询加权后误分为草地的区域增加](https://raw.githubusercontent.com/Wanglucky0921/MosaicTune-v2/d6239c230e84ce84017877e90c74963006f9e785/docs/results/oem-podlaskie_4.png)

查询加权后，右下方更多农田被分为草地，农田 IoU 从 91.96% 降至 73.81%。后续可按类别检查教师置信度与伪标签正确率的关系，分析错误监督是否被放大。

## 6. 复现与局限

1. 参考[安装与检查](https://github.com/Wanglucky0921/MosaicTune-v2/blob/d6239c230e84ce84017877e90c74963006f9e785/README.md#安装与检查)配置 Linux、Python 3.10、PyTorch 2.7.1、CUDA 12.8 及含编译算子的 MMCV 2.1.0。数据集和预训练权重需另行准备。
2. 按[数据准备说明](https://github.com/Wanglucky0921/MosaicTune-v2/blob/d6239c230e84ce84017877e90c74963006f9e785/README.md#外部文件)运行 `python tools/prepare_openearthmap.py`，使用相同地区清单。训练配置见[消融实验目录](https://github.com/Wanglucky0921/MosaicTune-v2/tree/d6239c230e84ce84017877e90c74963006f9e785/projects/mosaic_ablation)。
3. 对照[训练与评估命令](https://github.com/Wanglucky0921/MosaicTune-v2/blob/d6239c230e84ce84017877e90c74963006f9e785/README.md#openearthmap)恢复相应检查点，用 `tools/test_openearthmap_standard.py` 输出总体、逐类及分地区结果。可对照[完整指标与逐类 IoU](https://github.com/Wanglucky0921/MosaicTune-v2/blob/d6239c230e84ce84017877e90c74963006f9e785/docs/results/oem-geo-v1.csv)复核。

本次结果限于单个随机种子和自定义地理划分。尚未统计多次运行的方差，也未在等可训练参数预算下分离各模块贡献。项目提供遥感图像分割的训练、评估和静态可视化，未提供交互式视觉语言问答演示。
