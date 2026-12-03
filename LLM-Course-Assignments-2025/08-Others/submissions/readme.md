# 多模态脑电信号图像生成系统

本项目实现了一个基于脑电信号（EEG）的多模态图像生成系统，能够从EEG信号中提取特征并重建相应的视觉刺激。系统采用分层注入策略和渐进式模态融合，实现了对EEG信号的深度理解和高质量的图像重建。

## 🎯 模型架构

![](./picture/model.png)

> **模型架构说明**：系统包含三个核心模块：EEG特征提取器、多模态扩散先验模型和分层注入图像生成器。EEG信号首先通过专门设计的编码器提取特征，然后分别送入5个独立的扩散先验模型（对应图像、文本和三个尺度的超像素特征），生成对应的CLIP嵌入。这些嵌入通过IP-Adapter分层注入到Stable Diffusion XL中，在不同网络深度融合不同模态的特征。

## ✨ 效果展示

![origin](./picture/origin.jpeg)![few](./picture/few.jpeg)![middle](./picture/middle.jpeg)![large](./picture/large.jpeg)![generate](./picture/generate.png)

> **图像说明**：从左上依次是原始图像，few级别超像素图，middle级别超像素图，large级别超像素图，最终生成图像。

## 🚀 快速部署

### 环境配置

bash

```
# 创建并激活conda环境
conda create -n eeg2img python=3.9
conda activate eeg2img

# 安装依赖
pip install -r requirements.txt

# 安装PyTorch（根据CUDA版本选择）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```



### 数据集下载

1. **Things-EEG2 数据集**
   - 图像数据：https://osf.io/jum2f/files/osfstorage
   - 脑电信号数据：https://osf.io/anp5v/files/osfstorage
2. **预训练模型权重**
   - Stable Diffusion XL：`sd_xl_base_1.0.safetensors`（[HuggingFace](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)）
   - IP-Adapter权重：`ip-adapter_sdxl_vit-h.safetensors`（[HuggingFace](https://huggingface.co/h94/IP-Adapter)）
3. **EEG编码器参考实现**
   - 本项目使用的EEG编码器基于以下工作实现：[EEG_Image_decode](https://github.com/ncclab-sustech/EEG_Image_decode)

### 路径配置

根据你的实际文件路径修改以下配置文件：

1. **主要配置文件位置**：

   - `arg.py`：主要训练和生成参数
   - `train.py`：训练脚本中的路径设置
   - `generate.py`：生成脚本中的路径设置

2. **需要修改的关键路径**：

   python

   ```
   # 数据路径
   data_path = "你的/数据/路径/Preprocessed_data_250Hz"
   superpixel_base_path = "你的/超像素/路径/processed_images"
   
   # 模型路径
   sd_model_path = "你的/模型/路径/sd_xl_base_1.0.safetensors"
   ip_adapter_weight_path = "你的/适配器/路径/ip-adapter_sdxl_vit-h.safetensors"
   
   # 输出路径
   output_dir = "你的/输出/路径/outputs"
   ```

   

### 运行流程

#### 步骤1：数据预处理

bash

```
# 提取CLIP特征
python clip_feature_extractor.py \
    --data_path 你的/数据/路径 \
    --output_path 你的/输出/路径/clip_features \
    --batch_size 32
```



此步骤将原始图像和文本数据转换为CLIP嵌入特征，用于后续训练。

#### 步骤2：模型训练

bash

```
# 训练多模态扩散模型
python train.py \
    --data_path 你的/数据/路径 \
    --clip_feature_path 你的/特征/路径 \
    --output_dir 你的/模型/保存/路径 \
    --epochs 100 \
    --batch_size 16 \
    --learning_rate 1e-4
```



训练过程将同时优化EEG编码器和5个扩散先验模型。

#### 步骤3：图像生成

bash

```
# 生成图像
python generate.py \
    --eeg_data 测试/EEG/数据 \
    --model_path 训练好的/模型/路径 \
    --sd_model_path SDXL/模型/路径 \
    --ip_adapter_path IP-Adapter/路径 \
    --output_dir 生成/图像/保存/路径 \
    --mode all  # 可选: separate, fused, progressive
```



## 📁 项目结构

text

```
code/
├── subject_layers/        # 被试特定层
├── ATMS_retrieval.py     # EEG时序建模模块
├── masking.py           # 掩码策略
│
├── clip_feature_extractor.py  # CLIP特征提取器
├── dataset.py              # 数据加载器
├── train.py               # 训练脚本
├── generate.py           # 生成脚本
├── unet.py                 # 扩散先验模型
├── args.py                 # 参数配置
├── util.py                  # 辅助工具
├── loss.py                 # 损失函数模块
│
├── requirements.txt      # 依赖包列表
└── README.md           # 项目说明文档
```



### 部分模块详细说明

#### 1. EEG编码器相关

- **subject_layers/**: 包含针对不同被试的个性化适配层
- **ATMS_retrieval.py**: 实现基于注意力的EEG时序特征提取
- **masking.py**: EEG信号的掩码策略，增强模型鲁棒性

#### 2. `unet.py` - 扩散先验模型

- **diffusion_prior**: 以EEG为条件向量生成SDXL模型预训练空间中的CLIP向量的UNet Prior

#### 3. 核心脚本

- **clip_feature_extractor.py**: 处理原始数据，提取CLIP特征供训练使用
- **dataset.py**: 统一的EEG-图像-文本数据集加载器
- **train.py**: 多模态扩散模型训练主程序
- **generate.py**: 支持分离生成、联合生成和渐进生成的图像生成脚本

## 🔧 技术特点

### 多模态融合策略

1. **分层注入**: 不同模态特征在UNet的不同层级注入，实现精细化控制
2. **渐进融合**: 支持从简单到复杂的模态组合，增强可解释性
3. **权重自适应**: 根据不同模态的重要性动态调整融合权重

### 生成模式

- **分离生成**: 评估每个模态的独立贡献
- **联合生成**: 多模态特征融合生成最优结果
- **渐进生成**: 展示模态累积的效果变化

## 📊 性能指标

| 指标    | 值    | 说明                                      |
| :------ | :---- | :---------------------------------------- |
| FID ↓   | 88.03 | Frechet Inception Distance                |
| IS ↑    | 31.41 | Inception Score                           |
| LPIPS ↓ | 0.684 | Learned Perceptual Image Patch Similarity |
| SSIM ↑  | 0.217 | Structure Similarity Index Measure        |

## 🙏 致谢

- 感谢 [Things-EEG2](https://osf.io/2rzjq/) 数据集提供者
- 感谢 [Stability AI](https://stability.ai/) 开源的 Stable Diffusion XL
- 感谢所有为本项目提供灵感和代码基础的开发者

------


