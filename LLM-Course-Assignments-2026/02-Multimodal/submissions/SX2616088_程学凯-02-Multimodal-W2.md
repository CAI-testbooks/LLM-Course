# 方向 02 · 多模态视觉语言助手 —— 第 2 周进度：基座推理链路与核心功能

| 项目 | 内容 |
|---|---|
| 提交方式 | 小组共同完成，每周提交一份独立进度文档 |
| 小组成员 | 黄帅、程学凯、谭益豪 |
| 每人贡献 | 黄帅：环境与版本锁定；程学凯：抽样核对与评分规则；谭益豪：三类输入链路实现 |
| 提交人 | SX2616088 程学凯 |
| 周次 | 第 2 周（阶段一 · 核心功能） |
| 进度截止 | 2026-12-01 |
| 小组代码仓库 | https://github.com/Yun-hshs/sglang-vlm-budget |
| 固定版本 | https://github.com/Yun-hshs/sglang-vlm-budget/tree/phase1-v1.0.0 |

> 本周在 W1 清洗后的数据上打通基座模型的高清单图、编号多图与短视频推理链路，只验证工程可行性与冒烟正确率，不报告正式分数

---

## 1. 环境与版本锁定

| 项目 | 版本 / 参数 |
|---|---|
| 基座模型 | `Qwen/Qwen2.5-VL-7B-Instruct` |
| 模型 revision | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| 显卡 | 单张 RTX 5090（小组服务器） |
| 精度 | BF16 |
| 计算后端 | PyTorch SDPA Math 后端 |
| PyTorch | 2.13.0+cu130 |
| Transformers | 5.12.1 |
| Python | 3.12 |
| 其他 | Linux、支持 Blackwell 的 NVIDIA 驱动、FFmpeg（含 libx264） |

安装与启动入口：

```bash
cd 02-Multimodal/phase1-assistant
pip install 'torch==2.13.0' 'torchvision==0.28.0' --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-baseline.txt
python -m pytest -q                      # 3 项单元测试通过
CUDA_VISIBLE_DEVICES=0 bash scripts/run_baseline.sh
```

模型来源两条路线：自动从 Hugging Face 下载，或 `bash scripts/fetch_modelscope.sh` 从 ModelScope 下载并核对权重 SHA-256 与配置 Git blob ID。下载前预留约 17 GB 权重空间；本次 5 个权重分片与 9 个配置文件核对全部通过。

## 2. 每人贡献

| 成员 | 本周实际完成的工作 | 对应仓库证据 |
|---|---|---|
| 黄帅 | 确定 PyTorch 2.13.0+cu130 与 CUDA 版本组合，冻结基座 revision `cc59489...` | `requirements-baseline.txt`、`configs/model-shards.json` |
| 程学凯 | 逐行核对 24 条抽样记录，实现 ChartQA relaxed accuracy 评分规则，确定失败计入分母的统计口径 | `vl_assistant/scoring.py`、`tests/test_scoring.py`、`reports/baseline-smoke/` |
| 谭益豪 | 实现高清图、编号多图、视频按时间取帧三类输入链路，完成流式接口与逐题结果记录 | `vl_assistant/infer.py`、`scripts/run_baseline.sh`、`reports/baseline-smoke/media-predictions.jsonl` |

## 3. 三类输入链路实现

| 输入类型 | 处理方式 | 记录内容 |
|---|---|---|
| 高清单图 | 保留原始图，配置像素上限；模型处理器按配置做网格对齐缩放 | 原始尺寸、实际网格、处理后尺寸 |
| 编号多图 | 按上传顺序编号图 1 / 图 2，构造需要跨图对照才能答对的题 | 图片顺序、各图尺寸、提问 |
| 短视频 | PyAV 解码，按时间均匀取帧，保留取帧时间戳；原生视频张量送入 Qwen 处理器 | 采样时间、帧数（默认最多 30 秒、16 帧） |

图像方向校正、RGB 转换与 PNG 编码统一在所有策略前执行；视频以时间顺序用例验收，不纳入 ChartQA 分数。

## 4. 冒烟验收结果（2026-11-23）

24 条抽样记录逐条核对原始 Parquet 行的问答、子集、尺寸与媒体哈希。

| 验证项 | 成功生成 | 正确 |
|---|---:|---:|
| ChartQA human | 4/4 | 3/4 |
| ChartQA augmented | 4/4 | 2/4 |
| ChartQA 合计 | 8/8 | 5/8（62.5%） |
| 自制高清图、多图与短视频 | 3/3 | 3/3 |

三个原创用例的实际输出：

| 用例 | 输入 | 模型答复 |
|---|---|---|
| 高清单图 | 1920×1080 自制图表 | `40` |
| 双图问答 | 两张高清图，跨图差值 | `30` |
| 短视频 | 4 秒双色视频，16 帧 | `Red` |

显存：ChartQA 组与媒体组的 PyTorch peak allocated 分别为 **16,838 MiB** 与 **25,060 MiB**（非整卡占用）。`generation_s` 为 GPU 同步包围的生成耗时，包含视觉编码与生成阶段，不含输入预处理。

## 5. 评分口径（本周固定，后续沿用）

- ChartQA relaxed accuracy：数值答案 5% 相对误差容限，真值为 0 时要求数值等于 0；
- 百分数转换为对应小数，非数值答案去首尾空白并忽略大小写后精确匹配，支持多个参考答案；
- 失败请求计入分母；短视频等原创样例单独记录，不并入 ChartQA 分数。

## 6. 本周问题与处理

| 问题 | 处理方式 |
|---|---|
| 多卡可见时推理入口可能选中非预期 GPU | 脚本默认只暴露物理 GPU 0，多卡可见时直接报错；用 `CUDA_VISIBLE_DEVICES=1` 显式切换 |
| PyTorch 2.13 native JIT 在缺 Python 开发头文件的服务器上失败 | 启动脚本关闭 native JIT，稳定跑基线 |
| 批量高分辨率输入显存风险 | 本次只验证两张高清图同请求，批量预算留待后续按显存调整 |
