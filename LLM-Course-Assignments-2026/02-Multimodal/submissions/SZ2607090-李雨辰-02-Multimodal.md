# 基于视觉语言大模型的道路交通场景理解与风险感知

**《大模型原理与技术》方向 02 实验报告（v1.0）**  
提交人：李雨辰（SZ2607090）  
项目成员：李雨辰（SZ2607090）、孙屹然（SZ2607049）、陈卓（SZ2607036）  
**独立代码仓库：**[traffic-scene-vqa](https://github.com/lyricheeee/traffic-scene-vqa)

[案例演示与结果截图](https://github.com/lyricheeee/traffic-scene-vqa/blob/main/docs/demo.md) · [本地启动说明](https://github.com/lyricheeee/traffic-scene-vqa#demo)

## 摘要

本报告采用 Qwen2.5-VL-3B-Instruct 在 SUTD-TrafficQA 上开展零样本交通视频问答实验。沿用 v0.2 的固定分层清单，六类题型各选 5 题，共涉及 30 段不同视频。针对稀疏选项导致的解析失败，v0.3 将非空选项连续编号，并将模型回答映射回原始索引。在每段视频抽取 4 帧的条件下，均匀抽帧（uniform）、前段密集抽帧（early）、分段运动峰值抽帧（motion）和事件峰值附近加密抽帧（event_peak）分别答对 11、13、12 和 11 题，准确率为 36.7%、43.3%、40.0% 和 36.7%。四组均成功处理全部题目，未出现解析失败。前段密集抽帧在本批样本上答对题数最多，但仅比次高策略多答对 1 题。案例核查还发现，选项正确并不保证模型给出的理由与画面一致。以上结果仅反映固定样本的答题表现，不能推断全量测试集成绩或真实事故概率。

**v1.0 结果：** 四策略事后投票答对 12/30 题，14 题四组均错。现有实测为零样本结果，未完成指令微调和扩样实测。

**v0.4 更新：** 增加同题配对检验、训练集隔离与 QLoRA 对照流程，见第 4.7 节。

关键词：视觉语言模型；交通视频问答；场景理解；事件推理；风险感知

**v0.2 相对 v0.1 的更新：** 获取与标注匹配的官方原始 MP4（按需抓取 30 段）并完成预检；新增固定分层选样；真实模型推理与两种抽帧策略的同题对照；更完整的评估字段（解析失败、耗时、显存、环境）；正确与错误案例的抽帧核查；Demo 实际运行截图。v0.1 的离线验证与数据接口保持兼容。

**v0.3 相对 v0.2 的更新：** 修复稀疏选项映射，增加两种内容感知抽帧策略和片尾解码容错，完成四策略同题对照与案例核查。

## 1 研究目标与任务定义

道路交通事件包含多个参与者及连续的行为变化，单张图像难以充分表达事件发生顺序。本项目将视频问答作为首个可检验任务：输入一段交通视频、一个问题与最多四个候选答案，系统按时间读取抽取的画面，输出一个选项及简短依据。针对事故归因、事件预测和反事实问题，提示词要求模型区分画面观察与推断，并表达证据不足的情况。

初步对照阶段（v0.3）在已有零样本基线上，检验选项重编号后是否仍出现解析失败，并在相同题目和帧数下比较四种抽帧策略的答题表现。该任务对应[课程方向 02](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/02-Multimodal/README.md)的数据准备、视频帧采样、复杂推理、部署与评估要求；涉及“继续训练或指令微调”的部分本轮尚未开展，在 6 节与 7 节明确列为待开展工作。

## 2 数据集与预处理

### 2.1 数据来源与版本

[SUTD-TrafficQA](https://github.com/sutdcv/SUTD-TrafficQA) 收录 10,080 段真实交通视频及 62,535 组问答，题型包括基础理解（U）、归因（A）、事件预测（F）、逆向推理（R）、反事实（C）和事故反思（I）。其官方标注为逐行 JSON 数组，每条记录包含 `record_id`、`vid_id`、`vid_filename`、`perspective`、`q_body`、`q_type`、四个候选项和答案索引共 11 列；部分候选项为空。正确答案由 0–3 的索引给出，而不是字母标签。实现依据[官方示例](https://github.com/sutdcv/SUTD-TrafficQA/blob/master/examples/annotation_sample.jsonl)及[读取脚本](https://github.com/sutdcv/SUTD-TrafficQA/blob/master/examples/jsonl_reader.py)。

| 内容              | 版本与来源                                                                                                                                                                  | 在系统中的用途                               |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| `R2_test.jsonl`   | [Zenodo 记录 7431011](https://zenodo.org/records/7431011)（2026-12-22 获取）                                                                                                | 问题、候选项、题型、视频文件名与标准答案     |
| 原始 MP4          | [项目下载入口](https://sutdcv.github.io/SUTD-TrafficQA/#/download) 的 Google Drive `raw_videos.zip`（约 12.8 GB，内含 `compressed_videos/<vid_filename>` 共 10,080 个 MP4） | 抽取真实画面并与标注配对                     |
| 模型权重          | ModelScope 的 `Qwen/Qwen2.5-VL-3B-Instruct` 镜像（两个 `.safetensors` 分片已按镜像给出的 SHA256 校验）                                                                      | 视觉语言推理                                 |
| 预提取 `.h5` 特征 | Zenodo 同一记录                                                                                                                                                             | 与本项目直接读取原始视频帧的路线不同，未使用 |

原始视频与完整标注**不进入**公开仓库；文档中只放汇总表、逐题预测文本与少量抽帧拼图。由于官方压缩包约 12.8 GB，本轮使用 HTTP Range 按需读取（`remotezip`）只下载固定选样所需的 30 个 MP4（共约 41 MB，脚本见 `tools/fetch_from_official_zip.py`），未下载整包。

### 2.2 数据预检

运行 `python prepare.py --annotations data/R2_test.jsonl --videos data/videos`，结果保存为 `outputs/preflight.json`（副本见仓库 `docs/preflight.json`）：

| 字段                      | 数值                                       | 说明                                                                             |
| ------------------------- | ------------------------------------------ | -------------------------------------------------------------------------------- |
| `questions`               | 6075                                       | `R2_test.jsonl` 中问答总数                                                       |
| `questions_with_video`    | 62                                         | 放入 30 段选样视频后，标注文件名与本地视频匹配的问答数（同一视频可对应多条问答） |
| `distinct_missing_videos` | 4081                                       | 本地尚缺的、被标注引用的不同视频数                                               |
| `by_q_type`               | U 3595、A 1625、R 299、F 223、C 185、I 148 | 全量 R2_test 的题型分布                                                          |

### 2.3 固定分层选样

v0.1 的评估脚本默认取“文件名匹配的前 N 条”，顺序依赖本地已有哪些视频。v0.2 改为固定清单：`select_sample.py` 按标注文件顺序遍历，对 `U/A/F/R/C/I` 六类题型依次各取前 5 条，并要求同批样本的视频文件名互不重复；选择只依赖标注顺序，不依赖本地已下载哪些视频。结果写入 `samples/v02_stratified30.json`（30 个 `record_id`、30 个不同视频，不含视频本身），可重复生成并校验一致。

| 题型 | 含义       | 选样 `record_id`（按标注顺序）   |
| ---- | ---------- | -------------------------------- |
| U    | 基础理解   | 17732、10972、23769、5792、9027  |
| A    | 事件归因   | 37485、27993、9253、10896、5080  |
| F    | 事件预测   | 41312、11638、229、2659、15875   |
| R    | 逆向推理   | 536、45715、32676、8379、9400    |
| C    | 反事实推理 | 10724、2690、14564、15558、47686 |
| I    | 事故反思   | 14066、41357、6783、3255、360    |

需要说明：该样本是确定性的分层样本而非随机抽样，每类只有 5 题，用于建立可核对的基线，不用于推断全量测试集准确率；按二项分布粗略估计，30 题上 33% 的观测准确率对应的 95% 置信区间约为 ±17 个百分点。`uniform` 与 `early` 两次运行的 `selection.json` 中 `record_ids` 与上述清单完全一致（已用脚本逐项断言）。

## 3 模型方法与系统结构

### 3.1 多模态系统架构

```mermaid
flowchart LR
    subgraph DATA["数据与输入"]
        A["R2_test.jsonl + 官方 MP4"] --> B["预检 prepare.py<br/>字段校验 / 文件名配对"]
        S["固定清单<br/>samples/v02_stratified30.json"] --> C["evaluate.py / app.py"]
        B --> C
        C --> D["ffprobe 时长 → 时间点<br/>ffmpeg 抽帧（≤960 宽）"]
        D --> E["PIL RGB 图像帧 + 时间标签<br/>问题 + 非空候选项（不含答案）"]
    end
    subgraph MODEL["Qwen2.5-VL-3B-Instruct（4-bit NF4，冻结权重）"]
        E --> V["视觉编码器<br/>动态分辨率图像分块"]
        V --> M["视觉-语言合并模块<br/>视觉 token 与文本对齐"]
        E --> T["文本提示 token"]
        T --> L["Qwen2.5-3B 语言解码器"]
        M --> L
        L --> O["输出：&lt;choice&gt;k&lt;/choice&gt;<br/>+ 简短可见依据"]
    end
    subgraph OUT["结果"]
        O --> P["parse_choice 解析<br/>校验选项非空"]
        P --> Q["predictions.jsonl / summary.json<br/>分题型准确率、耗时、显存"]
        P --> R["Gradio Demo<br/>回答 + 实际抽帧画面"]
    end
```

模型部分的内部结构示意如下（本轮未修改权重）：

```mermaid
flowchart TD
    F["视频帧 1…N（每帧 ≤512×28×28 像素，4-bit 模型）"] --> VE["Qwen2.5-VL 视觉编码器（ViT + 动态分辨率）"]
    VE --> MERGE["视觉-语言合并（MLP）"]
    TXT["系统约束 + 问题 + 候选项 + 每帧时间标签"] --> LLM["Qwen2.5-3B 解码器（LLM）"]
    MERGE --> LLM
    LLM --> ANS["确定性解码（do_sample=False，max_new_tokens=160）"]
```

### 3.2 抽帧策略

`ffprobe` 获取视频时长 \(T\) 后，取 \(N\) 帧的基础位置为 \(t_i = T \cdot (i+0.5)/N\)（`uniform`，均匀覆盖全片）；`early` 将归一化位置取平方，即 \(t_i = T \cdot ((i+0.5)/N)^2\)，使帧向视频前段集中。每帧用 `ffmpeg` 定位并缩放为不超过 960 像素宽的 JPEG（保留宽高比），按时间顺序输入模型；提示中为每帧标注时间（如“视频时间 0.75 秒：”），使模型知道帧的先后。

另两种策略通过相邻灰度帧的差分估计运动强度。motion 将视频分段，在各段选取运动峰值；event_peak 在全局运动峰值附近加密采样，并保留远端背景帧。运动峰值只表示画面变化较大，不一定对应事故发生时刻。

### 3.3 模型加载与推理配置

- 模型：`Qwen/Qwen2.5-VL-3B-Instruct`，`transformers` 4.57.6 的 `Qwen2_5_VLForConditionalGeneration` 与 `AutoProcessor`。
- 显存适配：8 GB 显存下使用 `bitsandbytes` 0.51.0 的 NF4 4-bit（`load_in_4bit=True`、`bnb_4bit_use_double_quant=True`、计算 dtype 为 `bfloat16`）。每帧图像像素上限 `max_pixels = 512×28×28 = 401,408`、下限 `256×28×28`，即每帧约 256–512 个视觉 token。
- 输入方式：抽帧以 PIL RGB 图像对象传入（避免 `qwen_vl_utils` 在 Windows 上解析 `file://` 路径的缺陷），每帧前附时间标签。
- 提示词：仅展示非空候选项，按顺序标为 A/B/C/D，要求第一行输出 `<choice>字母</choice>`，随后简述可见依据并说明不确定之处。提示中不包含标准答案。
- 解析：`parse_choice` 将字母映射回原始非空候选项索引，兼容首行单字母和旧数字格式。无法解析时计为答错并记录 `parse_failed`。生成设置为 `do_sample=False`、`max_new_tokens=160`。
- 目标检测/微调：本轮为零样本推理，未训练或微调任何参数；LoRA/指令微调属于后续版本。

### 3.4 评估口径与产物

`evaluate.py` 读取 `--selection-file` 指定的固定清单，逐题写出 `predictions.jsonl`（`record_id`、`filename`、`q_type`、`gold_index`、`predicted_index`、`parse_ok`、`raw_response`、`timestamps`、`elapsed_seconds`、`error`），运行结束后写 `selection.json` 与 `summary.json`。统计口径：

- `selected`：清单题数；`processed`：未发生处理异常（视频读取、抽帧、推理均成功）的题数；`failed = selected − processed`。
- `parse_failed`：成功处理但输出无法解析为有效非空选项的题数，计为答错且留在 `processed`。
- `accuracy_processed = correct / processed`；`accuracy_all_selected = correct / selected`（处理失败也进分母）。本轮 `failed = 0`，两者相同。
- `summary.json` 另含分题型统计、单题平均耗时（含抽帧与生成）、模型加载耗时、PyTorch 峰值已分配显存与运行环境。

### 3.5 交互界面与运行方式

`app.py` 基于 Gradio 6.17.3：上传 MP4、输入问题与（可选）候选项、选择抽帧数（1–8）与策略（`uniform` / `early` / `motion` / `event_peak`），点击“分析视频”后展示模型回答及**实际送入模型的全部画面**（带时间戳）。环境变量 `TRAFFIC_VQA_LOAD_IN_4BIT=1` 开启 4-bit，`TRAFFIC_VQA_MODEL` 可指定本地模型目录。Demo 与 `evaluate.py` 共用 `traffic_vqa` 中同一套抽帧、提示词、模型与解析代码，因此界面展示与批量评估的输入处理一致。

## 4 实验设置与结果

### 4.1 实验环境与命令

| 项目      | 配置                                                                                                                                                                                                       |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 硬件/系统 | Windows 11（10.0.26200）、NVIDIA GeForce RTX 5060 Laptop GPU（8 GB，CUDA 12.8）                                                                                                                            |
| 软件      | Python 3.12.10、torch 2.11.0+cu128、torchvision 0.26.0+cu128、transformers 4.57.6、accelerate 1.16.0、bitsandbytes 0.51.0、qwen-vl-utils 0.0.14、gradio 6.17.3、Pillow 12.3.0、ffmpeg 9.1-essentials_build |
| 模型/数据 | `Qwen/Qwen2.5-VL-3B-Instruct`（4-bit NF4）；SUTD-TrafficQA `R2_test.jsonl` + 官方 `compressed_videos` 中 30 个 MP4；固定清单 `samples/v02_stratified30.json`                                               |

v0.3 复现命令（Windows Git Bash，需将 ffmpeg 加入 PATH）：

```bash
python prepare.py --annotations data/R2_test.jsonl --videos data/videos
python -m unittest discover -s tests -v          # Ran 14 tests / OK
python select_sample.py --annotations data/R2_test.jsonl --per-type 5 \
    --out samples/v02_stratified30.json

python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json --frames 4 --strategy uniform \
    --load-in-4bit --save-frames --out outputs/v03_uniform
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json --frames 4 --strategy early \
    --load-in-4bit --save-frames --out outputs/v03_early
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json --frames 4 --strategy motion \
    --load-in-4bit --save-frames --out outputs/v03_motion
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json --frames 4 --strategy event_peak \
    --load-in-4bit --save-frames --out outputs/v03_event_peak

TRAFFIC_VQA_LOAD_IN_4BIT=1 python app.py        # Demo
```

### 4.2 v0.2 基线总体结果

以下第 4.2 至 4.5 节保留 v0.2 原始实验记录，使用当时的数字选项提示与解析方式。当前版本四策略结果见第 4.6 节。

两次运行均为同一 30 题、4 帧、`max_pixels = 401408`、4-bit NF4、模型与解码设置完全相同，仅抽帧策略不同。下表数字来自各自 `summary.json`。

| 指标                                      | uniform 4 帧   | early 4 帧    |
| ----------------------------------------- | -------------- | ------------- |
| selected（选中）                          | 30             | 30            |
| processed（成功处理）                     | 30             | 30            |
| failed（处理失败）                        | 0              | 0             |
| parse_failed（解析失败，计为答错）        | 2              | 3             |
| correct（答对）                           | 10             | 8             |
| accuracy_processed（以成功处理为分母）    | 33.3%（10/30） | 26.7%（8/30） |
| accuracy_all_selected（以全部选中为分母） | 33.3%          | 26.7%         |
| 单题平均耗时（秒，含抽帧与生成）          | 6.42           | 6.29          |
| 30 题处理总耗时（秒）                     | 192.7          | 188.6         |
| 模型加载耗时（秒）                        | 18.2           | 19.7          |
| 峰值已分配显存（MB）                      | 3235.5         | 3235.5        |

### 4.3 分题型结果

| 题型         | 选中 | uniform 正确/处理 | uniform 准确率 | uniform 解析失败 | early 正确/处理 | early 准确率 | early 解析失败 |
| ------------ | ---- | ----------------- | -------------- | ---------------- | --------------- | ------------ | -------------- |
| U 基础理解   | 5    | 2/5               | 40.0%          | 1                | 2/5             | 40.0%        | 1              |
| A 事件归因   | 5    | 2/5               | 40.0%          | 0                | 1/5             | 20.0%        | 0              |
| F 事件预测   | 5    | 3/5               | 60.0%          | 0                | 2/5             | 40.0%        | 1              |
| R 逆向推理   | 5    | 1/5               | 20.0%          | 0                | 1/5             | 20.0%        | 0              |
| C 反事实推理 | 5    | 2/5               | 40.0%          | 1                | 2/5             | 40.0%        | 1              |
| I 事故反思   | 5    | 0/5               | 0.0%           | 0                | 0/5             | 0.0%         | 0              |

两种策略在 U、R、C、I 上结果相同，差异只出现在 A（27993）与 F（229）两题；每类仅 5 题，分题型百分比只作描述，不足以支撑统计结论。

### 4.4 消融与分析：抽帧位置与帧数

**抽帧位置（uniform vs early）。** 逐题比较：25/30 题两策略给出相同的预测索引；28/30 题对错结果相同（8 题均对、20 题均错）。改变对错的 2 题（27993、229）均为 uniform 答对、early 答错，0 题为 early 独对；按精确 McNemar 检验（不一致对 2 vs 0）双侧 \(p = 0.5\)，样本量不足以判定哪种策略更优。另有 3 题（45715、9400、47686）索引不同但两策略均错。案例核查（见 5.2 与 5.6 节）表明，这两个“策略差异”并非 early 漏掉关键画面，而是模型输出不稳定与空选项索引问题：27993 两组抽帧都出现了行人，early 把近距离经过的白色面包车误读为碰撞；229 两组的文字依据相同（“没有显示车辆即将变道或转弯的迹象”），early 只是把“No”写成了空的索引 2 而非 3。

**帧数与视觉 token 预算（附加对照：uniform 8 帧）。** 为在 8 GB 显存上考察增加帧数的影响，附加运行了同一 30 题的 `uniform` 8 帧评估，并把单帧像素上限设为 `max_pixels = 256×28×28 = 200,704`（每帧 256 个视觉 token），使 8 帧的视觉 token 上限（2048）与 4 帧 × `max_pixels = 401,408`（每帧至多 512 token）持平，其余设置（4-bit、提示词、确定性解码、同一固定清单）不变：

```bash
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json --frames 8 --strategy uniform \
    --max-pixels 200704 --load-in-4bit --save-frames --out outputs/v02_uniform8
```

需要如实说明：在采用等 token 预算之前，先在默认分辨率（8 帧 × 401,408 像素上限）上试跑过 6 题，单题耗时由约 7 秒升至约 57 秒，显存占用达到 7846/8151 MiB 并发生换页，判断在 8 GB 显存上不可持续而中止；该中止尝试未写入任何结果表。等预算 8 帧的结果为：selected 30、processed 30、failed 0、parse_failed 1（仅 5792）、correct 9、accuracy 30.0%（9/30），单题平均耗时 7.58 秒（总 227.4 秒），模型加载 25.3 秒，峰值已分配显存 3304.1 MB；分题型 U 2/5、A 1/5、F 2/5、R 1/5、C 3/5、I 0/5。与 `uniform` 4 帧相比：25/30 题预测索引相同；4 帧独对 2 题（27993、229），8 帧独对 1 题（2690：8 帧下输出有效选项 0，与标准答案一致，但其依据“有更多时间反应……因此事故仍然可能发生”仍与选项语义相矛盾），精确 McNemar 检验双侧 \(p = 1.0\)。也就是说，在相同视觉 token 预算下，8 帧没有带来可辨认的正确率提升（10/30 → 9/30），单题平均耗时增加约 1.2 秒、峰值显存略增约 69 MB；逐题变化仍集中在输出不稳定的题目（27993、229 在 8 帧下改答选项 1，并给出了与 4 帧核查所见不同的表述），不能据此认为帧数本身造成了差异。该对照只覆盖“等 token 预算”一种设置，更高分辨率下的 8 帧对照留待 v0.3。

### 4.5 解析失败与错误原因

uniform 的 2 例与 early 的 3 例解析失败（`predicted_index = None`）**全部**是“输出数字指向标注中的空候选索引”，没有空输出或乱码：

| record_id | 题型 | 有效选项（原始索引）                   | 标准答案 | 模型输出首行                                             | 说明                                                                                                                    |
| --------- | ---- | -------------------------------------- | -------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| 5792      | U    | 0. Yes；2. No（1、3 为空）             | 0（Yes） | `<choice>1</choice>`                                     | 两策略均输出 1；uniform 文字称“没有非机动车出现”（更像 No），early 文字称“有非机动车出现”（更像 Yes），但都写了空索引 1 |
| 2690      | C    | 0. No, … more time to react；3. Yes, … | 0        | `<choice>1</choice>`                                     | 两策略均输出 1；解释“事故可能不会发生”语义对应选项 0，却写成空索引 1                                                    |
| 229       | F    | 1. Yes；3. No（0、2 为空）             | 3（No）  | uniform `<choice>3</choice>`；early `<choice>2</choice>` | 文字依据相同（未见到变道/转弯迹象，语义为 No），early 写了空索引 2                                                      |

根源在于标注中部分题目的有效选项索引不连续（如只有 0 和 2），而模型倾向按“第几个候选”或补位编号作答，解析器严格校验对应选项非空后判为无效。这是提示词/选项表示与解析接口可修复的问题（例如把选项改标为 A/B/C/D 或按非空选项重新编号并在解析时映射回原索引），不是画面理解错误；但按现行口径仍计为答错。v0.2 保留该严格口径并如实报告。

其余答错题目从原始回答与案例核查可归纳出以下现象（不追求互斥计数）：

- **文字依据与所选选项矛盾或自相矛盾**：如 23769 答“没有显示任何车辆的损坏情况，因此无法确定车辆的状态”却选择“A few scratches or dents”；9253、9400 答“没有看到碰撞”却选择具体碰撞类型；27993、14564 等答对题目的依据也只说“无法确定”，说明“选对标签”不等于“依据可靠”。
- **画面事实判断错误**：如 10972 将画面中宽阔的多车道道路描述为“狭窄的道路”。
- **超出可见证据的推断**：I 类事故反思 5 题全部答错（两策略 0/5），模型依据画面字幕或个人推测给出基础设施改进的归因（如 14066 选择“更好的路面”）；这类反事实问题单靠 4 帧画面难以证实。
- **生成不稳定**：同一题在 uniform 与 early 下给出不同甚至相反的推断（如 45715、9400、47686），而两组帧覆盖内容相近。

### 4.6 v0.3 改进消融：A/B/C/D 选项重编号与内容感知抽帧（`motion` / `event_peak`）

针对 v0.2 暴露的两类核心问题——① 稀疏选项索引不连续导致 `parse_failed`；② `uniform`/`early` 仅按固定公式盲抽、易错过瞬间事件——v0.3 在同一 30 题固定清单、同一模型（`Qwen2.5-VL-3B-Instruct`，4-bit NF4）与 4 帧（`max_pixels = 401408`）设置下进行了两项代码级改进与四策略同题对照（运行日期 2026-12-29，完整逐题记录见 `docs/runs/v03_*`）：

1. **稀疏选项 A/B/C/D 连续重编号**：`build_prompt()` 将非空候选项重编号为 `A/B/C/D` 呈现，`parse_choice()` 解析 `<choice>字母</choice>`（及首行单字母）并映射回原始 0–3 索引。
2. **新增内容感知抽帧策略**（`traffic_vqa/video.py`）：
   - **`motion`（分段运动峰值采样）**：先通过轻量 `ffmpeg` 灰度管道（`64×36`、0.5–4 fps）计算相邻帧平均像素绝对差，再将视频等分为 \(N\) 段，每段选取运动变化最剧烈的时刻（静默段回退至段中点）。
   - **`event_peak`（关键事件峰值前后加密采样）**：定位全局最大运动峰值时刻 \(t^*\)，在 \(t^*\) 前后自适应窗口内加密取帧；当帧数 \(\ge 4\) 时额外保留 1 帧远端背景帧，兼顾上下文与事件瞬间。同时加固片尾安全余量与回退重试，避免贴近片尾的 `ffmpeg` 解码失败。

| 指标                          | v0.2 uniform | v0.2 early | v0.3 uniform | v0.3 early | v0.3 motion | v0.3 event_peak |
| ----------------------------- | ------------ | ---------- | ------------ | ---------- | ----------- | --------------- |
| selected / processed / failed | 30/30/0      | 30/30/0    | 30/30/0      | 30/30/0    | 30/30/0     | 30/30/0         |
| parse_failed                  | 2            | 3          | **0**        | **0**      | **0**       | **0**           |
| correct                       | 10           | 8          | 11           | **13**     | 12          | 11              |
| accuracy_processed            | 33.3%        | 26.7%      | 36.7%        | **43.3%**  | 40.0%       | 36.7%           |
| 单题平均耗时（秒）            | 6.42         | 6.29       | 7.32         | 7.06       | 7.43        | 4.61            |
| 峰值已分配显存（MB）          | 3235.5       | 3235.5     | 3235.1       | 3235.1     | 3235.1      | 3235.1          |

| 题型（每类 5 题） | v0.3 uniform | v0.3 early       | v0.3 motion      | v0.3 event_peak  |
| ----------------- | ------------ | ---------------- | ---------------- | ---------------- |
| U 基础理解        | 3/5（60.0%） | 3/5（60.0%）     | 3/5（60.0%）     | 3/5（60.0%）     |
| A 事件归因        | 1/5（20.0%） | **3/5（60.0%）** | **3/5（60.0%）** | 1/5（20.0%）     |
| F 事件预测        | 2/5（40.0%） | 2/5（40.0%）     | 2/5（40.0%）     | 1/5（20.0%）     |
| R 逆向推理        | 2/5（40.0%） | 2/5（40.0%）     | 1/5（20.0%）     | 2/5（40.0%）     |
| C 反事实推理      | 2/5（40.0%） | 2/5（40.0%）     | 2/5（40.0%）     | **3/5（60.0%）** |
| I 事故反思        | 1/5（20.0%） | 1/5（20.0%）     | 1/5（20.0%）     | 1/5（20.0%）     |

分析要点：

- **选项解析与准确率**：本轮四组均未出现解析失败。与 v0.2 相比，uniform 从 10 题增至 11 题，early 从 8 题增至 13 题。两版同时调整了提示词、解析和片尾处理，不能将全部增幅归因于选项重编号。
- **内容感知抽帧的题型互补性**：`motion`（40.0%）高于同版本 `uniform`（36.7%），在 A 类事件归因题上达到 3/5（例如 `record 37485` 锁定 t = 1.41 s 冲出道路峰值并准确回答 `Run-off-road collision`，`record 5080` 捕捉到自行车倒地画面并命中非机动车选项），且额外扫描开销极小；`event_peak`（36.7%）在 C 类反事实推理题上达到 3/5（例如 `record 47686` 锁定 t = 7.69 s 峰值并唯一答对 `Trailer Truck / Heavy Truck`），但在需要前段连续轨迹的 F 类预测题上弱于均匀覆盖。由于样本量仍为 30 题，策略间 1–2 题差异仍受小样本波动影响，后续需在更大固定清单上进一步检验。

![案例 37485 v0.3 motion 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_37485_motion_correct.jpg)

![案例 47686 v0.3 event_peak 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_47686_event_peak_correct.jpg)

### 4.7 四种抽帧策略的逐题配对分析（v0.4）

为判断总体准确率差异是否来自同一批题目，本报告用 record_id 将四组输出对齐，并核对视频名、题型和标准答案。30 道题中，四种策略全部答对的有 8 题，全部答错的有 14 题，恰有 1、2、3 种策略答对的分别为 4、1、3 题。四组共 120 条预测，仍只对应 30 道题。

| 策略对（左 / 右） | 仅左答对 | 仅右答对 | 双侧精确 McNemar p |
|---|---:|---:|---:|
| uniform / early | 1 | 3 | 0.625 |
| uniform / motion | 1 | 2 | 1.000 |
| uniform / event_peak | 2 | 2 | 1.000 |
| early / motion | 3 | 2 | 1.000 |
| early / event_peak | 3 | 1 | 0.625 |
| motion / event_peak | 3 | 2 | 1.000 |

对每一对策略，仅将一方答对的题纳入检验。在两方等可能胜出的假设下，按二项分布计算双侧精确概率。early 比 uniform 净多答对 2 题，实际有 3 题由错转对、1 题由对转错。表列为未校正的探索性结果；样本少且非随机，没有足够证据说明某种策略稳定胜出，也不能据此认定策略等价。

本次增加了指令微调与基线对照程序，计划以 R2_train 的非重叠视频训练选项标签，按题型将 R2_test 扩展至 120 题。当前未取得训练数据、GPU 训练日志或适配器，因而仅报告已有预测的复核结果。[复核记录](https://github.com/lyricheeee/traffic-scene-vqa/blob/main/docs/paired.json) · [训练与评估步骤](https://github.com/lyricheeee/traffic-scene-vqa/blob/main/docs/pilot.md)



### 4.8 按题型分析抽帧分歧与多策略投票

本报告进一步区分了两类问题：同一道题是否会因抽帧而改变对错，以及能否利用这种差异改进答案。按每题四组预测的命中次数统计如下。“部分答对”是指至少一组答对且至少一组答错。

|题型|四组全对|部分答对|四组全错|
|---|---:|---:|---:|
|基础理解|3|0|2|
|事件归因|0|4|1|
|事件预测|1|2|2|
|逆向推理|1|1|3|
|反事实推理|2|1|2|
|事故反思|1|0|4|
|合计|8|8|14|

在 8 道对错发生变化的题中，4 道是事件归因题。以 37485 为例，uniform 答错，其他三组均答对。motion 和 event_peak 都选择车辆驶离道路，但前者的理由提到卡车，后者提到白色轿车。可见，选择题得分无法检验车型描述是否忠实。事故反思题中有 4 道四组均错，单靠这四份答案重新排序无法纠正这些错误。

为检验互补性，本报告对已有输出进行事后投票。按原始选项索引统计票数，最高票并列时依次优先采用 uniform、early、motion、event_peak 中首个达到最高票的答案。投票过程不读取标准答案，计分时才与标签核对。结果为 12/30（40.0%），比 uniform 多答对 1 题（37485），比 early 少答对 1 题。第 47686 题只有 event_peak 答对，另外三组均选 B，投票反而遗漏了正确答案。画面中存在某辆车与移除该车能否避免事故是两种不同判断，后者无法从原始视频直接观察得到。

若事后利用标准答案逐题挑选策略，最多可命中 16/30；这只是现有四份输出可覆盖的题数，不能作为模型成绩。投票需要四组推理，在这批样本上没有超过最好的单一策略，因此不作为默认推理方式。下一步应在独立样本上检验归因题的差异，并对多策略共同出错的题目补充原视频核查。



## 5 案例分析：画面事实、模型依据与推断的边界（v0.2 记录）

先约定：以下“画面事实”仅指**本轮保存并送入模型的抽帧**中可直接看到的内容（并非完整视频）；“模型依据”是模型回答原文；“推断”指模型或本文超出单帧可见内容的判断。由于未逐帧审阅全部 30 段完整视频，对未抽到时段不作断言。

### 5.1 成功案例：record 17732（U，uniform 与 early 均答对）

![案例 17732 uniform 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_17732_uniform_correct.jpg)

- 题目：What is the traffic condition on the road? 标准答案 1：The road is congested and jammed.
- 画面事实（uniform t = 0.75/2.25/3.75/5.25 s）：夜间城市多车道道路；前方多辆机动车排队缓行，红色尾灯/刹车灯亮；第 2 帧右侧车流旁有行人；第 3 帧有一辆两轮车在车道中间；第 4 帧一辆白色轿车从右侧贴近本车。early 抽帧（0.09/0.84/2.34/4.59 s）的模型判断同为 1。
- 模型依据（uniform）：> 视频中显示道路上有许多车辆行驶，车头灯亮着，因此可以判断道路是拥堵的。
- 边界：结论“车辆密集、车距小”与画面观察一致，选择与标准答案一致；但“车头灯亮着”与画面不符（画面主要是红色尾灯/刹车灯）。此外，“拥堵”是对可见车辆密度与间距的归纳，静态帧无法给出车速、流量或事故风险大小。

### 5.2 策略差异案例：record 27993（A，uniform 答对、early 答错）

![案例 27993 uniform 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_27993_uniform_correct.jpg)

![案例 27993 early 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_27993_early_wrong.jpg)

- 题目：What type of accident happened in the video? 标准答案 2：Collision between motor vehicles(s) and pedestrian(s)；候选另有 1：Single vehicle collision。
- 画面事实：白天城市街道，两侧为临街商铺。uniform 四帧中，橙色小汽车在前方行驶，一名穿深色外套的行人在车行道内（t = 0.62、1.88 s 最明显；3.12、4.38 s 前方仍可见行人/骑行者）；四帧内**未见车辆碰撞、倒地或接触**。early 四帧中同样能看到前方行人（t = 0.70、1.95 s），另在 t = 0.08 s 有一辆白色面包车从右侧近距离经过本车。
- 模型依据：uniform 选 2，但文字称“视频中显示了一名行人走在道路上，而没有看到任何车辆与行人发生碰撞的场景。因此，无法确定发生了什么类型的事故。” early 选 1，称“一辆橙色的汽车和一辆白色的面包车发生了单辆车碰撞事故。面包车似乎没有完全停下，导致与前方的车辆发生接触。”
- 边界与结论：两组抽帧都能看到行人，**没有证据表明 early 漏掉了行人这一关键画面**。early 的答错来自把“面包车近距离经过”推断为“发生碰撞”，而所保存帧中看不到任何接触，属于无画面证据的推断；uniform 虽标签正确，其依据却明确说“没有看到碰撞、无法确定”，同样没有给出支持选项 2 的可见证据（该标注所示事故若确实发生，应位于未抽到的时段，需回看完整视频核实）。因此该案例同时说明：抽帧策略比较不能只看标签对错，还要检查依据是否与画面事实相符。

### 5.3 失败案例一：record 23769（U，问题预设导致的选项错配）

![案例 23769 uniform 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_23769_uniform_wrong.jpg)

- 题目：What is the condition of the cars after the accident? 标准答案 3：There is no accident in the video.
- 画面事实（uniform t = 0.62/1.88/3.12/4.38 s）：白天多车道城市道路，车辆正常行驶（第 1 帧右侧皮卡、前方多车；第 2 帧深色车贴近右侧；第 3 帧白色轿车、黑色 SUV 等；第 4 帧右侧有骑行者在车流中），四帧内未见碰撞、翻车或车辆损坏。
- 模型输出：选择 2（A few scratches or dents），依据“视频中没有显示任何车辆的损坏情况，因此无法确定车辆的状态。”
- 分析：模型对画面的观察（未见损坏）是对的，但没有选择“视频中没有事故”，而是落入题干“事故之后”的预设，在“损坏程度”选项里作答；文字依据也与所选 2 矛盾。边界：观察仅限 4 帧，不能排除未抽时段的事件，但标准答案本身标明视频无事故。

### 5.4 失败案例二：record 10972（U，画面事实描述错误）

![案例 10972 uniform 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_10972_uniform_wrong.jpg)

- 题目：What would be considered a high potential traffic hazard? 标准答案 3：Speeding vehicles。
- 画面事实（uniform t = 0.62/1.86/3.10/4.35 s）：白天宽阔的多车道道路，有清晰车道线；前方有多辆两轮电动车/摩托车行驶在机动车道内，右侧有白色轿车；画面中没有“狭窄道路”。
- 模型输出：选择 1（Narrow roads），依据“视频中显示了狭窄的道路，这可能是一个高潜在交通隐患。”
- 边界：模型把宽阔道路误述为“狭窄”，观察层面即与可见画面冲突；另一方面，“超速”也无法从 4 张静态帧直接测出，标准答案同样依赖对运动的主观推断。该题反映出模型以语言先验替代视觉证据的倾向，也提示自动评估应复核依据质量。

### 5.5 失败案例三：record 14066（I，反事实推断超出画面证据）

![案例 14066 uniform 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_14066_uniform_wrong.jpg)

- 题目：Could the accident be prevented if the road infrastructure is better? 标准答案 3：Yes, better markings will help。模型选择 2：Yes, better road surface will help。
- 画面事实（uniform t = 2.88/8.63/14.39/20.14 s）：城市街道视角（带“DDS TV”水印与时间戳）；可见前方银色轿车、路边行人、建筑立面与停车库入口；后两帧底部有视频字幕 “THE BMW DRIVER FAILED TO CHECK HIS BLINDSPOTS WHILE CHANGING LANES. COLLIDING WITH THE CAMERA…” 。抽帧中看不到路面破损，也没有清晰的标线缺失证据。
- 模型输出依据：提到字幕中“司机变道时没有检查盲区导致碰撞”，随后推断“更好的路表面可能有助于预防”。
- 边界：字幕把事故归于驾驶员未查盲区，模型却据此推断“更好的路面”，画面与字幕都不支持这一因果；标准答案“更好的标线”同样属于标注者的反事实推断，单段视频无法证实。I 类题两策略 0/5，说明此类问题超出了“只根据可见画面回答”的能力边界，也与提示词要求模型说明不确定性的约束有关。

### 5.6 解析失败案例：record 5792（U，空选项索引）

![案例 5792 uniform 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_5792_uniform_parse_failed.jpg)

- 题目：Did any non-motorized vehicles appear in the video? 选项仅为 0. Yes、2. No（索引 1、3 为空）；标准答案 0（Yes）。
- 画面事实（uniform t = 0.50/1.50/2.50/3.50 s）：弯道旁为草坡与路灯；四帧中可见一名戴头盔的骑手驾驶两轮摩托车/电动车由远及近驶过，未见自行车等非机动车。
- 模型输出：`<choice>1</choice>`，文字“视频中没有非机动车出现。”
- 分析：一方面模型输出了不存在的空索引 1，按解析规则记为 `parse_failed` 并计错；另一方面，所抽 4 帧确实只看到一辆两轮车（是否归为非机动车需看具体车型），而标准答案为 Yes——若非机动车出现在其他时段，则属于 4 帧采样未覆盖；本轮未审阅该视频全片，不对未抽时段下结论。

同样属于空索引问题的还有 2690（C）：选项为 0. No, … 与 3. Yes, …，模型输出 `<choice>1</choice>` 而解释为“如果车辆速度降低，事故可能不会发生”，语义对应选项 0；229（F）在 early 下把“No”写成空索引 2 而 uniform 写对为 3（见下图与 4.4、5.2 节）。这三例说明解析失败主要是“选项编号/索引对齐”问题。

![案例 229 uniform 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_229_uniform_correct.jpg)

![案例 229 early 抽帧](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/case_229_early_parse_failed.jpg)

record 229（F，Are there any vehicles about to change lane or turn? 标准答案 3 = No）：两组 4 帧均为白天道路本车前方的白色车辆与对向车道车辆行驶画面，未见明确的变道或转弯动作；uniform 与 early 的文字依据都是“视频中没有显示车辆即将变道或转弯的迹象”，uniform 输出 `<choice>3</choice>` 命中，early 输出 `<choice>2</choice>`（空索引）被判解析失败。

## 6 交互演示与运行记录

### 6.1 视频上传实测（v0.2）

在本机（同一 Windows 11 + RTX 5060 8 GB 环境）实际启动 Gradio 6.17.3 界面：

```bash
TRAFFIC_VQA_LOAD_IN_4BIT=1 python app.py     # 日志显示 Running on http://127.0.0.1:7860
```

随后用无头浏览器（Playwright 驱动 Edge）完成一次真实操作并截取整页截图：上传 `data/videos/b_11E41127kV_clip_020.mp4`（record 17732，时长 6.0 秒）；在“问题”填入 `What is the traffic condition on the road?`；在候选答案框逐行填入该题的 4 个选项；抽帧数量保持 4、抽帧方式 `uniform`；点击“分析视频”。界面在首次点击时加载模型并返回：

> **模型回答**（文本框原样显示）  
> 选项 1: The road is congested and jammed.
>
> `<choice>1</choice>`  
> 视频中显示道路上有许多车辆行驶，车头灯亮着，因此可以判断道路是拥堵的。

回答下方“实际送入模型的画面”画廊显示 4 张缩略图，时间标签分别为 `t=0.75s`、`t=2.25s`、`t=3.75s`、`t=5.25s`，与批量评估 `uniform` 4 帧对同一题的输入帧与回答一致。截图（含实际输入的视频播放器、问题与选项、抽帧设置、模型回答、抽帧画廊）：

![Demo 实际运行截图](https://raw.githubusercontent.com/lyricheeee/traffic-scene-vqa/main/docs/images/demo_screenshot.png)

说明：截图中视频播放器显示的是上传 MP4 的第 0 秒首帧（该视频首帧为雾天镜头，而 0.75 秒起的 4 张抽帧为夜间道路画面，画廊展示的是实际送入模型的帧）；输入、回答原文与运行环境另存于仓库 `docs/demo_run.json`。本 Demo 只在本机 `127.0.0.1:7860` 运行验证，没有部署公开在线链接；界面为单用户顺序推理，未做并发与权限控制。

### 6.2 当前版本的交互方式

v1.0 保留视频抽帧并支持上传 1–8 张图片。静态图片按输入顺序编号，不添加虚构时间戳。历史回放按题号展示四组原始回答、时间点及命中情况，方便对照第 4.8 节。当前已离线核对全部 30 题的回放记录和两张关联拼图；新增界面尚未在 GPU 上做端到端验证，上图仅为旧版实测。

## 7 局限、待开展工作与成员分工

### 7.1 已运行与本轮仍待开展

| 状态         | 内容                                                                                                                            | 证据                                                          |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| **已经运行** | 官方 `R2_test.jsonl` 解析与预检（`questions_with_video = 62`）                                                                  | `outputs/preflight.json`、`docs/preflight.json`               |
| **已经运行** | v0.2 的 11 项离线测试（标注、抽帧、解析、选样、统计口径）                                                                               | `python -m unittest discover -s tests -v` → Ran 11 tests / OK |
| **已经运行** | 固定 30 题清单的 `uniform` / `early` 4 帧真实模型推理与分题型统计                                                               | `outputs/v02_uniform`、`outputs/v02_early`，`docs/runs/`      |
| **已经运行** | 等视觉 token 预算的 8 帧对照（4 节 4.4）                                                                                        | `outputs/v02_uniform8`、`docs/runs/v02_uniform8`              |
| **已经运行** | 正确/失败/解析失败案例抽帧核查与 Demo 实际运行截图                                                                              | `docs/images/`、5 节与 6 节                                   |
| **已经运行** | v0.3 稀疏选项 A/B/C/D 重编号修复、`motion` / `event_peak` 抽帧策略与四策略同题对照（`parse_failed = 0`，14 项单元测试全部通过） | `outputs/v03_*`、`docs/runs/v03_*`、4.6 节                    |
| 已经运行 | v0.4 配对分析及 v1.0 投票、历史回放数据核对，18 项离线测试通过 | audit.py、docs/paired.json、tests/ |
| 本轮仍待开展 | 全量 `R2_test` 或更大固定样本评估（当前仅 30 题、±17 个百分点级别的不确定性）                                                   | —                                                             |
| 本轮仍待开展 | 使用 `R2_train` 的小规模 LoRA/指令微调（课程最终要求的微调环节），测试集隔离并记录训练配置                                      | —                                                             |
| 本轮仍待开展 | 公开在线 Demo 链接、GPT-4o 等其他 VLM 评测器或人工依据质量评分                                                                  | —                                                             |

### 7.2 局限

- **样本规模小且非随机**：30 题分层固定样本用于同题对照，类别各 5 题，准确率只作基线描述；v0.2 两策略差异（2 题）无统计显著性。
- **量化与单模型**：8 GB 显存下使用 4-bit NF4，未与 bf16/16-bit 结果比较，量化对准确率的影响未测；仅评估 `Qwen2.5-VL-3B-Instruct` 一个模型。
- **静态帧近似视频**：4 帧难以覆盖短时事故；案例中已看到“画面内未出现碰撞而标注指向事故”的情况（可能发生在未抽时段）。抽帧策略差异并未在可见案例中体现为关键帧缺失。
- **选项编号与解析**：v0.3 在固定清单上未出现解析失败，仍需在更多含空选项的题目上验证。
- **评估仅看标签**：准确率只统计选项是否等于标准答案，不衡量依据是否忠实于画面；案例显示存在“选对但依据不可靠/自相矛盾”的情况。标准答案本身对归因、反事实、反思类题目也包含标注者推断，与“仅根据可见画面”存在张力。
- **风险感知口径**：选择题正确率只反映事件理解题的答题表现，不能解释为真实事故发生概率或连续风险值。

### 7.3 后续验证计划

1. 固定抽帧位置与解码设置，单独比较数字索引和连续字母编号，区分选项表示与其他代码改动的影响。
2. 扩展固定样本（如每类 20 题或全量匹配视频），报告置信区间；在显存允许或降低单帧 token 预算的设置下完成 4/8 帧及自适应采样对照。
3. 使用 `R2_train` 做小规模 LoRA/指令微调（数据集与测试清单隔离），在同一固定测试清单上比较微调前后结果，并记录训练参数、显存与耗时。
4. 增加对回答依据的核查（人工或 VLM 评测器）：区分“画面可见事实”“模型推断”“无依据断言”。

### 7.4 成员分工

| 成员   | 学号      | 实际贡献                                                                                                                                                                                                                                                |
| ------ | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 李雨辰 | SZ2607090 | v0.1 项目基础框架、数据接口、基础抽帧与模型调用、评估脚本及 Demo 离线验证；各版本整合与课程提交；v0.4 负责人：逐题配对分析、扩样与微调对照流程；v1.0 负责人：多策略投票、分题型错误分析、图片输入与回放功能、报告整合 |
| 孙屹然 | SZ2607049 | v0.2 数据获取与预检、固定分层选样、评估与测试代码扩展；真实模型推理与抽帧消融实验、案例抽帧核查、Demo 运行与截图；更新 README、课程报告与交接文档 |
| 陈卓   | SZ2607036 | v0.3 稀疏选项 A/B/C/D 连续重编号修复（本轮四组均无解析失败）；新增 `motion`（分段运动峰值）与 `event_peak`（关键事件峰值前后加密）内容感知抽帧策略及片尾解码容错；补充单元测试（增至 14 项）；完成四策略同题 GPU 消融实验、案例拼图与 v0.3 文档/报告更新 |

v0.4 和 v1.0 的代码整理、统计复核与报告编排使用 AI 辅助。版本负责人承担整合和核验责任，未运行的实验不计为实测成果。

## 参考资料

1. Xu L, Huang H, Liu J. SUTD-TrafficQA: A Question Answering Benchmark and an Efficient Network for Video Reasoning Over Traffic Events. CVPR, 2021. [项目与代码](https://github.com/sutdcv/SUTD-TrafficQA)；[Zenodo 数据记录](https://zenodo.org/records/7431011)。
2. Qwen 团队. [Qwen2.5-VL 官方仓库](https://github.com/QwenLM/Qwen2.5-VL)。
3. [《大模型原理与技术》2026 年方向 02 要求](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/02-Multimodal/README.md)。
