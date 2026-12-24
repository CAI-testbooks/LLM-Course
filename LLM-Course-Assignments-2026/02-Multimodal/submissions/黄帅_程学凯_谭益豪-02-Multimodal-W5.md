# 方向 02 · 多模态视觉语言助手 —— 第五次进度：阶段一收尾与阶段二 Hybrid 进展汇总

| 项目 | 内容 |
|---|---|
| 提交方式 | 小组共同完成，每次提交一份独立进度文档 |
| 小组成员 | 黄帅、程学凯、谭益豪 |
| 每人贡献 | 黄帅：服务器与分享链路、路线与报告复核；程学凯：链路验收与截图归档、数据核对与周报整理；谭益豪：Gradio 界面与流式输出、Demo 与交付核对 |
| 提交人 | SX2616088 程学凯 |
| 次序 | 第五次（阶段一收尾 · 含阶段二进展） |
| 小组代码仓库 | https://github.com/Yun-hshs/sglang-vlm-budget |
| 固定版本 | https://github.com/Yun-hshs/sglang-vlm-budget/tree/phase1-v1.0.0 |
| 在线 Demo | https://dc9fa8a96886798c5a.gradio.live （临时链接） |

---

## 1. Demo 设计

| 项目 | 内容 |
|---|---|
| 默认加载 | rank 16，第 128 步 adapter（全量测试总分最高：84.08%） |
| 对照模式 | 同一份权重切换基座，生成期间停用 adapter |
| 输出方式 | 流式显示，基座长回答可逐段接收 |
| 支持输入 | 高清单图、按上传顺序编号的多图、短视频 |
| 视频处理 | PyAV 按时间取帧，默认最多 30 秒、16 帧，界面显示取帧摘要 |
| 启动方式 | 一键启动 `bash scripts/start_demo.sh` |

```bash
cd 02-Multimodal/phase1-assistant
python -m pip install -r requirements-demo.txt
SHARE=1 bash scripts/start_demo.sh
```

## 2. 每人贡献

| 成员 | 本次实际完成的工作 | 对应仓库证据 |
|---|---|---|
| 黄帅 | 提供 RTX 5090 服务器，确定 Demo 依赖与公开分享链路；复核技术路线、架构图、版本与算力记录，确认报告结论与实验数据一致 | `requirements-demo.txt`、`configs/demo.json`、`reports/final-report.md` §1–2、§7 |
| 程学凯 | 完成三类样例公开链路验收，逐条记录实际输出与流式更新，归档并核对三张推理截图；核对切分表、分数表、错例与格式诊断数字，整理全部进度文档 | `reports/demo/public-smoke.json`、`scripts/check_demo.py`、`reports/ablation/results.md`、`data-audit.json` |
| 谭益豪 | 实现 Gradio 界面、基座与 adapter 切换、流式接口及视频取帧展示；核对 Demo 链接、三张截图、一键启动脚本与依赖文件 | `vl_assistant/demo.py`、`scripts/start_demo.sh`、`reports/demo/`、`DEMO.md`、`requirements-demo.txt` |

## 3. 公开链路验收结果

| 验收项 | 输入 | 实际输出 | 结论 |
|---|---|---|---|
| 高清单图 | 1920×1080 自制图表，问苹果销量 | `40` | 通过 |
| 双图问答 | 两张高清图，问销量差值 | `30` | 通过 |
| 短视频时序 | 4 秒双色视频，问哪种颜色先出现 | `red`（采样 16 帧） | 通过 |
| 流式输出 | 基座长回答 | 收到 18 次不同正文更新 | 通过 |

## 4. 视觉结果展示

![高清单图，读取苹果销量](https://raw.githubusercontent.com/Yun-hshs/sglang-vlm-budget/phase1-v1.0.0/02-Multimodal/phase1-assistant/reports/demo/single-image.jpg)

图 1。1920×1080 自制图表，模型读取苹果销量为 `40`。

![双图问答，计算苹果销量差值](https://raw.githubusercontent.com/Yun-hshs/sglang-vlm-budget/phase1-v1.0.0/02-Multimodal/phase1-assistant/reports/demo/multi-image.jpg)

图 2。两张高清图按上传顺序编号，模型跨图计算差值返回 `30`。

![视频问答，模型回答红色先出现](https://raw.githubusercontent.com/Yun-hshs/sglang-vlm-budget/phase1-v1.0.0/02-Multimodal/phase1-assistant/reports/demo/video.jpg)

图 3。4 秒短视频，服务处理 16 帧，正确判定红色先出现。

> 截图来源：Chrome 通过 SSH 本地转发打开同一台服务器上的 Gradio 界面后取得的真实推理画面，存于 `reports/demo/`。

## 5. 复现路径核对

| 环节 | 复现文档 | 覆盖内容 | 核对结果 |
|---|---|---|---|
| 数据准备与基座 | `BASELINE.md` | 环境、ChartQA 下载校验、单卡生成、冒烟验收 | 依赖、命令、版本、记录齐全 |
| 指令微调 | `LORA.md` | 数据清单、adapter 保存与重载、训练参数 | 配置与权重获取方式明确 |
| 消融全量复现 | `ABLATION.md` | 切分重建、rank 8/16 训练、选点、全量测试 | 逐题记录与报告数字一致 |
| Demo 部署 | `DEMO.md` | 依赖、一键启动、基座对照、分享链接 | 可复现，链接为临时服务 |

复现命令入口：

```bash
cd 02-Multimodal/phase1-assistant
python -m pytest -q
bash scripts/fetch_chartqa_ablation.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/run_baseline.sh
bash scripts/start_demo.sh
```

## 6. 阶段一成果汇总

| 维度 | 结果 |
|---|---|
| 数据集 | ChartQA，revision `b605b6e...`；训练 128+128、验证 64+64、测试全量 1,250+1,250 |
| 基座 | Qwen2.5-VL-7B-Instruct，revision `cc59489...`，单张 RTX 5090，BF16 |
| 微调 | LoRA rank 8 / 16，256 条样本，seed 42，1 epoch，冻结视觉侧 |
| 评测 | 基座 48.24%、rank 8 83.72%、rank 16 84.08%（全量 2,500 题） |
| 格式诊断 | 基座 383 条百分号格式失分，两组 LoRA 均为 0 |
| Demo | 高清单图 `40`、双图差值 `30`、视频 `red`，流式 18 次更新 |
| 代码 | 公开仓库固定版本 `phase1-v1.0.0`，含训练、测试、部署与验收记录 |

## 7. 架构图（阶段一总体）

```mermaid
flowchart LR
I["高清图或有序多图"] --> P["图像方向校正、缩放与网格对齐"]
V["短视频"] --> S["PyAV 解码，按时间取帧"]
S --> P
P --> E["Qwen 视觉编码器"]
E --> M["视觉投影与空间合并"]
M --> X["视觉表示与文本 token 对齐"]
Q["问题"] --> T["聊天模板、媒体占位与文本分词"]
T --> X
X --> L["Qwen2.5-VL 语言模型"]
A["LoRA：语言注意力 q/k/v/o 投影"] -. "微调模式启用" .-> L
L --> D["贪心生成与文本解码"]
D --> G["Gradio 流式显示"]
D --> C["ChartQA 逐题记录与评分"]
Y["ChartQA 标注短答案"] --> B["SFT：只监督助手答案及结束标记"]
B --> A
```

图 4。推理路径从图像或视频开始，经视觉编码和投影进入语言模型；训练只更新语言注意力层上的 LoRA 参数，视觉编码器、投影层与基座权重冻结。

## 8. 局限声明

- 训练样本仅 256 条、只有一个随机种子；rank 16 与 rank 8 的 9 题差距不足以做显著性宣称；
- 验证集为 128 条，选点可能过拟合；选点规则事先固定并取较早 checkpoint 以缓解；
- 近重复图表、标注偏差、基座预训练是否接触测试数据均未核实；
- 视频与跨图综合推理缺少独立验收集，Demo 用例只做功能验收；
- 单位 / 百分号约定影响绝对分数，格式诊断不计入正式分数；
- 在线 Demo 为临时分享服务，依赖运行进程，链接可能失效。

## 9. 阶段二进展：SGLang 视觉 Token 预算与多轮调度（另档记录，不计入阶段一结论）

`02-Multimodal/phase2-sglang/`（品牌名 Hybrid）在不改模型权重的前提下，围绕"客户端图像像素预算（决定视觉 Token 数）"与"多轮会话调度"两部分完成实测：单卡 RTX 5090、SGLang 0.5.23、Qwen2.5-VL-7B-Instruct BF16，模型版本、数据清单、随机种子与缓存配置全程固定。仓库现有 13 份专题报告（2026-11-24 完成）、实验登记表 `results/experiment_register.csv`、一页答辩 `slides/PHASE2_DEFENSE_ONE_PAGE.md` 与 10 页答辩 PPT `slides/output/Hybrid-学术答辩.pptx`；最新汇总见 `phase2-sglang/README.md`。下表按专题报告逐项汇总已核实的结果：

### 9.1 视觉预算与质量—效率权衡

| 专题报告 | 实验设置 | 关键结果 |
|---|---|---|
| `DEPLOYMENT_SMOKE.md` | 单卡部署与视觉 Token 逐请求计量 | 单图读数 `40`、双图差值 `30`；单图 2,691、双图 5,382 实际视觉 Token |
| `CHARTQA_BUDGET_PILOT.md` | 32 题先导试验 | 固定模型、短答提示与评分规则，为 128 题按面积分层抽样定点 |
| `CHARTQA_BUDGET_128.md` | 128 题（human/augmented 各 64）五档预算：原图 / 低 200,704 / 中 602,112 / 高 1,003,520 / 自适应；30 条预热 + 1,920 条计量，3 轮 | 原图、中、高均 109/128，低 98/128，自适应 99/128；平均视觉 Token 618.0 / 241.2 / 581.2 / 612.8 / 255.3；TTFT P50 97.2 / 62.4 / 97.2 / 97.3 / 62.7 ms；中档相对原图答案相同、P90 132.0→124.8 ms |
| `CHARTQA_ADAPTIVE_V2.md` | 改进路由规则对照旧规则与固定中档，三组 1,152 条计量 | 旧 99 → 改进 105/128（7 题纠对、1 题退化，净增 6）；分档 92 低 / 35 中 / 1 高；视觉 Token 340.8 较中档 581.2 少 41.4%，TTFT P50 63.6 较 97.4 ms 短 34.7% |
| `CHARTQA_ADAPTIVE_HOLDOUT.md` | 从 ChartQA 测试导出另抽 128 张与开发集不重叠图像 | 改进 108/128、旧规则 104/128、固定中档 113/128；改进较中档少 43.9% 视觉 Token，TTFT P50 62.6 对 96.9 ms |
| `CHARTQA_ADAPTIVE_HIGH_BRANCH.md` | 高档长图专项：剩余达高档门槛的 3 张图（4 题）+ 5 道近门槛题 | 三策略均答对 3/4；改进平均 1,273.5 视觉 Token、中档 769.5；近门槛题固定高档多 1 分（百分号格式） |
| `slides/PHASE2_DEFENSE_ONE_PAGE.md` 与 `README.md`（12 月新增低中间档） | 独立 128 题留出集 + 6 张图多轮并发轨迹，三组各预热后重复 3 轮 | 固定中档 87.50%（112/128）、562.1 Token、96.8 ms；现有自适应 83.59%、318.4 Token、62.5 ms；**自适应 + 低中间档 86.72%（111/128）、434.1 Token、87.2 ms**，比固定中档少 22.8% 视觉 Token、准确率低 0.78 个百分点；6 图并发轨迹三组准确率均 91.67%，新增档把含排队 TTFT P95 从 1,781 ms 降到 705 ms（现有自适应最低 153 ms） |

### 9.2 多轮会话、缓存与 Prefill 代价

| 专题报告 | 实验设置 | 关键结果 |
|---|---|---|
| `CHARTQA_SESSION_COST.md` | 3 会话 × 4 轮，命中 / 未命中配对，96 条计量 + 24 条预热 | 第 2 轮同图追问 TTFT P50 110.7 对 207.0 ms，第 4 轮 156.8 对 398.8 ms；第 2、4 轮命中前缀覆盖全部历史视觉占位符，第 3 轮追加新图只覆盖 777 个 |
| `CHARTQA_PREFILL_PREDICTION.md` | 15 训练会话 / 9 验证会话，576 条计量，三组派发前特征 | 验证 MAE：仅输入 Token 33.69 ms → 加缓存估计 20.33 ms，降约 39.7%；Spearman 0.330→0.834；同批并发排序 71.43%→75.97% |
| `CHARTQA_PREFILL_SIGNALS.md` | 新负载模板（校准/验证各 9 模板、36 会话）离线误差 + 四方在线调度，1,728 条计量 + 576 条预热 | 本地校准模型 MAE 32.04 ms，比冻结 Ridge 低 20.9%；线上 P95：未缓存 Token + 老化 1,800 ms、原生 SPF 2,409 ms（P50 162 ms 最低），最差用户排队 P95 1,786 对 3,180 ms；结论限定为"误差下降，尾延迟待独立复测" |

### 9.3 多轮调度与公平性

| 专题报告 | 实验设置 | 关键结果 |
|---|---|---|
| `CHARTQA_SCHEDULE_COMPARE.md` | FCFS / SGLang 原生 LPM / 代价优先 / 代价优先 + 老化，四组 432 条计量 + 144 条预热 | 代价优先 TTFT P95 从 547.3 降至 509.0 ms，但长请求排队 P95 由 352.4 升到 441.2 ms；加老化后长请求排队 P95 回到 347.2 ms、整体 P95 542.4 ms；四组吞吐接近（整轨迹 3.955–3.963 请求/s） |
| `CHARTQA_SCHEDULE_SUSTAINED.md` | 54 会话 × 216 请求持续高负载，四组 2,592 条计量 + 864 条预热 | 纯代价优先 P95 3,018 ms、长请求最长 4,423 ms、最多被 54 个后到请求超越；加老化后 2,018 / 2,017 ms；各组整轨迹吞吐均 13.18 请求/s，未见吞吐提升 |
| `CHARTQA_SCHEDULE_AGING_ABLATION.md` | 持续负载下的老化阈值消融（100 / 220 / 350 ms + FCFS + 纯代价优先），3,240 条计量 | 纯代价优先 P95 3,036 ms、长请求最长 4,195 ms；三种老化均由 P95 约 3 s 回到约 2 s 以内；350 ms 合并 P95 1,958 ms 最低，100 ms 最长等待 1,868 ms 最短，三轮范围重叠不支持阈值排序结论 |

### 9.4 多用户浏览器 Demo（Hybrid）

| 专题报告 | 交付与验收 |
|---|---|
| `VISUAL_CHAT_MVP.md` | 浏览器聊天界面：独立 Cookie 身份、多会话、SQLite 历史、每轮最多 4 张图、同图追问、流式响应、停止生成；每会话独立 Radix Cache 命名空间，固定中档预算，最多 10 轮、8K 上下文预检。验收：单卡读出柱状图 20/50/35/65、追问差值 45、命中前缀 444 Token；双 Cookie 并发提问各自正确、跨会话读取 404；公网匿名 401、演示账号 200；长回复收到 65 次 NDJSON 增量；Supervisor 托管整套服务重启后同一 HTTPS 地址恢复、历史与追问可用，切换恢复约 53 秒。线上采用"估计未缓存 Token + 100 ms 老化"调度，页面实时显示视觉 Token、流式回答与 TTFT P50 / P90；仓库当前公布的演示入口：`https://hybrid.hybrid-visual-assistant.workers.dev/login`；答辩材料为一页汇报与 `slides/output/Hybrid-学术答辩.pptx` |

### 9.5 状态与边界

- 实验登记表 `results/experiment_register.csv` 标注：13 项已 `PASS`（CPU 测试、单卡部署、五档预算、自适应 v2 / 留出集 / 高档专项、多轮缓存、Prefill 预测、四策略调度 / 持续负载 / 老化消融 / 代价信号、Hybrid Demo），`A-scaling`、`B-quality-budget` 为 `NOT_RUN`，`C-cache` 为 `OPTIONAL_NOT_RUN`。
- 阶段二报告 `reports/final_report.md` 仍为 v0.1（2026-11-11），只写到五档预算与自适应 v2 / 留出集；11-24 的 Prefill 预测、信号对照、四策略调度、老化消融、Hybrid 验收及 12 月新增的低中间档结果，当前以各专题报告、`phase2-sglang/README.md` 与一页答辩为准，正式报告尚未回填。
- 输入规模 × 并发的正式矩阵（图数 1/2/4/8 × 并发 1/4/8/16）与按实验组采样的显存数据仍未运行，本报告不宣称相关加速比或显存结论。
- 调度部分为单卡、单一负载轨迹上的观察，吞吐未见提升，公平性结论仅限已测轨迹，不宣称长期无饥饿。
- 阶段一在线 Demo 为临时分享服务，链接可能失效；阶段二演示入口以仓库 README 公布的地址为准，视觉结果以固定版本截图与实测记录为验收依据。

## 10. 本次问题与处理

| 问题 | 处理方式 |
|---|---|
| 临时分享链接可能失效 | 报告中同时给出仓库内固定版本截图与验收记录，链接仅作加分项，提交当天复核可用性 |
| 视频长输入取帧成本 | 默认上限 30 秒、16 帧，界面显示取帧摘要便于核对 |
| 基座对照与微调权重混淆 | 对照模式在生成期间停用 adapter，同一份权重提供两种模式 |

