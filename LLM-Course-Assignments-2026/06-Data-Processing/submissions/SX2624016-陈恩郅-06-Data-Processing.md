# 零售数据分析代理（阶段进度：第 1–7 周）

- 学号与姓名：SX2624016 陈恩郅
- 方向：06-Data-Processing，数据处理及统计
- [独立代码仓库](https://github.com/2Orangee/retail-analysis-agent)
- [项目使用说明](https://github.com/2Orangee/retail-analysis-agent/blob/main/README.md)

本项目使用 UCI Online Retail 公开数据，逐步开发可复现的零售数据分析流程。当前已完成数据读取、清洗、特征计算、销售指标、图表、订单金额统计检验、一键流水线，以及上传文件并查看结果的网页 Demo。固定模板模式已经在真实全量数据上运行；新增的本地模型工具选择流程已通过自动测试，尚待在学生本人笔记本上进行真实模型验证。

## 阶段成果

| 阶段 | 已完成内容 | 记录 |
|---|---|---|
| 第 1 周 | 建立项目仓库，读取 CSV/Excel，记录字段与缺失值 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week01.md) |
| 第 2 周 | 处理重复、缺失、取消订单和非正数交易，记录排除原因 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week02.md) |
| 第 3 周 | 计算订单金额、月度销售额及商品和国家销售额 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week03.md) |
| 第 4 周 | 绘制三张图，比较英国与非英国订单金额 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week04.md) |
| 第 5 周 | 用模板及本地 Qwen2.5-3B 模型生成报告，记录数字核对结果 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week05.md) · [模型原始报告](https://github.com/2Orangee/retail-analysis-agent/blob/main/examples/example_report_ollama.md) |
| 第 6 周 | 串联分析流程，一条命令输出报告、图表和汇总文件 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week06.md) |
| 第 7 周 | 补齐模型工具白名单和调用流程；制作上传、查看、下载报告的网页并取得真实截图 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week07.md) · [Demo 截图](https://github.com/2Orangee/retail-analysis-agent/blob/main/examples/demo.png) |

全量数据共 541,909 行。按项目当前规则清洗后保留 392,692 行，得到 18,532 个订单，总销售额为 £8,887,208.89。第 4–7 周的运行记录和计算口径见对应周报。第 7 周自动测试为 20 项通过；网页已实际上传样例文件并生成图表及报告。

## 已发现的问题与下一步

此前协作过程保留了一份 3B 模型原始报告，人工核对发现热门商品金额的千分位写法有误，部分字段被省略。该报告不是学生本人在当前笔记本独立复现，也生成于新增工具选择功能之前。第 7 周增加了四个预设分析工具的白名单和调用记录，但当前笔记本尚未安装可用的 Ollama 模型，因此不将自动测试写成真实模型效果。曾在 E 盘准备安装文件，后按本人要求删除；后续选择安装位置并完成本人设备实测，再比较模板、旧版模型和改进后的报告。

本文件是阶段进度记录，最终实验结果和完整报告将在后续迭代中更新。
