# 零售数据分析代理（阶段进度：第 1–6 周）

- 学号与姓名：SX2624016 陈恩郅
- 方向：06-Data-Processing，数据处理及统计
- [独立代码仓库](https://github.com/2Orangee/retail-analysis-agent)
- [项目使用说明](https://github.com/2Orangee/retail-analysis-agent/blob/main/README.md)

本项目使用 UCI Online Retail 公开数据，逐步开发可复现的零售数据分析流程。当前已完成数据读取、清洗、特征计算、销售指标、图表、订单金额统计检验，以及从数据输入到 Markdown 报告的一键流水线。现有报告支持固定模板和本地 Ollama 模型两种生成方式。

## 阶段成果

| 阶段 | 已完成内容 | 记录 |
|---|---|---|
| 第 1 周 | 建立项目仓库，读取 CSV/Excel，记录字段与缺失值 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week01.md) |
| 第 2 周 | 处理重复、缺失、取消订单和非正数交易，记录排除原因 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week02.md) |
| 第 3 周 | 计算订单金额、月度销售额及商品和国家销售额 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week03.md) |
| 第 4 周 | 绘制三张图，比较英国与非英国订单金额 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week04.md) |
| 第 5 周 | 用模板及本地 Qwen2.5-3B 模型生成报告，记录数字核对结果 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week05.md) · [模型原始报告](https://github.com/2Orangee/retail-analysis-agent/blob/main/examples/example_report_ollama.md) |
| 第 6 周 | 串联分析流程，一条命令输出报告、图表和汇总文件 | [周报](https://github.com/2Orangee/retail-analysis-agent/blob/main/progress/week06.md) |

全量数据共 541,909 行。按项目当前规则清洗后保留 392,692 行，得到 18,532 个订单，总销售额为 £8,887,208.89。第 4–6 周的运行记录和计算口径见对应周报。第 6 周周报记录了 17 项测试通过。

## 已发现的问题与下一步

本地 3B 模型已实际生成报告，生成过程没有回退到模板。人工核对发现热门商品金额的千分位写法有误，部分字段被省略。项目保留了模型原始输出，后续将改进提示词并评价报告准确性与洞见深度。下一阶段计划制作 CSV 上传网页，继续完善模型调用与分析工具选择。

本文件是阶段进度记录，最终实验结果和完整报告将在后续迭代中更新。
