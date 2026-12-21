# CrazyTask V3 具身智能体系统

Mohamed Abdellahi Babana · SL2624003 · 方向 03 智能体及具身智能 · 2026 年 12 月 21 日

[CrazyTask V3 源码与运行说明](https://github.com/Horma-mohamed/CrazyTask/tree/V3/Crazy%20Task%20Version%203) · [仿真环境配置与启动说明](https://github.com/Horma-mohamed/CrazyTask/blob/V3/Crazy%20Task%20Version%203/LOCAL_MOUSE.md)

## 仿真演示

- [香蕉任务：找到香蕉并在旁边降落](https://drive.google.com/file/d/1rshXZOK2Rkw_TYyZm6mE4X47EybKrVEU/view?usp=sharing)
- [斑马玩偶：确认目标并在附近地面降落](https://drive.google.com/file/d/1HsADIOOQsIuJ6UUugxyVwmc55he0fbZO/view?usp=sharing)
- [斑马玩偶未确认：两次有效命中未达到确认门槛](https://drive.google.com/file/d/1oZYGOZ0uzaQM9HYs512WUntYbgXPV60B/view?usp=sharing)
- [区域搜索与巡视：找寻未确认时的回退过程](https://drive.google.com/file/d/11SF1l-hCZtaQWEcC_tAQci-sW5ThQmKi/view?usp=sharing)。该次试验将吉他误解析为 `giraffe`，录像用于展示区域搜索与恢复流程。

## 一、项目目标与方案迭代

CrazyTask 在 Gazebo 仿真中将自然语言指令转换为可执行的无人机任务。通过三阶段实验，我们逐步将目标识别、任务决策和航迹执行分配给不同组件，并用观测和遥测核验任务结果。

| 阶段 | 实测结果与调整原因 |
| --- | --- |
| **阶段 1 · SmolVLM 医疗箱识别** | SmolVLM 判断图像中的急救标记是否可见，移动距离与任务步骤由预设流程约束。一次试飞起飞至约 0.50 米，沿预设航点前进 0.35 米，两帧图像均判断标记可见，最终返航降落，共 5 步，耗时约 50.3 秒。目标移至侧方后，部分试飞出现掉高、航点未到达或相机帧更新失败。另一次飞完绕行后未能重新确认标记，系统返航降落。 |
| **阶段 2 · Jevol-0.6B 与 Qwen** | Jevol 根据实时画面提出转向和位移，一次橙色盒子试验执行了三次导航动作并返航降落。该次完成判定来自 Qwen 的纯文本复核，缺少独立视觉证据。其他试验还出现任务改写错误、Qwen 复核达到 120 秒超时和飞行掉高。无模型的脚本试飞也记录过掉高。 |
| **阶段 3 · CrazyTask V3** | 在上游无人机语义搜索项目的基础上加入结构化子目标计划、动作结果回传、按结果推进或终止，以及目标旁地面降落与触地验证。区域搜索用于直接扫描未确认目标的情况，当前仍在开发。 |

参考工作　[Spatial-Semantic Reasoning using Large Language Models for Efficient UAV Search Operations（ECMR 2025）](https://doi.org/10.1109/ECMR65884.2025.11163229) · [上游 UAV-LLM-Semantic Reasoning 仓库](https://github.com/larics/UAV-LLM-semantic-reasoning)。

## 二、V3 感知、规划与工具执行

本地 Qwen 将“找到香蕉并在旁边降落”拆为 `find(banana)` 和 `land_beside(banana)`。框架校验动作和依赖关系。云端 YOLO11 Large 返回检测框，框架将检测与相应无人机位姿配对，并对投影到地图上的命中进行聚类。同一目标需要至少三个空间一致的有效命中才能确认，累计命中数本身并不能保证形成有效聚类。

搜索工具返回确认结果后，Qwen 选择下一子目标。框架检查候选降落位置的净空，执行航迹，并用触地遥测核验结果。区域巡视是找寻阶段的内部工具。当前公开版本支持 `find` 和 `land_beside` 两种用户级动作，后者表示在目标附近的地面降落。独立的 `inspect` 子目标和在家具表面着陆仍需开发与验证。

## 三、合成轨迹与实验结果

### 数据准备与轨迹样例

以 12 月 19 日的一次 Gazebo 香蕉任务日志为源，按事件顺序提取了 21 条合成轨迹记录。提取时筛除了启动信息、重复告警和本机路径，保留用户指令、模型计划、检测事件、飞行指令及执行结果。下表是该轨迹的可读摘录。连续检测和飞行指令按阶段合并，坐标保留至毫米，原始数值保存在本地 JSONL 文件中。

| 阶段 | 数据来源 | 清理后的记录示例 |
| --- | --- | --- |
| 1. 输入与规划 | 用户指令、Qwen 计划 | `Find the banana and land beside it` → `find(banana)` → `land_beside(banana)` |
| 2. 起飞与搜索 | 飞行指令 | 起飞至 2.40 m，转向扫描，开始执行搜索轨迹。 |
| 3. 目标确认 | YOLO 检测与投影结果 | 接受 4 次香蕉命中，估计位置为 `(2.091, 5.253, 0.663) m`。直接搜索确认后跳过区域搜索。 |
| 4. 任务推进 | 工具结果、Qwen 决策 | `find` 返回成功，Qwen 选择第二个子目标 `land_beside`。 |
| 5. 降落验证 | 飞行指令、触地遥测 | 末次触地采样为 `(1.552, 5.063, 0.015) m`，与香蕉估计位置的水平距离为 0.571 m。 |
| 6. 完成 | 任务结果 | 两个子目标均验证成功，共 8 条飞行指令。 |

轨迹样例来自单次成功运行。以下成功率统计使用 12 月 21 日的独立批次。

### 任务评估

下表统计 12 月 21 日可核对的同批次日志，包含已启动但未完成的运行。飞行动作按日志中的起飞、航点移动、开始执行轨迹及降落指令计数。命令数衡量执行步骤，任务成功另由观测和遥测判定。香蕉和斑马玩偶使用同一标准，即确认目标并在附近安全地面降落。原始斑马指令还包含床面措辞，床面和桌面降落属于后续扩展。

| 用户任务 | 已核实成功／已启动 | 飞行动作数 | 结果 |
| --- | --- | --- | --- |
| 找到香蕉并在旁边降落 | **2／6** | 两次成功均为 **8** | 两次均确认目标并验证触地。实测触地点距香蕉**估计位置**约 0.55 和 0.56 米。另四次日志未记录任务完成。 |
| 找到斑马玩偶并在旁边安全降落 | **2／4** | 两次成功均为 **8** | 两次确认玩偶并验证附近地面触地。另一次获得两次有效命中后未能确认玩偶，随后返航并验证触地。还有一次日志在扫描阶段结束。 |
| 寻找场景中不存在的吉他并检查 | **0／2 正确执行原指令** | 完整搜索 **70**，提前结束的运行 **2** | 两次均将吉他误解析为 `giraffe`，且遗漏检查动作。其中一次走完区域搜索流程，放弃任务并验证恢复降落。该结果用于分析任务理解、区域搜索与恢复流程。 |

**运行日志与数据。** [V3 运行日志索引](https://github.com/Horma-mohamed/CrazyTask/blob/V3/Crazy%20Task%20Version%203/evaluation/run-logs/README.md)汇总 16 次已保存的尝试，其中 15 次进入起飞阶段。[逐次运行 CSV](https://github.com/Horma-mohamed/CrazyTask/blob/V3/Crazy%20Task%20Version%203/evaluation/run-logs/v3-attempts.csv)记录批次、任务、步数、任务结果与恢复结果；[运行日志摘录](https://github.com/Horma-mohamed/CrazyTask/blob/V3/Crazy%20Task%20Version%203/evaluation/run-logs/v3-excerpts.md)列出各次运行的可核对事件。上表的成功率仍使用 12 月 21 日的 12 次报告批次。

[早期 SmolVLM、Jevol 与无模型脚本控制日志摘录](https://github.com/Horma-mohamed/CrazyTask/blob/V3/Crazy%20Task%20Version%203/evaluation/run-logs/prototype-excerpts.md)供查阅原型实验及失败原因。早期原型不计入 V3 成功率。

香蕉与斑马玩偶验证了同一房间内的跨目标识别。跨房间泛化仍需实验验证。

## 四、区域搜索的现状与下一步

吉他试验触发了区域搜索。首次候选列表中的 R2 只包含沙发，Qwen 却为该区域选择了键盘作为巡视重点，执行器实际巡视了沙发。候选区域在每轮更新后重新编号，R2 又分别指向其他沙发和斑马玩偶附近，导致日志中的编号难以用于跨轮跟踪。该次试验共进行了六轮区域选择，最终仅验证了搜索预算内的终止与恢复降落。由于计划从起点就使用了错误的目标类别，本次结果也暴露了起飞前校验原始目标和动作的必要性。

后续将测试基于地标与目标相关性加权的区域排序，并核验所选关注物体确实属于对应候选区域。计划比较区域巡视次数、目标确认时间和搜索预算耗尽时的恢复结果。改进方案仍处于测试阶段，尚无可报告的性能增益。
