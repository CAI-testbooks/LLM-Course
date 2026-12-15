# DataPulse-Agent 进度更新记录（第 1 次迭代更新）

> **课程名称**：《大模型原理与技术》（2026 年秋季学期）  
> **作业方向**：方向 06 —— 数据处理及统计（`06-Data-Processing`）  
> **团队成员**：`SZ2608016` 樊伟杰、`SZ2608026` 王宏远（各占 50%）  
> **独立代码仓库**：<https://github.com/fwwwwjj/DataPulse-Agent>  
> **主报告 PR**：[#119](https://github.com/CAI-testbooks/LLM-Course/pull/119)  
> **更新日期**：2026-12-15

---

## 一、本次迭代概览

在完成初版端到端分析代理与双 UCI 基准实验（PR `#119`）后，团队围绕**防幻觉数值审校精度**与 **DeepSeek LLM 客户端运行时稳定性** 两个核心工程问题进行了两轮针对性优化，全部改动均已推送至独立仓库 `main` 分支并通过自动化测试验证：

| Commit | 日期 | 优化模块 | 核心改动 |
| :--- | :--- | :--- | :--- |
| [`ca04cdc`](https://github.com/fwwwwjj/DataPulse-Agent/commit/ca04cdc8048e16df28fbff44ab2b7cfafb82a284) | 2026-12-11 | Critic 审校器 & Evidence Ledger | 收紧小数精度自适应容差，补充清洗/特征工程审计文本中的数值溯源 |
| [`113517e`](https://github.com/fwwwwjj/DataPulse-Agent/commit/113517e3ab2375e46f81be78e1c7758057e3f2d2) | 2026-12-15 | DeepSeek LLM 客户端 | 增加 API 运行时异常容错与确定性回退、剥离 `<think>` 推理块、规范 JSON 字典校验 |

---

## 二、问题发现与具体优化

### 1. 收紧 Critic 小数精度容差与审计文本溯源（`ca04cdc`）
- **问题定位**：原 `src/datapulse/report/ledger.py` 中数值比对采用统一宽松容差 `max(0.055, |val| * 0.0025)`，在面对小数值指标（如 `ROC-AUC = 0.9612`、次要检验 `p = 0.0321`、小误差 `0.0042`）时可能漏检细微编造；同时，清洗步骤与特征工程生成的确定性审计说明字符串内嵌数字未被纳入 Evidence Ledger 校验池，易产生误报。
- **改进方案**：
  - 新增 `_compute_rounding_tolerance(val, raw_token)`，按报告展示的小数位数动态计算半 ULP 舍入容差（例如 `0.9317` 展示为 `0.93` 可通过，而伪造的 `0.9612`、`0.0321`、`0.0042` 会被精准拦截）。
  - 新增 `_collect_audit_text_numbers()` 与统一数值提取正则 `_NUMERIC_TOKEN_RE`，将清洗/特征审计说明中的确定性数值纳入可信池，并在常量白名单中补充 `0.0001`（对应 `p < 0.0001`）。
  - 在 `tests/test_pipeline.py` 中新增 `test_critic_precision_aware_hallucination_guard` 单元测试验证上述正反例。

### 2. DeepSeek 客户端运行时容错与推理过程清洗（`113517e`）
- **问题定位**：`src/datapulse/llm_client.py` 中 `invoke_text` 未捕获底层 API 运行时异常（如限流、网络超时），一旦在线调用异常会直接中断 LangGraph 流水线而无法平滑降级到确定性引擎；此外，`deepseek-reasoner` 等推理模型返回文本中的 `<think>...</think>` 思考过程或结构化 `reasoning` 内容块可能混入最终 Markdown 报告，导致 Critic 误判数值幻觉；`invoke_json` 也未校验解析结果是否为 `dict`。
- **改进方案**：
  - 在 `DeepSeekClient.invoke_text` 中增加 `try/except` 异常捕获、告警日志与 `last_error` 字段记录，失败时返回 `None` 平滑回退至确定性统计合成引擎。
  - 新增 `_extract_text_content()`，自动过滤结构化 `thinking`/`reasoning` 块并剥离 `<think>...</think>` 片段，仅保留洁净正文。
  - 在 `invoke_json` 中显式校验 `isinstance(parsed, dict)`，防止非对象 JSON（如数组）触发下游解包异常。
  - 在 `tests/test_pipeline.py` 中新增 `test_deepseek_client_resilience_and_content_normalization` 单元测试覆盖上述场景。

---

## 三、测试与验证结果

在独立仓库运行完整自动化测试套件（`pytest tests/test_pipeline.py -q`）：

- **测试通过率**：**5 / 5 Passed**（较初版 PR `#119` 的 `3 / 3` 新增 2 项核心回归与容错单元测试）
  1. `test_end_to_end_commerce_regression_v3`：Passed
  2. `test_end_to_end_binary_classification_v3`：Passed
  3. `test_v1_baseline_vs_v3_and_hallucination_guard`：Passed
  4. `test_critic_precision_aware_hallucination_guard`：Passed
  5. `test_deepseek_client_resilience_and_content_normalization`：Passed

---

## 四、后续计划

- 进一步扩展异常数据边界用例（如全缺失列、零方差特征与多分类场景）的自动化测试覆盖。
- 视评审反馈持续完善 Streamlit 交互展示与报告排版细节。
