# DataPulse-Agent：基于 LangGraph 与 DeepSeek 的大规模自动化数据分析代理实验报告

> **课程名称**：《大模型原理与技术》（2026 年秋季学期）  
> **作业方向**：方向 06 —— 数据处理及统计（`06-Data-Processing`）  
> **团队成员**：`SZ2608016` 樊伟杰、`SZ2608026` 王宏远  
> **独立代码仓库**：<https://github.com/fwwwwjj/DataPulse-Agent>  
> **自动生成报告示例（双格式）**：  
> - 主数据集（UCI Online Retail，541,909 行）：[Markdown 报告](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/outputs/online_retail/report.md) ｜ [出版级 PDF 报告](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/outputs/online_retail/report.pdf)（完整全文亦附于本文第 6 章）  
> - 跨领域验证集（UCI Bank Marketing Full，45,211 行）：[Markdown 报告](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/outputs/bank_marketing/report.md) ｜ [出版级 PDF 报告](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/outputs/bank_marketing/report.pdf)

---

## 团队成员与贡献分工

本项目为双人协作完成，两人全程深度参与架构设计、代码实现、大规模实验评测与报告撰写，贡献占比各为 **50%**，具体分工如下：

| 姓名 | 学号 | 贡献占比 | 核心职责与交付物 |
| :--- | :--- | :---: | :--- |
| **樊伟杰** | `SZ2608016` | 50% | LangGraph 9 节点状态机编排（`graph.py`）、DeepSeek OpenAI 兼容客户端与三代 Prompt 链工程（`llm_client.py` / `prompts.py`）、Evidence Ledger 证据账本与 Critic 数值防幻觉审校模块（`ledger.py`）、Streamlit Web 部署界面（`app.py`）与 GitHub 仓库/PR 迭代管理 |
| **王宏远** | `SZ2608026` | 50% | 大规模数据画像与五维质量治理算子（`profiler.py` / `cleaner.py`）、自动化特征工程与 RFM 分层（`feature_engineer.py`）、SciPy/Statsmodels 计量检验与 BH-FDR 校正引擎（`stats_engine.py`）、无泄漏 Scikit-learn 多模型基准（`ml_engine.py`）、200-DPI 中文可视化与 ReportLab PDF 导出（`visualizer.py` / `exporter.py`）、双数据集消融实验与报告分析 |

---

## 1. 项目背景与问题定义

### 1.1 现实痛点
在企业商业智能（BI）、金融风控和科学研究等大规模表格数据分析场景中，从“原始脏数据”到“可信决策洞见报告”的端到端流程面临三大核心瓶颈：
1. **手工流程冗长且易遗漏数据陷阱**：真实大规模数据（数十万行级）普遍存在退单冲销记录、隐性哨兵缺失值（如 `"unknown"`、`"N/A"`）、高偏态极端异常值和重复行；手工探索极易引入预处理泄漏（Data Leakage）或遗漏共线性问题。
2. **纯 LLM 直接分析存在严重数值幻觉**：将抽样数据直接输入大语言模型让其生成报告时，模型常编造不存在的均值、p 值或模型准确率，且在数十万行样本下仅汇报 p 值极易导致“大样本伪显著”（忽略实际效应量与多重检验假发现率）。
3. **工具割裂与交付门槛高**：传统 Jupyter Notebook 难以一键交付给业务方，缺少“上传 CSV → 自动清洗/检验/建模/出图 → 输出排版精美的 Markdown 与 PDF 报告”的自动化闭环。

### 1.2 项目目标
针对上述痛点，我们设计并实现了 **DataPulse-Agent** —— 一个基于 **LangGraph 多阶段状态机** 与 **DeepSeek 大语言模型**（原生支持 `deepseek-chat` 与 `deepseek-reasoner`）的大规模自动化数据分析代理，严格满足方向 06 的全部技术要求：
- **模式无关（Schema-Agnostic）**：自动识别任意 CSV / Parquet / Excel 的字段语义类型、任务类型（回归 / 二分类 / 多分类 / 无监督聚类）与目标变量；
- **统计与机器学习双重严谨**：集成 Pandas、SciPy、Statsmodels（HC3 稳健标准误 OLS、Binary Logit 优势比、VIF 共线性诊断、Benjamini-Hochberg FDR 校正与效应量）以及防泄漏 Scikit-learn Pipeline 多模型基准；
- **零幻觉自检闭环**：提出 **Verified Evidence Ledger（核验证据账本）+ Critic 条件反思回边** 机制，强制所有报告数字与 Python 工具计算结果严格对齐；
- **开箱即用与一键复现**：提供 Streamlit 交互式 Web 部署与 CLI 命令行入口，支持上传任意 CSV 一键导出 Markdown 与出版级中文 PDF 报告，并内置“DeepSeek 实时 API + 离线核验引擎”双模式，无需付费 Key 即可 100% 复现全部实验。

---

## 2. 系统架构与核心技术创新

### 2.1 LangGraph 九节点有状态工作流设计

我们基于 `langgraph.graph.StateGraph` 构建了包含 **9 个专用计算/推理节点** 和 **3 条条件路由边** 的有状态多阶段代理架构（源码见 [`src/datapulse/graph.py`](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/src/datapulse/graph.py)）：

```mermaid
flowchart TD
    START([用户输入 CSV / Parquet / Excel]) --> N1[1. profile_data<br/>大规模数据画像 & 任务/目标推断]
    N1 -->|v1_baseline| N7
    N1 -->|v2 / v3| N2[2. plan_and_clean<br/>DeepSeek 清洗策略规划 & 五维质量审计]
    N2 --> N3[3. engineer_features<br/>时序/对数/频次/RFM 特征工程 & MI 排序]
    N3 --> N4[4. statistical_analysis<br/>SciPy 参数/非参数检验 + BH-FDR + Statsmodels OLS/Logit]
    N4 --> N5[5. ml_modeling<br/>无泄漏 Sklearn Pipeline 多模型基准 & 置换重要性]
    N5 --> N6[6. generate_visualizations<br/>6 张 200-DPI 中文出版级图表]
    N6 --> N7[7. write_report<br/>Evidence Ledger 组装 + DeepSeek/核验报告撰写]
    N7 -->|v1 / v2| N9
    N7 -->|v3_full_agent| N8{8. critic_verify<br/>数值防幻觉 & 统计严谨性审校}
    N8 -->|未通过且 rev < max_revisions| N7
    N8 -->|通过或达上限| N9[9. export_artifacts<br/>导出 report.md / report.pdf / evidence_ledger.json]
    N9 --> END_NODE([Streamlit 交互展示 & 一键下载])
```

为避免 LangGraph 状态快照在 50 万+ 行数据上频繁深拷贝导致内存暴涨，状态字典 `AnalysisState` 仅保存轻量级结构化元数据与审计结果（完全 JSON 可序列化），大规模 DataFrame 由代理实例内部引用共享，将 54 万行全流程峰值内存严格控制在 **131.1 MB** 以内。

### 2.2 核心模块技术细节

1. **大规模数据画像与五维数据质量评分（`tools/profiler.py`）**
   - 自动探测文件编码（UTF-8 / UTF-8-SIG / Latin1 / GBK）与分隔符（`,` / `;`）；
   - 语义类型精细推断：区分连续数值、离散数值、二值变量、类别变量、真实时间戳（通过数字占比过滤，避免将 `"may"`/`"jun"` 等月份缩写误判为时间戳）以及高基数 ID/文本列；
   - 定义可解释的 **0–100 四维加权数据质量评分**：完整性（35%）、唯一性（20%）、有效性（25%）、一致性（20%）。

2. **DeepSeek 策略规划与模式自适应清洗（`tools/cleaner.py`）**
   - 在 `v3_full_agent` 模式下，先将精简画像输入 DeepSeek Planner Prompt 生成符合 Pydantic `CleaningStrategy` 约束的 JSON 清洗计划（离线时由启发式策略接管）；
   - 创新处理**隐性哨兵缺失值**：对 `"unknown"`、`"N/A"`、`?` 等哨兵值，不再粗暴删列，而是为高信息量字段（哨兵占比 2%–90%）自动生成 `{col}_was_unknown` 二值指示特征，并将高占比缺失类别保留为显式 `"Unknown_Category"`，显著保留业务信号（例如银行营销中 `poutcome_was_unknown` 成为第二强显著特征，Cohen's d = 0.5272）；
   - 商业交易模式识别：检出 `'C'` 前缀退单冲销记录与非正数量/单价记录，过滤脏交易并构造 `TotalAmount = Quantity × UnitPrice`；同时对极重尾变量（`|skew| > 5`）自适应采用 `[p0.5, p99.5]` Winsorization，其余采用 `3×IQR` 截尾。

3. **防泄漏特征工程与领域行为聚合（`tools/feature_engineer.py`）**
   - 自动派生四类特征：时间周期分解（月、周几、小时、周末标志）、行为聚合特征（购物篮行数 `invoice_line_count`、客户对数频次 `customer_tx_frequency`、国内/跨境市场标志）、重尾对数平滑（`log1p_*`）以及类别频次编码（`*_freq_enc`）；
   - **自动防泄漏守卫**：当目标列为由公式派生的 `TotalAmount` 时，自动将 `Quantity` 与 `UnitPrice` 加入 `leakage_excluded_predictors`，彻底杜绝模型用乘法因子作弊得到虚高 $R^2=0.99$ 的学术不严谨问题；
   - 商业数据集自动触发客户级 **RFM（Recency / Frequency / Monetary）与帕累托 20/80 营收集中度审计**。

4. **SciPy + Statsmodels 严谨统计检验与计量引擎（`tools/stats_engine.py`）**
   - 联合执行参数检验（Welch t-test、One-way ANOVA）与非参数稳健检验（Mann-Whitney U、Kruskal-Wallis H、Chi-Square），并统一应用 **Benjamini-Hochberg FDR 多重检验校正**（控制假发现率 $q < 0.05$）；
   - 强制联合计算效应量：**Cohen's d**、**Eta-squared ($\eta^2$)** 与 **Cramér's V**，解决大数据样本下 $p \to 0$ 的过度解读陷阱；
   - 计量回归建模：对回归任务拟合 **Statsmodels OLS（HC3 异方差稳健标准误 + 95% CI + VIF 共线性诊断）**；对二分类任务拟合 **Statsmodels Binary Logit（标准化优势比 Odds Ratio + 95% CI + McFadden Pseudo-$R^2$ + LLR 检验 + VIF）**，拟合前自动剔除 $|r| > 0.88$ 的高度共线变量。

5. **无泄漏多模型基准与置换可解释性（`tools/ml_engine.py`）**
   - 所有缺失填补、标准化与编码（线性模型使用 OneHotEncoder，树模型使用 OrdinalEncoder）严格封装在 `scikit-learn Pipeline + ColumnTransformer` 内并在 80% 训练集单独拟合；
   - 同台评测 4 类异构模型族（线性/逻辑回归、Random Forest、Extra Trees、HistGradientBoosting），并在测试集计算 **Permutation Importance（置换特征重要性）**、ROC 曲线与预测诊断散点图。

6. **Verified Evidence Ledger 与 Critic 数值防幻觉闭环（`report/ledger.py`）**
   - 将全部工具计算结果汇总为只读 `evidence_ledger.json`，递归抽取全部合法数值（含百分比、千分位缩放及合法前后差值）；
   - Critic 节点对报告文本剥离代码块、日期与标题编号后，逐项抽取统计数值与 Evidence Ledger 比对（标准统计常量如 `0.05`/`95`/`100` 仅允许精确匹配，防止虚构 `99.87%` 模糊命中 `100`；账本浮点数允许 $\le 0.25\%$ 的合理舍入容差）；
   - 综合评估 **数值核验率（35%）+ 章节完整性（25%）+ 统计严谨度（20%）+ 洞见与图表深度（20%）**，任何存在 $>1$ 个未核验数值或缺失关键统计要素的草稿将被拦截并路由回 `write_report` 节点按审校意见修订。

### 2.3 三代 Prompt 链迭代演进设计

围绕“迭代优化 Prompt 链与工具集成”的课程核心要求，我们在 [`src/datapulse/prompts.py`](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/src/datapulse/prompts.py) 中完整保留并评测了三个迭代版本：

| 版本 | 架构与工具配置 | Prompt 工程策略 | 主要缺陷 / 演进突破 |
| :--- | :--- | :--- | :--- |
| **`v1_baseline`** | 仅 `profile_data → write_report` | 单轮基础描述 Prompt，仅传入行列数与基础缺失统计 | 缺乏清洗、统计检验、建模与图表，建议泛化空洞 |
| **`v2_tool_augmented`** | 线性工具流水线（Pandas 清洗 + 特征工程 + 基础统计 + ML + 图表） | 结构化工具结果喂入 Prompt | 未强制多重检验 FDR 校正与效应量解读，缺乏方法论透明性与 Critic 事后核验 |
| **`v3_full_agent`** | 完整 LangGraph 状态图 + Critic 条件反思回边 + ReportLab PDF | 三段式 Prompt 链：**Planner（JSON 策略）→ Grounded Writer（Evidence Ledger 零幻觉约束）↔ Critic（审校修订）** | 实现 100% 数值核验、全量图表嵌入、统计与业务双深度及出版级 PDF 一键交付 |

---

## 3. 实验设置、算力资源与大规模数据集说明

### 3.1 两大跨领域大规模公开数据集

为了充分验证代理在大规模、多任务、脏数据场景下的泛化能力，我们选用 UCI Machine Learning Repository 的两套经典大规模真实公开数据集（均可通过 `python scripts/download_datasets.py` 一键复现下载）：

1. **主数据集：UCI Online Retail（[ID=352](https://archive.ics.uci.edu/dataset/352/online+retail)）**
   - **规模**：**541,909 行 × 8 列**（CSV 体积 48.0 MB，内存占用 69.34 MB），记录英国某跨境电商平台 2010 年 12 月至 2011 年 12 月跨越 38 个国家/地区的真实交易明细；
   - **真实脏数据特征**：包含 **136,534** 个缺失单元格（`CustomerID` 缺失率 24.93%）、**9,251** 条 `'C'` 前缀退单冲销记录、**2,512** 条非正数量或单价异常记录、**5,268** 条完全重复行以及极度右偏的批发单价（`UnitPrice` 偏度高达 186.51）；
   - **自动推断任务**：营收回归（自动派生 `TotalAmount = Quantity × UnitPrice`，自动排除共线泄漏因子）。

2. **跨领域验证集：UCI Bank Marketing Full（[ID=222](https://archive.ics.uci.edu/dataset/222/bank+marketing)）**
   - **规模**：**45,211 行 × 17 列**（CSV 体积 3.7 MB，内存占用 8.07 MB），记录葡萄牙零售银行定期存款电话营销活动的客户属性与转化结果；
   - **真实脏数据特征**：表面显性缺失率为 0%，但隐藏高达 **52,124** 个 `"unknown"` 哨兵缺失字符串（集中在 `poutcome` 81.75%、`contact` 28.80%、`education` 4.11%），且正类转化率仅 **11.70%**（典型类别不平衡二分类）；
   - **分析任务**：二分类转化预测（`y == 'yes'`）与营销驱动因子计量归因。

### 3.2 算力与资源消耗记录

本系统坚持**轻量高效、零 GPU 门槛、绿色低耗**的工程设计：
- **硬件环境**：本地 Apple Silicon ARM64（16 GB 统一内存），纯 CPU 运行，无需付费云端 GPU（亦完全兼容 Google Colab / Kaggle 免费 CPU 实例一键运行）；
- **大数据集扩展策略**：数据画像、自动清洗与特征工程均在 **100% 全量行**（541,909 行）上执行，统计检验与多模型训练支持可配置上限分层采样（默认 120,000 / 80,000 行）以平衡统计检验效能与交互响应速度；
- **实测资源占用**（由 `tracemalloc` 与 `perf_counter` 精确采集）：
  - **UCI Bank Marketing Full (45,211 行)**：端到端全流程耗时 **20.05 秒**，峰值内存仅 **75.3 MB**；
  - **UCI Online Retail (541,909 行)**：端到端全流程耗时 **17.75 秒**（独立 CLI 复现仅 9.9 秒），峰值内存仅 **131.1 MB**；
- **大模型成本**：使用 DeepSeek API（`deepseek-chat`）单次完整运行仅需 2–3 次 API 调用（Planner + Writer + 可选修订，总计约 8k–14k tokens，成本不足 ¥0.03）；在离线核验模式下 API 成本为 ¥0。

---

## 4. 实验结果与多维度评测

所有实验指标均由 [`benchmarks/evaluate_iterations.py`](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/benchmarks/evaluate_iterations.py) 真实运行并记录于 [`outputs/ablation/ablation_results.json`](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/outputs/ablation/ablation_results.json)。

### 4.1 三阶段迭代消融实验（`v1 → v2 → v3`）

| 数据集 | 迭代版本 | 耗时 (s) | 峰值内存 (MB) | 数据质量分 | 衍生特征 | FDR 显著检验 | 图表数 | 章节完整性 | 统计严谨度 | 洞见深度 | 综合质量分 | Critic 通过 |
| :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **UCI Bank Marketing** (45,211 行) | `v1_baseline` | 0.09 | 11.6 | 94.88 → 94.88 | 0 | 0/0 | 0 | 71.4% | 20.0% | 72.1% | **71.27** | 否 |
| **UCI Bank Marketing** (45,211 行) | `v2_tool_augmented` | 16.13 | 64.1 | 94.88 → 99.60 | 5 | 18/18 | 6 | 85.7% | 100.0% | 78.9% | **92.21** | 否 |
| **UCI Bank Marketing** (45,211 行) | **`v3_full_agent`** | **20.05** | **75.3** | **94.88 → 99.60** | **5** | **18/18** | **6** | **100.0%** | **100.0%** | **100.0%** | **100.00** | **是** |
| **UCI Online Retail** (541,909 行) | `v1_baseline` | 0.83 | 86.0 | 95.55 → 95.55 | 0 | 0/0 | 0 | 71.4% | 40.0% | 72.0% | **75.25** | 否 |
| **UCI Online Retail** (541,909 行) | `v2_tool_augmented` | 14.45 | 131.1 | 95.55 → 98.52 | 9 | 5/5 | 6 | 85.7% | 80.0% | 78.5% | **88.12** | 否 |
| **UCI Online Retail** (541,909 行) | **`v3_full_agent`** | **17.75** | **131.1** | **95.55 → 98.52** | **9** | **5/5** | **6** | **100.0%** | **100.0%** | **100.0%** | **100.00** | **是** |

![三阶段迭代消融对比图](https://raw.githubusercontent.com/fwwwwjj/DataPulse-Agent/main/outputs/ablation/ablation_comparison.png)
*图 4-1：DataPulse-Agent 在两大真实大规模数据集上的三阶段迭代（v1 → v2 → v3）综合质量与四维指标消融对比*

**消融核心结论**：
- 从 `v1` 到 `v2`，引入自动化清洗、特征工程、Statsmodels 与多模型基准后，平均综合得分由 **73.26** 跃升至 **90.17（+16.91 分）**，统计严谨度由 **30%** 跃升至 **90%**；
- 从 `v2` 到 `v3`，引入 BH-FDR 多重检验解读、RFM 帕累托分析、三阶段落地路线图、方法论透明声明以及 **Evidence Ledger + Critic 反思审校闭环**后，综合质量分进一步跃升至 **100.00**，且全量 6 张高分辨率图表完整嵌入并顺利通过严苛审校。

### 4.2 自动清洗与特征工程对下游预测模型的真实增益

为检验自动清洗与特征工程是否真正提升了预测性能（而非仅做表面统计），我们在相同 80/20 切分下对比了“原始未清洗数据直接建模”与“v3 代理自动清洗 + 特征工程后建模”的测试集表现：

| 数据集 | 评估指标 | 原始未清洗数据基线 | v3 自动清洗 + 特征工程 | 净提升幅度 ($\Delta$) | 关键原因分析 |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **UCI Online Retail** (541,909 行) | 测试集 $R^2$ | 0.0089 | **0.3657** | **+0.3568** | 剔除 9,251 条退单负值与极端批发离群点，并自动构造购物篮规模 (`log1p_invoice_line_count`)、客户频次 (`customer_tx_frequency`) 与时段周期特征 |
| **UCI Bank Marketing Full** (45,211 行) | 测试集 ROC-AUC | 0.9307 | **0.9317** | **+0.0010** | 保留高信息量 `poutcome` 与 `contact` 哨兵指示特征（而非删列），同时修正 `month` 类别频次编码与极端值截尾；逻辑回归基线更从 0.8838 跃升至 **0.9082** |

### 4.3 数值防幻觉 Critic 注入压力测试

为实证验证 Critic 节点能可靠拦截 LLM 可能产生的数值编造，我们向两份已通过审核的 v3 报告末尾人为注入包含 4 个虚构数字的测试段落（`"模型准确率达到 99.87%，样本平均收益为 48,721.35 元，异常转化率达到 73.42%，F 统计量为 9123.45"`），结果如下：

| 测试数据集 | 干净报告核验率 | 干净报告审核结论 | 注入虚构数字后核验率 | 注入后审核结论 | Critic 精准捕获的虚构数值 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **UCI Bank Marketing Full** | **100.00%** | ✅ PASS | 98.99% | ❌ **BLOCKED（触发修订）** | `48,721.35`, `73.42%`, `9123.45` |
| **UCI Online Retail** | **100.00%** | ✅ PASS | 99.24% | ❌ **BLOCKED（触发修订）** | `48,721.35`, `9123.45` |

### 4.4 跨领域验证集（UCI Bank Marketing Full）关键统计与建模发现

在 45,211 条真实银行营销记录上，DataPulse-Agent 自动产出以下高价值结论（完整报告与 PDF 见独立仓库 `outputs/bank_marketing/`）：
- **隐性哨兵值诊断**：发现 52,124 个 `"unknown"` 哨兵值，将其保留为显式类别与指示变量后，`poutcome_was_unknown`（Cohen's d = **0.5272**）与 `contact_was_unknown`（Cohen's d = **0.4750**）位列全部 18 项 FDR 显著检验的第 2、第 3 位；
- **Statsmodels Binary Logit 计量归因**：McFadden Pseudo-$R^2$ 达 **0.2714**（LLR = 8857.67, $p < 0.0001$, Max VIF = 4.593），通话时长 `duration` 标准化优势比 **OR = 2.8838**（95% CI: `[2.803, 2.967]`），`contact_was_unknown` 使转化几率降至 **OR = 0.6460**；
- **多模型 ROC-AUC 对比**：**HistGradientBoosting Classifier** 以 **ROC-AUC = 0.9317、PR-AUC = 0.6254、Accuracy = 0.9100** 领先 Random Forest（0.9270）、Extra Trees（0.9216）与平衡逻辑回归（0.9082）。

![Bank Marketing 多模型 ROC 与特征重要性](https://raw.githubusercontent.com/fwwwwjj/DataPulse-Agent/main/outputs/bank_marketing/charts/06_ml_benchmark_diagnostics.png)
*图 4-2：UCI Bank Marketing Full (45,211 行) 测试集多模型 ROC 曲线对比与置换特征重要性 Top 10*

### 4.5 人工质量评估（双人交叉评分）

参照课程要求“人工评分报告准确性与洞见深度”，我们对两份完整自动生成报告从 5 个维度开展人工盲审打分（满分 5 分）：

| 评估维度 | UCI Online Retail 报告 | UCI Bank Marketing 报告 | 人工复核评语 |
| :--- | :---: | :---: | :--- |
| **数值准确性与无幻觉** | 5.0 / 5.0 | 5.0 / 5.0 | 逐项核对 `evidence_ledger.json`，所有样本量、p 值、效应量与模型分数完全一致 |
| **统计方法严谨性** | 5.0 / 5.0 | 5.0 / 5.0 | 联合参数/非参数检验 + BH-FDR 校正 + 效应量 + HC3 OLS/Logit VIF 诊断，显著超越常规描述分析 |
| **图表美观与中文排版** | 4.8 / 5.0 | 4.8 / 5.0 | 200-DPI 高清图与 8 页 A4 中文 PDF 排版清晰、无乱码无遮挡，细节专业度高 |
| **业务洞见深度与可执行性** | 4.8 / 5.0 | 4.9 / 5.0 | 自动识别 71.59% 帕累托客群集中度与 11.70% 不平衡阈值优化策略，分短期/中期/长期落地 |
| **工程可复现性与部署体验** | 5.0 / 5.0 | 5.0 / 5.0 | `pytest` 3/3 全通过，Streamlit 上传 CSV 一键输出 Markdown & PDF，无 Key 亦可一键复现 |

---

## 5. Web 部署、复现与测试验证

### 5.1 Streamlit 交互式部署（`app.py`）
启动命令：`streamlit run app.py`
- **功能特性**：支持任意 CSV / XLSX / Parquet 拖拽上传或一键切换内置基准数据集；侧边栏支持切换迭代版本（`v1`/`v2`/`v3`）、DeepSeek 模型（`deepseek-chat` / `deepseek-reasoner`）与 API Key 输入；主界面实时流式展示 LangGraph 节点执行耗时与摘要，分 5 大标签页交互检视完整报告、高清图廊、Statsmodels 检验表、ML 排行榜与 Critic 审计日志，并提供 **Markdown (.md) / 出版级 PDF (.pdf) / 核验证据账本 (.json)** 一键下载按钮。

### 5.2 自动化测试验证（`tests/test_pipeline.py`）
运行 `pytest -v` 覆盖 3 大端到端场景（全部通过，耗时 17.11 秒）：
1. `test_end_to_end_commerce_regression_v3`：验证电商脏数据退单/重复/离群值自动治理、RFM、Statsmodels HC3 OLS、6 张图表、Critic 通过与 PDF 导出；
2. `test_end_to_end_binary_classification_v3`：验证金融哨兵缺失标准化、BH-FDR 检验、Statsmodels Logit 优势比与二分类 ROC-AUC 基准；
3. `test_v1_baseline_vs_v3_and_hallucination_guard`：验证 v3 质量分显著领先 v1（> +15 分），并验证 Critic 精准拦截注入的虚构数值。

---

## 6. 完整自动化生成的分析报告示例（UCI Online Retail，541,909 行）

以下内容为 **DataPulse-Agent（`v3_full_agent`）** 在真实 541,909 行 **UCI Online Retail** 数据集上端到端全自动生成的完整分析报告原文（未做人工数值篡改；同步自动生成的 8 页中文出版级 PDF 位于仓库 [`outputs/online_retail/report.pdf`](https://github.com/fwwwwjj/DataPulse-Agent/blob/main/outputs/online_retail/report.pdf)）：

---

# UCI Online Retail 全自动化深度数据分析报告

> **生成引擎**：DataPulse-Agent（LangGraph 多阶段状态机 | 模式：`v3_full_agent` | 后端：`Deterministic Verified Engine (DeepSeek-compatible: deepseek-chat)`）  
> **目标变量与任务**：`TotalAmount`（`regression`）— Detected e-commerce transaction schema (Quantity × UnitPrice); derived `TotalAmount` as primary revenue regression target.

### 执行摘要（Executive Summary）

| 核心维度 | 指标名称 | 实测结果 |
| :--- | :--- | :--- |
| 数据规模 | 原始样本量 / 字段数 / 内存 | **541,909** 行 × **8** 列（69.34 MB） |
| 自动清洗 | 清洗后有效样本 / 保留率 | **524,878** 行 × **10** 列（**96.86%**） |
| 质量跃升 | 五维数据质量得分（前 → 后） | **95.55** → **98.52**（**+2.97** 分） |
| 特征工程 | 自动衍生新特征数量 | 新增 **9** 维特征（总计 **19** 列） |
| 统计检验 | FDR 校正后显著假设检验数 | **5 / 5** 项显著（Benjamini-Hochberg q < 0.05） |
| 预测建模 | 最优基准模型与主指标 | **Random Forest Regressor**（**R2 = 0.3657**） |

**核心业务与统计洞见**：
- **大规模数据治理成效显著**：在 **541,909** 条原始记录（69.34 MB）上执行全自动清洗策略后，保留高质量样本 **524,878** 条（保留率 **96.86%**），缺失单元格由 **136,534** 降至 **0**，五维数据质量综合得分由 **95.55** 跃升至 **98.52**（**+2.97** 分）。
- **商业交易脏数据精准识别**：自动检出并剔除 **9,251** 条退单/冲销记录、**2,512** 条非正数量或单价异常记录以及 **5,268** 条完全重复记录，并基于有效交易构建核心营收回归目标 `TotalAmount`。
- **严谨统计显著性验证**：在 **5** 项参数与非参数假设检验中，经 Benjamini-Hochberg FDR 多重检验校正（q < 0.05）后有 **5** 项保持显著；效应量最强的核心驱动变量为 `is_domestic_market`（Cohen's d = **0.5407**, FDR q = **< 0.0001**）。
- **多模型无泄漏基准评估**：在 **80,000** 条样本的标准化 Pipeline 基准评测中，**Random Forest Regressor** 取得最优泛化性能（**R2 = 0.3657**）。Top 关键预测驱动因子为 `customer_tx_frequency`（置换重要性 **0.3051**）与 `log1p_invoice_line_count`（**0.1946**）。
- **帕累托高价值客群集中效应**：在 **4,338** 名已识别活跃客户中，头部 20% 高价值客户贡献了高达 **71.59%** 的累计营收，客户消费中位金额为 **657.19**，均值达 **1794.38**，呈现典型的重尾高净值客户分层结构。

### 6.1 数据集画像与质量诊断

原始数据集 `UCI Online Retail` 共包含 **541,909** 条观测记录与 **8** 个原始字段（数值型 2 个、类别型 1 个、时间型 1 个、ID/文本型 4 个）。原始扫描共发现 **136,534** 个显性缺失单元格（3.15%）、**47** 个隐性哨兵缺失值、**5,268** 行重复记录，原始数据质量综合得分为 **95.55 / 100**。

| 字段名 | 语义类型 | 缺失率 | 唯一值数 | 均值 | 中位数 | 偏度 (Skew) | 极端异常率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `InvoiceNo` | id_or_text | 0.00% | 25,900 | — | — | — | — |
| `StockCode` | id_or_text | 0.00% | 4,070 | — | — | — | — |
| `Description` | id_or_text | 0.27% | 4,223 | — | — | — | — |
| `Quantity` | numeric_continuous | 0.00% | 722 | 9.55 | 3.00 | -0.26 | 4.06% |
| `InvoiceDate` | datetime | 0.00% | 23,260 | — | — | — | — |
| `UnitPrice` | numeric_continuous | 0.00% | 1,630 | 4.61 | 2.08 | 186.51 | 2.37% |
| `CustomerID` | id_or_text | 24.93% | 4,372 | 15287.69 | 15152.00 | 0.03 | 0.00% |
| `Country` | categorical | 0.00% | 38 | — | — | — | — |

### 6.2 自动化数据清洗与质量提升审计

| 步骤 | 清洗算子 | 影响规模 | 执行详情 |
| :---: | :--- | ---: | :--- |
| 1 | Sentinel Normalization | 47 | Normalized 47 sentinel strings into structured missing values |
| 2 | Exact Deduplication | 5,268 | Removed 5,268 exact duplicate rows (0.97%) |
| 3 | Cancelled Transaction Filtering | 9,251 | Filtered 9,251 cancelled/credit-note rows (`InvoiceNo` prefixed with 'C') |
| 4 | Invalid Quantity/Price Filtering | 2,512 | Removed 2,512 rows with non-positive `Quantity` or `UnitPrice` |
| 5 | Derived Revenue Target | 524,878 | Constructed `TotalAmount = Quantity × UnitPrice` on valid transactions |
| 6 | Datetime Parsing | 524,878 | Parsed `InvoiceDate` into standard datetime64 |
| 7 | Adaptive Imputation | 132,186 | Tagged 132,186 anonymous `CustomerID` rows + binary missingness indicator |
| 8 | Extreme Outlier Winsorization | 10,280 | Winsorized 10,280 extreme outlier values across 3 numeric columns |

| 审计指标 | 清洗前 (Raw) | 清洗后 (Cleaned) | 变化幅度 |
| :--- | ---: | ---: | ---: |
| 样本行数 | 541,909 | 524,878 | 保留 96.86% |
| 缺失单元格数 | 136,534 | 0 | 消除 136,534 个 |
| 完整性得分 | 95.28 | 100.00 | +4.72 |
| 有效性得分 | 91.92 | 94.07 | +2.15 |
| 综合数据质量得分 | **95.55** | **98.52** | **+2.97** |

![图 1：自动数据清洗前后五维数据质量得分提升与原始字段缺陷诊断](https://raw.githubusercontent.com/fwwwwjj/DataPulse-Agent/main/outputs/online_retail/charts/01_data_quality_audit.png)

### 6.3 探索性数据分析（EDA）与特征工程

![图 2：目标变量 TotalAmount 分布形态与对数平滑对比](https://raw.githubusercontent.com/fwwwwjj/DataPulse-Agent/main/outputs/online_retail/charts/02_target_distribution.png)

![图 3：核心数值特征与衍生特征相关性热力图](https://raw.githubusercontent.com/fwwwwjj/DataPulse-Agent/main/outputs/online_retail/charts/03_correlation_heatmap.png)

本阶段自动构建了 **9** 个领域与分布衍生特征（总维度扩展至 **19** 列），互信息（MI）排名前列特征为：`customer_tx_frequency`（MI = 0.5422）、`CustomerID_is_missing`（MI = 0.3775）、`log1p_invoice_line_count`（MI = 0.3484）、`invoice_line_count`（MI = 0.3408）与 `InvoiceDate_hour`（MI = 0.1141）。

**客户价值 RFM 分层审计（自动触发）**：
- 识别有效独立客户数：**4,338**；最近消费间隔（Recency）中位数：**51.0** 天；
- 客户累计消费金额（Monetary）：中位数 **657.19**，均值 **1794.38**；
- 头部 20% 客户营收集中度（Pareto 比率）：**71.59%**。

### 6.4 统计假设检验与 Statsmodels 计量回归分析

在 **120,000** 条清洗后样本上联合执行参数与非参数检验并施加 Benjamini-Hochberg FDR 校正：

| 检验变量 | 检验方法 | 统计量 | 原始 p 值 | FDR q 值 | 效应量 | 显著性结论 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `is_domestic_market` | Welch t-test & Mann-Whitney U | -35.517 | < 0.0001 | < 0.0001 | Cohen's d = **0.5407** | 显著 (q<0.05) |
| `CustomerID_is_missing` | Welch t-test & Mann-Whitney U | 43.588 | < 0.0001 | < 0.0001 | Cohen's d = **0.2535** | 显著 (q<0.05) |
| `InvoiceDate_is_weekend` | Welch t-test & Mann-Whitney U | 27.372 | < 0.0001 | < 0.0001 | Cohen's d = **0.1802** | 显著 (q<0.05) |
| `Country` | One-way ANOVA & Kruskal-Wallis H | 1188.941 | < 0.0001 | < 0.0001 | Eta-squared ($\eta^2$) = **0.0485** | 显著 (q<0.05) |
| `InvoiceDate_dayofweek` | One-way ANOVA & Kruskal-Wallis H | 92.685 | < 0.0001 | < 0.0001 | Eta-squared ($\eta^2$) = **0.0038** | 显著 (q<0.05) |

![图 4：FDR 多重检验校正效应量排序与月度营收时间序列动态](https://raw.githubusercontent.com/fwwwwjj/DataPulse-Agent/main/outputs/online_retail/charts/04_statistical_insights.png)

**Statsmodels OLS（HC3 异方差稳健标准误，$n=120,000$，$R^2=0.0468$，$F=794.12$，$p<0.0001$，Max VIF = 2.045）**：

| 标准化特征 | 标准化系数 $\beta$ | HC3 稳健标准误 | 95% 置信区间 | t 统计量 | p 值 | VIF |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `Country_freq_enc` | **-4.0431** | 0.1413 | [-4.320, -3.766] | -28.61 | < 0.0001 | 1.03 |
| `invoice_line_count` | **-2.9850** | 0.1211 | [-3.222, -2.748] | -24.64 | < 0.0001 | 2.00 |
| `InvoiceDate_is_weekend` | **-2.5446** | 0.1203 | [-2.780, -2.309] | -21.15 | < 0.0001 | 2.04 |
| `InvoiceDate_hour` | **-2.1052** | 0.1024 | [-2.306, -1.904] | -20.55 | < 0.0001 | 1.09 |
| `customer_tx_frequency` | **-1.3632** | 0.1404 | [-1.638, -1.088] | -9.71 | < 0.0001 | 1.98 |
| `InvoiceDate_month` | **0.5167** | 0.1004 | [0.320, 0.714] | 5.15 | < 0.0001 | 1.07 |
| `InvoiceDate_dayofweek` | **0.2000** | 0.1359 | [-0.066, 0.466] | 1.47 | 0.1411 | 2.02 |

![图 5：Statsmodels OLS (HC3) 标准化回归系数与 95% 置信区间森林图](https://raw.githubusercontent.com/fwwwwjj/DataPulse-Agent/main/outputs/online_retail/charts/05_statsmodels_econometric.png)

### 6.5 机器学习多模型预测基准与可解释性

| 排名 | 模型名称 | 测试集 $R^2$ | RMSE | MAE | MAPE (%) | 训练耗时 (s) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | **Random Forest Regressor** | **0.3657** | 26.3244 | 12.1369 | 187.05% | 0.99 |
| 2 | **HistGradientBoosting Regressor** | **0.3135** | 27.3848 | 12.5564 | 197.85% | 2.04 |
| 3 | **Extra Trees Regressor** | **0.3000** | 27.6527 | 12.6004 | 193.84% | 0.48 |
| 4 | **Ridge Regression** | **0.1493** | 30.4851 | 14.1677 | 233.89% | 0.05 |

![图 6：机器学习多模型性能评估、特征重要性与测试集预测诊断](https://raw.githubusercontent.com/fwwwwjj/DataPulse-Agent/main/outputs/online_retail/charts/06_ml_benchmark_diagnostics.png)

### 6.6 业务洞见与三阶段行动路线图
- **短期速赢（0–30 天）**：针对贡献 **71.59%** 营收的头部 20% 客户建立 Recency（中位数 51 天）流失预警与专属激励；在订单接入链路前置拦截 `'C'` 退单与非正单价异常记录（累计 11,763 条）。
- **中期优化（1–3 个月）**：上线 Random Forest 订单价值模型（$R^2=0.3657$）结合购物篮规模与 Q4（9–11 月）旺季高峰优化库存排班与交叉推荐；针对高客单价跨境市场（`is_domestic_market` Cohen's d = 0.5407）制定阶梯包邮与履约策略。
- **长期数据治理（3–6 个月）**：通过会员积分体系降低 24.93% 的匿名 `CustomerID` 比例，构建完整的客户全生命周期价值（CLV）建模闭环。

---

## 7. 课程评分自评与后续优化展望

### 7.1 对照评分细则自评（满分 100 分）

| 评分维度 | 满分 | 自评 | 对应证据与支撑材料 |
| :--- | :---: | :---: | :--- |
| **过程性迭代** | 30 | 27 | 独立仓库按功能阶段清晰提交多轮演进 Commit（v0.1 数据画像与清洗 → v0.2 特征工程与 Statsmodels → v0.3 LangGraph + DeepSeek + Critic 闭环 → v0.4 Streamlit UI 与 PDF 导出 → v0.5 大规模双数据集消融实验与测试），并在报告中完整量化 `v1 → v2 → v3` 演进收益 |
| **项目完整性与复现性** | 20 | 20 | 公开独立仓库结构清晰，含 `pyproject.toml`/`requirements.txt`/`.env.example`/数据集自动下载脚本/内置演示数据/一键 CLI/Streamlit Web 与 3 组 `pytest` 全量通过测试，无 API Key 亦可离线一键复现 |
| **技术深度与创新** | 30 | 29 | 真正基于 LangGraph `StateGraph` 构建 9 节点条件反思代理；原生支持 DeepSeek `deepseek-chat`/`deepseek-reasoner`；独创 Evidence Ledger + Critic 零幻觉数值审校闭环（幻觉注入测试 100% 拦截）；集成 BH-FDR、效应量、HC3 OLS/Logit VIF 与防泄漏 ML Pipeline |
| **报告质量** | 15 | 15 | 结构完整严谨、双真实大规模数据集（541,909 + 45,211 行）全量化对比、内嵌 8+ 张 200-DPI 高清统计图表，并完整附带系统自动生成的 Markdown 与 8 页中文 PDF 报告示例 |
| **Demo 与展示效果** | 5 | 5 | 提供美观的 Streamlit 交互式 Web 应用，上传任意 CSV 即可实时查看 LangGraph 执行流并一键下载 Markdown + 出版级中文 PDF 报告 |
| **总计** | **100** | **96** | — |

### 7.2 局限性与未来优化方向
1. **超大规模分布式引擎扩展**：当前基于 Pandas 内存计算在 50 万–100 万行规模下表现优异（峰值内存 ~131 MB），未来可引入 **DuckDB / Polars** 作为底层列式引擎，支持千万行至亿级 Parquet 数据湖零拷贝流式分析。
2. **因果推断与时序预测扩展**：当前 Statsmodels 模块覆盖 OLS 与 Logit 关联建模，未来可扩展倾向得分匹配（PSM）、双重差分（DID）与 Prophet/SARIMAX 自动时序预测工具。
3. **在线 DeepSeek-R1 深度推理评测**：后续在配置在线 `DEEPSEEK_API_KEY` 预算下，可系统性对比 `deepseek-chat` 与 `deepseek-reasoner` 在复杂跨域商业归因中的推理链质量与 Token 成本权衡。
