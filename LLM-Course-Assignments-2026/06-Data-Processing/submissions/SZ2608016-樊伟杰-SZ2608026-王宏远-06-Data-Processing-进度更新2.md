# DataPulse-Agent 进度更新记录（第 2 次迭代更新）

> **课程名称**：《大模型原理与技术》（2026 年秋季学期）  
> **作业方向**：方向 06 —— 数据处理及统计（`06-Data-Processing`）  
> **团队成员**：`SZ2608016` 樊伟杰、`SZ2608026` 王宏远（各占 50%）  
> **独立代码仓库**：<https://github.com/fwwwwjj/DataPulse-Agent>  
> **主报告 PR**：[#119](https://github.com/CAI-testbooks/LLM-Course/pull/119)  
> **上次进度更新 PR**：[#165](https://github.com/CAI-testbooks/LLM-Course/pull/165)  
> **更新日期**：2026-12-22

---

## 一、本次迭代概览

继第 1 次进度更新（PR `#165`）完成 Critic 精度核验与 DeepSeek 客户端容错后，团队按后续计划补齐了**异常边界列治理**与**多分类任务全链路统计/可解释性支持**，改动已推送至独立仓库 `main` 分支并通过全部自动化测试：

| Commit | 日期 | 优化模块 | 核心改动 |
| :--- | :--- | :--- | :--- |
| [`d4fdbe5`](https://github.com/fwwwwjj/DataPulse-Agent/commit/d4fdbe5e6052c435e11bf679d6816cc2b19218b2) | 2026-12-22 | 数据清洗 / 统计检验 / ML 引擎 / 测试 | 全哨兵缺失列与零方差常量列自动剪枝、多分类 ANOVA/Kruskal-Wallis/Chi-Square + BH-FDR 检验、安全分层划分与多分类置换特征重要性 |

---

## 二、问题发现与具体优化

### 1. 全缺失/全哨兵列与零方差常量列自动剪枝（`src/datapulse/tools/cleaner.py`）
- **问题定位**：当某列全部取值均为哨兵缺失值（如 `unknown`）时，原高缺失率剪枝逻辑会因跳过 `sentinel_touched_cols` 而将其保留并填补为单一常量值；同时，数值列中位数填补缺少 `NaN` 兜底，且缺少对零方差常量列的自动剔除。
- **改进方案**：
  - 将高缺失列跳过条件收紧为仅在 `cleaned[col].notna().sum() > 0` 时保留哨兵列，全哨兵列自动进入 `dropped_columns` 剪枝列表；
  - 为数值中位数填补补充 `if pd.isna(med): med = 0.0` 防御；
  - 新增 **Zero-Variance Column Pruning** 步骤，自动剔除非目标/非 ID 且唯一值数 `<= 1` 的常量列，并在清洗审计字典中记录 `constant_columns_dropped`。

### 2. 多分类假设检验与 FDR 校正补齐（`src/datapulse/tools/stats_engine.py`）
- **问题定位**：原 `run_statistical_analysis` 仅实现回归与二分类假设检验分支，多分类任务缺少分组显著性检验与效应量分析。
- **改进方案**：
  - 新增 `multiclass_classification` 统计检验分支：对数值特征执行 **One-way ANOVA + Kruskal-Wallis H 检验** 并计算效应量 **Eta-squared (η²)**；对类别特征执行 **Chi-Square 独立性检验** 并计算 **Cramér's V**；
  - 所有检验自动接入现有 **Benjamini-Hochberg FDR** 多重检验校正流程。

### 3. 安全分层切分与多分类 ML 可解释性增强（`src/datapulse/tools/ml_engine.py`）
- **问题定位**：当极不平衡数据中存在少样本类别时，直接传入 `stratify=...` 会触发 `train_test_split` 异常；此外，多分类分支未输出混淆矩阵与置换特征重要性。
- **改进方案**：
  - 新增 `_safe_stratify()` 辅助函数，在类别样本数或测试集配额不足时平滑回退为非分层切分，统一应用于下采样、二分类与多分类切分；
  - 多分类分支补齐混淆矩阵 `confusion_matrix`、特征数统计（`n_numeric_features` / `n_categorical_features`）、诊断信息 `diagnostics` 以及基于 `f1_macro` 的 **Permutation Importance（置换特征重要性）** Top 12 排序。

---

## 三、测试与验证结果

在独立仓库新增 `_make_synthetic_multiclass_edge_csv` 与 `test_edge_cases_all_null_zero_variance_and_multiclass` 端到端测试（涵盖全空列、全哨兵列、数值/类别零方差列与 3 分类数据），运行 `pytest tests/test_pipeline.py -v`：

- **测试通过率**：**6 / 6 Passed**（较 PR `#165` 的 `5 / 5` 新增 1 项边界与多分类综合测试）
  1. `test_end_to_end_commerce_regression_v3`：Passed
  2. `test_end_to_end_binary_classification_v3`：Passed
  3. `test_v1_baseline_vs_v3_and_hallucination_guard`：Passed
  4. `test_critic_precision_aware_hallucination_guard`：Passed
  5. `test_deepseek_client_resilience_and_content_normalization`：Passed
  6. `test_edge_cases_all_null_zero_variance_and_multiclass`：Passed

---

## 四、后续计划

- 视评审反馈完善可视化配色与 Matplotlib/Seaborn 新版 API 兼容（消除 deprecation warnings）。
- 持续补充端到端文档与演示截图，配合最终结课版本验收。
