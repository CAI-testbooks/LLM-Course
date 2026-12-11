# AI 软件开发助手阶段报告（迭代 1）

- **学号**：SX2616069
- **姓名**：朱玉杰
- **选题方向**：05-Software-Engineering（智能软件工程）
- **当前阶段**：迭代 1（CLI 基础架构、受限工具链、离线验收与 DeepSeek API 接入验证）
- **独立代码仓库**：<https://github.com/EU9ene0410/LLM-Couse-Software-Assistant>

---

## 1. 目标与迭代 1 实现概览

本项目构建一个面向 Python 小型工程的 AI 软件开发助手 CLI（`swe-cli`），支持根据自然语言需求生成小型 Python 项目，或在源项目独立副本上定位并修复代码 Bug。系统通过统一 Agent 循环串联文件工具调用、Docker 隔离测试、失败反馈与有限轮次修复，同时提供交互式菜单入口（`swe_cli.py`）与命令式子命令（`generate`、`fix`、`doctor`、`configure-key`、`evaluate`、`report` 等）。

完整模块映射与逐项本地验收记录见独立仓库中的 [implementation.md](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/reports/implementation.md)。

---

## 2. 系统架构与安全控制

- **任务与工具隔离**：`Task` 仅暴露模型可见字段；模型返回文本内容或 `ToolCall`；`FileTools` 对相对路径边界、符号链接、单文件大小及总文件配额进行严格校验；`fix` 命令仅在独立副本上执行，不修改源项目，且跳过虚拟环境、隐藏目录与凭证文件。
- **沙箱与独立验收**：`DockerSandbox` 负责隔离执行测试（非 root、无网络、只读根目录、只读挂载、CPU/内存/进程数与超时限制）；控制程序在最后一次修改后强制重新验证，防止沿用陈旧测试结果；独立评估器在任务结束后仅复制代码产物，以只读方式挂载隐藏测试执行验收，且不向模型泄露标准答案或隐藏测试。
- **全过程留痕与预算控制**：每次任务独立保存 `events.jsonl`、`initial.json`、`changes.patch` 与 `result.json`。默认配置为最多 10 次模型请求、3 轮失败后修复、80 次工具调用、单测试超时 30 秒、任务超时 600 秒、单任务预算 0.20 元（请求前按配置价格保守预留）。
- **凭证安全持久化**：支持 `DEEPSEEK_API_KEY` 环境变量、虚拟环境内受限权限文件（`.venv/.swe-assistant/credentials.json`，目录权限 700、文件权限 600）及终端隐藏输入；拒绝符号链接与不安全权限，凭证不写入源码、配置文件、日志或安装包。

---

## 3. 模型接入与本地验证现状

- **环境与依赖**：本地已验证 Python 3.14.10 / macOS arm64，精确依赖锁定在 [requirements.lock](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/requirements.lock)，已在独立干净虚拟环境与构建 wheel 包中完成安装验证（见 [packaging-verification.json](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/reports/packaging-verification.json)）。
- **离线单元测试与契约检查**：项目完整测试集当前为 **107 项通过，5 项明确跳过**（4 项真实 Docker 集成测试与 1 项需显式启用的在线 API pytest 测试），详见 [credential-tests.txt](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/reports/credential-tests.txt)。测试覆盖完整模拟修复循环、工具校验、预算与超时控制、中断留痕、隐藏测试隔离、Docker 命令契约及交互式会话恢复。
- **DeepSeek 官方 API 小规模真实接入验证**：已基于标准库 HTTPS 实现适配器，接入官方 `deepseek-flash`（非思考模式），2026-11-11 完成 5 次真实调用（1 次 `doctor --online`、2 次工具调用往返、2 次 Agent 生成平均值函数及测试文件），按配置高峰价估算费用约 0.00616208 元，详见 [deepseek-integration.json](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/reports/deepseek-integration.json) 与 [pricing-snapshot.json](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/reports/pricing-snapshot.json)。
- **当前待补齐项（如实说明）**：本机尚未安装 Docker，因此容器镜像构建、真实 Docker 集成测试与生成代码在容器内的实际执行尚未运行（设计上无宿主机直接执行回退）；代码专用 Qwen 模型接口（`ReservedCloudModel` / `configs/qwen-coder.toml`）目前保持预留。

---

## 4. 基准数据准备与对照实验设计

- **固定评测集**：已准备官方 HumanEval 固定提交数据（固定随机种子 `20261111`，抽样 20 题）以及 10 个自定义 Bug 修复任务，另有 5 个独立开发任务用于调参与开发验证。数据来源、选题列表及哈希见 [eval_manifest.plan.json](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/data/eval_manifest.plan.json)，MIT 许可见 [HumanEval-MIT.txt](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/data/HumanEval-MIT.txt)。
- **参考与隔离验证**：10 个自定义仓库任务的参考实现通过测试、初始 Bug 被测试捕获已在本地单元测试验证；HumanEval `check(candidate)` 适配与隐藏验收隔离已通过单元测试；全量 Docker 环境下参考验证将在下一迭代执行。
- **对照实验设计**：`baseline` 模式一次推理输出完整文件 JSON，`agent` 模式允许多轮工具调用与测试反馈迭代，两者使用相同的任务集合、起始文件、模型与采样配置。**当前尚未运行正式云端批量评测，无正式成功率数据**（仓库中 [evaluation.md](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/reports/evaluation.md) 仅记录离线模拟验证，不计作正式实验成绩）。

---

## 5. 下一阶段迭代计划

1. **Docker 沙箱实测**：安装并启动 Docker，构建隔离沙箱镜像，运行全部 4 项容器集成测试并记录镜像摘要、架构与容器内 Python/pytest 版本。
2. **全量数据参考校验**：在 Docker 内运行 `validate-data`，确认 20 道 HumanEval 与 10 个自定义任务的参考实现和初始 Bug 均符合预期。
3. **正式模型对照评测**：补接代码专用模型（如 Qwen-Coder），在冻结配置下运行 `baseline` 与 `agent` 正式对比实验，汇总成功率、配对改善/退化、修复轮次、耗时、Token 用量与实际账单核对。
4. **完整案例与截图补充**：完成至少 3 个真实端到端案例（生成平均值函数、修复平均值空输入 Bug、修复二分查找边界 Bug）的运行记录与截图，整理至最终版本报告 `SX2616069-朱玉杰-05-Software-Engineering.md`。

---

## 6. 复现与使用说明

环境配置、交互式启动、API Key 管理及 CLI 子命令使用示例见独立代码仓库：

- 仓库首页说明：[README.md](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/README.md)
- 完整工具与开发文档：[swe-cli/README.md](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/blob/main/swe-cli/README.md)
