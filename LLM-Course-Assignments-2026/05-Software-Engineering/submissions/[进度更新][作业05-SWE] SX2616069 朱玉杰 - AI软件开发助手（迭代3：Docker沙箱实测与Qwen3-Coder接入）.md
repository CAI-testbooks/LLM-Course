## 基本信息

- **学号**：SX2616069
- **姓名**：朱玉杰
- **选题方向**：05-Software-Engineering（智能软件工程）
- **独立代码仓库**：https://github.com/EU9ene0410/LLM-Couse-Software-Assistant
- **本次对应代码提交**：[`6f3998a`](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/commit/6f3998a64a93a4d64ab1d1988580fcce25a67cec)（8 files changed, 199 insertions(+), 35 deletions(-)）

## 本次迭代（迭代 3）主要成果

1. **Docker 隔离沙箱构建与跨虚拟机挂载修复**：部署本机容器环境并构建 `swe-assistant-sandbox:local`（`python:3.14-slim` / `pytest 9.2.0` / `linux/arm64`）；修复了 macOS Colima 虚拟机下 `/var/folders` 未共享挂载、非特权用户 `65534:65534` 目录遍历权限及 VirtioFS 目录重建缓存延迟问题。
2. **30 题基准全量容器校验通过（`validate-data`）**：20 道官方 HumanEval 参考解与 10 道自定义 Bug 任务（参考解通过 + 初始 Bug 检出）共 40 次无网络只读容器验证 100% 通过，生成正式评测前置校验凭据。
3. **接入代码专用大模型 `Qwen3-Coder`**：在 `providers.py` 中抽象 `OpenAICompatibleModel` 并实现 `QwenModel`（支持阿里云百炼 `/compatible-mode/v1` 官方端点白名单、无参工具空字符串参数兼容及缓存计费折算），完善 `configs/qwen-coder.toml`（默认 `qwen3-coder-plus`）与交互密钥提示。
4. **测试集全绿突破**：4 项真实 Docker 容器集成测试与新增 Qwen3-Coder 契约单测全部通过，项目测试集达到 **123 passed, 1 skipped**，`swe_cli.py doctor` 实现退出码 `0` 全绿自检。

## 下一步计划

增强结构化反思机制与代码搜索/语法预检工具，开展 `baseline` vs `agent` 正式云端对比实验，补齐真实生成-修复案例截图与最终课程报告。