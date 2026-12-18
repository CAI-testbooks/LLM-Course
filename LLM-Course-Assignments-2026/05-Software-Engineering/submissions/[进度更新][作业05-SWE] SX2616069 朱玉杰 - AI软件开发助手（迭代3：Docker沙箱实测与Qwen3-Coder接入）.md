# AI 软件开发助手阶段报告（迭代 3）

- **学号**：SX2616069
- **姓名**：朱玉杰
- **选题方向**：05-Software-Engineering（智能软件工程）
- **当前阶段**：迭代 3（Docker 隔离沙箱构建实测、30 题基准全量容器校验与代码专用模型 Qwen3-Coder 适配器接入）
- **独立代码仓库**：<https://github.com/EU9ene0410/LLM-Couse-Software-Assistant>
- **本次迭代提交**：[`6f3998a`](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/commit/6f3998a64a93a4d64ab1d1988580fcce25a67cec)

---

## 1. 迭代 3 背景与目标

针对方向 05 题目对**代码专用大模型（如 Qwen3-Coder）**的硬性要求，以及前两轮迭代中尚未落地的**真实 Docker 容器隔离执行与基准参考全量校验**，本阶段完成了本地容器运行时部署、沙箱镜像构建、跨虚拟机挂载缺陷修复、30 道基准任务的容器内参考校验，以及阿里云百炼 `Qwen3-Coder` 标准库 HTTPS 适配器的完整实现与契约测试。

---

## 2. 核心实现与工程突破

### 2.1 Docker 隔离沙箱构建与跨虚拟机挂载兼容修复（`sandbox.py`、`docker/`）

- **容器运行时与沙箱镜像落地**：在本机（macOS arm64）部署 `Docker CLI 29.10.1` 与 `Colima 0.10.3`（底层 `Docker Engine 29.5.2` / `linux/arm64`），基于 `python:3.14-slim` 成功构建无网络受限测试镜像 `swe-assistant-sandbox:local`（镜像 ID：`sha256:11b3d8e702b052bd5062c0be98975ce01893ad1b86849c731c4fc88f1ccf770d`，容器内环境为 `Python 3.14.11` 与 `pytest 9.2.0`）。
- **macOS 虚拟机共享路径与 VirtioFS 缓存问题修复**：
  - 真实容器集成测试中发现，macOS 默认临时目录 `/var/folders/...` 不在 Colima/Lima 虚拟机的默认共享挂载范围内，且 `TemporaryDirectory` 默认 `0700` 权限在容器非特权用户 `--user=65534:65534` 下无法遍历；同时，若频繁删除并同名重建父临时目录，会触发 VirtioFS 约 1 秒的 dentry 缓存失效报错。
  - 修复后将每次容器运行的唯一临时挂载目录（`.swe-sandbox-*`）直接创建于稳定的 `runs/` 目录（或独立安装模式下的 `~/.cache/swe-assistant-sandbox`）内，显式设置 `0755` 只读遍历权限，并在单次测试退出时自动完整清理，实现了高并发连续容器调用的零残留与跨平台兼容。

### 2.2 30 题基准集全量容器参考校验（`validate-data`）

在真实无网络只读 Docker 容器内执行 `validate-data --manifest data/eval_manifest.json`（清单 SHA-256：`441b65bb34c056cd078720b9982492768a406268b7de58a85c2652685d507ba8`），共完成 **40 次**隔离容器验证并生成正式评估前置锁文件 `eval_manifest.validation.json`（`valid: true`）：

- **20 道官方 HumanEval 抽样任务**：全部官方参考解（`canonical_solution`）在 `Python 3.14.11` 容器内 100% 通过 `check(entry_point)` 隐藏验收。
- **10 道自定义 Bug 修复任务**：全部参考解 100% 通过隐藏测试；全部初始缺陷代码 100% 被隐藏测试准确检出（`error_kind = "failed_tests"`），证明基准数据的有效性与区分度。

### 2.3 代码专用模型 `Qwen3-Coder` 适配器接入（`providers.py`、`config.py`、`configs/qwen-coder.toml`、`interactive.py`）

- **零外部 SDK 的 `OpenAICompatibleModel` 与 `QwenModel`**：在标准库 HTTPS 适配层抽象出通用安全基类，正式激活 `QwenModel`（`ready = True`、`backend_kind = "live"`），消除原先的 `ReservedCloudModel` 占位状态：
  - **端点白名单与传输安全**：仅允许阿里云百炼官方 HTTPS 兼容端点（`dashscope.aliyuncs.com`、国际站 `dashscope-intl` / `dashscope-us` 及专属 `*.maas.aliyuncs.com` 下的 `/compatible-mode/v1`），继续禁用 HTTP 重定向以防 `Authorization` 凭据泄露。
  - **工具调用与缓存计费兼容**：兼容百炼模型在调用无参工具（如 `list_files`、`run_tests`）时返回空字符串 `arguments: ""` 的边界行为；自动解析 `prompt_tokens_details.cached_tokens` 进行缓存命中费用折算。
- **配置与交互体验完善**：在 `configs/qwen-coder.toml` 中配置默认代码专用模型 `qwen3-coder-plus`、`DASHSCOPE_API_KEY` 以及百炼 `<=128K` 阶梯保守价格上界（输入 6.0 / 缓存 0.6 / 输出 24.0 元/百万 Token，单任务预算 0.50 元）；`config.py` 支持最小化 `provider = "qwen"` 配置自动补全默认端点；交互模式隐藏密钥提示按当前 `provider` 动态适配。

---

## 3. 测试与健康检查验证

本次迭代共修改 **8 个文件（+199 / -35 行）**：

- **全量自动化测试（含真实 Docker 集成测试）**：执行 `.venv/bin/python -m pytest swe-cli/tests -q -ra`，达成 **123 项通过，1 项跳过**（耗时 `4.34s`）。前两轮一直跳过的 **4 项真实 Docker 容器集成测试**（正常通过、断言失败、死循环超时强杀、零测试收集）现已全部实测通过；仅剩 1 项防误扣费的在线 API 冒烟测试按默认策略跳过。
- **`doctor` 健康检查闭环**：默认配置下执行 `.venv/bin/python swe_cli.py doctor` 首次实现**退出码 `0` 全绿通过**（`credential_present=true`、`docker_available=true`、`verified=true`）；指定 `--config swe-cli/configs/qwen-coder.toml` 时正确识别 `cloud_adapter="live"` 与已就绪的沙箱镜像。

---

## 4. 下一阶段计划（迭代 4 / 最终冲刺）

1. **强化反思机制与辅助工具链**：扩展代码文本/符号检索工具（`search_files`）、零成本静态语法预检（`check_syntax`）以及结构化失败反思与连续相同错误停滞检测机制，并扩充多文件跨模块修复任务。
2. **正式云端批量对比评测**：在已通过 `validate-data` 校验锁定的基准集与冻结参数下，运行 `baseline`（一次生成）与 `agent`（工具反馈 + 多轮反思修复）以及多模型对比实验，统计真实端到端成功率、配对改善率、修复轮次与实际账单费用。
3. **真实案例截图与最终报告定稿**：采集至少 3 个完整真实端到端生成-修复案例截图与可视化分析图表，按课程最终规范整理提交 `SX2616069-朱玉杰-05-Software-Engineering.md`。