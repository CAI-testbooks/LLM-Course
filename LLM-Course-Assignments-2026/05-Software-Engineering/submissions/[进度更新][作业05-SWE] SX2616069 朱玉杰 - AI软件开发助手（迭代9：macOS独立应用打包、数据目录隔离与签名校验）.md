# AI 软件开发助手阶段报告（迭代 9）

- **学号**：SX2616069
- **姓名**：朱玉杰
- **选题方向**：05-Software-Engineering（智能软件工程）
- **当前阶段**：迭代 9（macOS 独立桌面应用 `.app` 打包、应用级数据与凭证目录隔离、程序化矢量图标生成及签名与净度自动化校验）
- **独立代码仓库**：<https://github.com/EU9ene0410/LLM-Couse-Software-Assistant>
- **本次迭代提交**：[`78aa1c3`](https://github.com/EU9ene0410/LLM-Couse-Software-Assistant/commit/78aa1c366cdb342539b7909298ee3d7befe2e2c5)

---

## 1. 迭代 9 概述

在迭代 7 与迭代 8 完成 PyWebView 桌面工作台、实时执行观测、代码左右对比与项目导出的基础上，本阶段进一步打通了**面向终端用户的开箱即用交付闭环**：新增 macOS 原生独立应用打包方案（PyInstaller `.app` Bundle），内置 Python、PyWebView、前端工作台资产、TLS 根证书、模型配置、离线回放示例及沙箱构建文件，支持从 Finder 直接双击启动；同时实现了应用版与源码版的数据、凭证、偏好与沙箱临时目录完全隔离，并补齐了图标生成、严格资源白名单、本地代码签名及全自动净度验证测试。

---

## 2. 核心功能与打包工程实现

### 2.1 macOS 冻结应用入口与独立数据目录隔离（`macos_app.py`、`credentials.py`、`settings.py`、`studio.js`）

- **Finder 专用启动入口（`macos_app.py`）**：仅允许在 `darwin` 冻结包（`sys.frozen`）内执行，自动定位 `.app/Contents/Resources/assistant` 作为内置资源目录（支持任意移动应用包位置），将运行记录目录定向至 `~/Library/Application Support/SWEAssistant/runs/`、沙箱临时挂载目录通过 `SWE_SANDBOX_TMPDIR` 指向同级 `sandbox/`、HTTPS 根证书通过 `SSL_CERT_FILE` 绑定内置 `cacert.pem`，无需终端或项目虚拟环境即可直开桌面工作台。
- **权限校验、防符号链接与无终端弹窗提示**：启动前调用 `credentials._check_directory()` 核验应用数据目录并设置 `0700` 权限，拒绝数据根目录及 `runs/`、`sandbox/` 为符号链接；在无终端的 Finder 异常场景下调用 macOS 原生 `AppKit.NSAlert` 弹窗提示故障路径与错误类型，不暴露密钥或任务数据。
- **应用级私有凭证与偏好存储（`credentials.py`、`settings.py`、`studio.js`）**：新增 `macos_data_dir()`，在冻结应用模式下将 `credentials.json`（`0600` 权限）与 `desktop-settings.json` 独立保存至 `~/Library/Application Support/SWEAssistant/.swe-assistant/`，不自动导入或干扰源码版 `.venv` 的密钥、偏好与评测数据；同步泛化 `settings.py` 与前端 `studio.js` 中的存储位置提示文案，兼容源码版与应用版两种运行形态。

### 2.2 PyInstaller 可复现打包配置与多分辨率图标生成（`scripts/macos.spec`、`scripts/macos_icon.py`、`requirements-macos-build.txt`）

- **构建期依赖分离**：新增 `swe-cli/requirements-macos-build.txt` 固定构建工具版本（`pyinstaller==6.22.3`、`pyinstaller-hooks-contrib==2026.11`、`altgraph==0.17.5`、`macholib==1.16.4`、`certifi==2026.11.20`），避免污染运行时依赖锁 `requirements.lock`。
- **程序化 macOS 图标生成（`scripts/macos_icon.py`）**：基于原生 `AppKit`（`NSBezierPath`、`NSGradient`）在 `16/32/128/256/512`（`@1x` 与 `@2x`）全分辨率绘制工作台代码符号与校验徽标，并通过 `/usr/bin/iconutil` 生成 `SWEAssistant.icns`。
- **最小白名单资源打包与严格签名校验（`scripts/macos.spec`）**：
  - 生成 `dist/AI 软件开发助手.app`（`CFBundleIdentifier = local.llmsoftware.SWEAssistant`，启用 `NSHighResolutionCapable`），打包前若目标已存在或为符号链接则中止以保护旧版（可通过 `--distpath` 指定新目录）。
  - 仅按显式白名单打入 3 份模型配置、2 份 Docker 构建文件、4 组离线回放示例、5 份前端工作台文件及 `certifi` 证书，排除 `pytest`、`typer`、`tkinter` 及非 Cocoa PyWebView 后端，严禁纳入 `.venv`、`.swe-assistant`、`credentials.json`、`desktop-settings.json`、`.env`、`runs`、`reports`、`data` 等私有或无关目录。
  - 构建过程强制启用 `PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR=1` 与 `PYINSTALLER_VERIFY_BUNDLE_SIGNATURE=1`，保障本地临时签名完整性。

### 2.3 应用版使用与重建文档同步（`README.md`、`swe-cli/README.md`）

- 在根目录 `README.md` 与 `swe-cli/README.md` 新增 **macOS 应用版** 章节，清晰区分应用版与源码版的启动方式、运行前提（Apple Silicon / macOS 26.0+、运行任务仍需本机 Docker / Colima）、独立数据目录路径、本地临时签名边界以及完整的重新构建、签名核验与测试命令。

---

## 3. 兼容性与安全边界说明

- **源码版与 CLI 零破坏**：原有 `swe_cli.py` 源码桌面入口、`web`、`interactive` 及全部批量评测子命令保持不变；应用版构建产物 `dist/` 由 Git 忽略，不膨胀代码仓库体积。
- **双环境数据完全隔离**：应用版与源码版各自维护独立的运行目录、沙箱临时目录、模型偏好与本地凭证文件，防止开发调试与日常使用相互覆盖或误读密钥。

---

## 4. 自动化测试回归验证

本次迭代共新增/修改 **10 个文件（+313 / -8 行）**，新增 `tests/test_macos_app.py`（5 项测试），全面验证：
- 冻结应用包移动至任意路径（含中文目录）时的数据/沙箱/证书环境变量重定向、目录 `0700` 与凭证 `0600` 权限、重启后偏好与密钥状态恢复且不回显密钥值；
- 应用数据根目录、`runs`、`sandbox` 为符号链接时的拒绝启动保护（3 项参数化用例）；
- 对本地构建产物 `swe-cli/dist/AI 软件开发助手.app` 的真实包级核验（`test_built_macos_bundle`）：包括 `/usr/bin/codesign --verify --deep --strict` 签名校验、`Info.plist` 与可执行权限检查、图标/PyWebView JS/5 个前端模板/`cacert.pem`/Docker 最小构建归档/4 组离线示例加载验证，以及遍历全包确认无越界符号链接与无私有敏感文件残留。

项目自动化测试用例总数由 **244 项扩充至 249 项**（含 7 项 Docker 集成测试与 1 项在线 API 冒烟测试）：
- **`tests/test_macos_app.py` 实测**：**5 passed**（含本地签名应用包 `AI 软件开发助手.app` 完整校验通过）；
- **全量离线单测（`.venv/bin/python -m pytest swe-cli/tests -m "not docker and not api" -q -ra`）**：**241 passed, 8 deselected**（1.13s；7 项 Docker 集成测试可在启动本机 Docker / Colima 后通过 `pytest swe-cli/tests -m "not api" -q -ra` 复核，1 项在线 API 冒烟测试按默认防误扣费策略排除）。