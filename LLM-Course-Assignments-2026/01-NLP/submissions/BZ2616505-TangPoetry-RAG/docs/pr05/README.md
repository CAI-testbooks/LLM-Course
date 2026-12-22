# TangPoetry-RAG · PR05 本地问答系统

- [最终作业报告（待学生审阅）](FINAL_REPORT.md)
- [V2 真实评测报告](evidence/pr05_08_report.json)
- [冻结题集与来源 gold](evidence/frozen_gold.json)
- [逐题得分](evidence/partial_scores.json)

## 已验收运行环境与数据

Windows 10/11 PowerShell 5.1，CPython 3.12.16（独立 uv 虚拟环境），llama.cpp CPU 版本 1.2.0-dev build 13468（commit 87a9305f0）。已有实际开发仓库 `D:\GitHub\TangPoetry-RAG`，运行目录 `D:\TangPoetry-RAG-runtime\pr05`（不进入 Git）。
PR04 Gate 5 全量语料为 `data/processed/pr04_gate5_20261218_000808_239251`，V1.0 `data/processed/v1`。原始数据/生成工件的版本与生成方法依照 PR01–PR04 文档。
依赖入口：`requirements/pr05_03b.txt`、`requirements/pr05_04.txt`、`scripts/requirements_pr05_07.txt`。模型版本、SHA-256、运行参数及所有消耗工件见真实评测报告的 input_pins 和各阶段文档。模型文件需自行从原始项目获取，并检查固定大小及 SHA-256。

## 已构建运行环境：直接启动（提交之后也适用）

历史验收 PowerShell runner 锁定开发基线和分支，因此在正式 commit 之后不能直接使用原 runner；以下调用被验收的 Python builder 的相同 serve 参数，不修改验收脚本、不下载、不重建模型或索引。需要保留已验收的全部本地工件。该命令整理自真实 runner，正式提交后需现场复核启动。

```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
$r = "D:\TangPoetry-RAG-runtime\pr05"
$python = "$r\venv\Scripts\python.exe"
$server = (Get-Content -LiteralPath "$r\llama_server_path.txt" -Raw -Encoding UTF8).Trim()
$out = "$r\logs\pr05_07_demo_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
& $python -X utf8 -B ".\scripts\build_pr05_07_system.py" `
    --corpus "$r\corpus\pr05_02_20261221_223550_445" `
    --indexdir "$r\indexes\pr05_03b" `
    --hybriddir "$r\indexes\pr05_04" `
    --evidencedir "$r\indexes\pr05_05" `
    --generation "$r\logs\pr05_06_20261222_204211_969" `
    --old-long "$r\logs\pr05_01d_20261221_220432_369" `
    --embedding "$r\models\BGE-M3-Q8_0\bge-m3-Q8_0.gguf" `
    --server "$server" `
    --qwen-dir "$r\models\Qwen2.5-7B-Instruct-Q4_K_M" `
    --output "$out" --serve
```

浏览器打开 http://127.0.0.1:8765/ ，Ctrl+C 停止服务。所有服务仅监听回环地址；普通问答模型上下文 8192。不同机器请调整绝对路径，不能绕过 hash 验证。此命令依赖完整本地快照，不承诺新机器仅凭小型 Git checkout 即可直接运行。

## 从数据治理至问答的可审计生成顺序

| 顺序 | 文档 | 代码及测试 |
|---|---|---|
| 02 | [检索语料](PR05_02_README.md) | build_pr05_02_corpus.py / test_pr05_02_corpus.py |
| 03A | [真实嵌入 pilot](PR05_03A_README.md) | probe_pr05_03_embedding.py / test_pr05_03a_embedding.py |
| 03B | [全量向量索引](PR05_03B_README.md) | build_pr05_03b_vector_index.py / test_pr05_03b_vector_index.py |
| 04 | [混合检索](PR05_04_README.md) | build_pr05_04_hybrid.py / test_pr05_04_hybrid.py |
| 05 | [证据包](PR05_05_README.md) | build_pr05_05_evidence.py / test_pr05_05_evidence.py |
| 06 | [Qwen 问答](PR05_06_README.md) | build_pr05_06_rag.py / test_pr05_06_rag.py |
| 07 | [多轮/Web/严格长上下文复测](PR05_07_README.md) | build_pr05_07_system.py、pr05_07_chat.py、pr05_07_ui.html / test_pr05_07_system.py |
| 08 | [对照评测](PR05_08_EVALUATION_README.md)；[V2 校准](PR05_08_V2_CALIBRATION_README.md) | build_pr05_08_evaluation.py、calibrate_pr05_08_v2.py / test_pr05_08_evaluation.py、test_pr05_08_v2_calibration.py |

验收 runner 与 builder 的版本、输入、参数都被固定，重新生成时需按阶段核对新的输出哈希、生成新的报告和清单，不得伪装为本次已验收的同一时间戳快照。建议直接使用各 builder 的 CLI 与阶段文档，在另一个空目录保存新工件。原始验收报告、固定评测题和既有运行结果不覆盖。新机器上的完全从零复现仍需另行测试。

## 证据边界

本次公开提交候选只包含代码、测试、文档、紧凑真实报告与演示截图。原始评测 ZIP 与全部日志、模型、向量库、JSONL 大型运行产物留在本地；报告列明各工件 SHA-256。完整评测 ZIP 一经验收保留，供教师按需复核。最终报告应由学生本人读懂、核对、完善并根据课程要求披露协助范围。
