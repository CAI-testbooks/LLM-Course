# V1.1 Schema V0.2 安装与验证指南（Windows PowerShell）

## 一、下载与解压

下载 `TangPoetry-RAG_V1.1_Schema_Pack_V0.2.zip`，将其解压到项目根目录，形成：

`D:\GitHub\TangPoetry-RAG\TangPoetry-RAG_V1.1_Schema_Pack_V0.2\`

不要解压到 `data\processed\v1` 或 `data\processed\v1_1`。

## 二、安装依赖

```powershell
python -m pip install "jsonschema>=4.23,<5"
```

## 三、安装

打开 PowerShell，执行：

```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
powershell -NoProfile -ExecutionPolicy Bypass -File ".\TangPoetry-RAG_V1.1_Schema_Pack_V0.2\install_v1_1_v0_2.ps1" -ProjectRoot "D:\GitHub\TangPoetry-RAG"
```

安装器会先在临时目录验证19个Schema和Python脚本，验证通过后才复制到项目。若目标目录或脚本已经存在，安装器会停止，不会覆盖。

安装目标：

- `schemas\v1.1_v0.2\`
- `scripts\validate_v1_1_contract_v0_2.py`

V0.1目录 `schemas\v1.1\` 保持不动。

## 四、运行Schema语法验证

```powershell
python .\schemas\v1.1_v0.2\validate_v1_1_schemas.py
```

预期结果：

```text
Schemas checked: 19
Invalid schemas: 0
```

## 五、运行合同验证（预检）

```powershell
python scripts\validate_v1_1_contract_v0_2.py `
  --v1-data-dir data\processed\v1 `
  --v1-1-data-dir data\processed\v1_1 `
  --schema-dir schemas\v1.1_v0.2 `
  --out-dir data\processed\v1_1_audit_v0.2
```

如果尚未生成V1.1 JSONL，预期状态是 `PREFLIGHT_ONLY`。它表示Schema与V1.0基线预检完成，不代表已经迁移或通过真实数据验收。

正式数据验收时再增加 `--require-all-v1-1-files`，要求19个V1.1 JSONL文件全部存在。

## 六、运行10项关键约束回归测试

```powershell
python -m unittest discover -s .\TangPoetry-RAG_V1.1_Schema_Pack_V0.2\tests -v
```

预期：10项测试全部通过。

## 七、安全边界

- V1.0的五个核心JSONL文件只读，不得覆盖。
- V1.1输出只能写入 `data\processed\v1_1\`。
- 不运行全量迁移；先完成《江行無題一百首》四来源回归和八类证据样本的小样本迁移。
- 不因候选成员关系存在就自动确认WorkEntity。
- 不因段落数量或文本相似就自动拆诗、合诗或确认作者。


## 八、2026-12-15真实数据审计记录

在完成分层目录路径兼容修复后，使用包内校验器直接读取项目的真实分层V1.1数据目录，结果如下：

| 检查项目 | 结果 |
|---|---:|
| V1.0文件加载 | 5/5 |
| V1.1文件加载 | 4/19 |
| V1.1记录检查 | 298,244 |
| Schema检查 | 19 |
| Errors | 0 |
| Warnings | 0 |
| Info | 15 |
| 状态 | PASSED |

本结果说明当前已生成的4类V1.1数据通过本轮契约审计；其余15类数据文件尚未生成。不能将该结果解释为全部19类数据实体已经完成。完整运行报告保存在本地审计目录；M3.3.4逐条质量审计JSON另存于项目的`reports/quality/`目录。

