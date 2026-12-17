# TangPoetry-RAG PR03 Gate 1 执行包（范围修正版）

本执行包用于完成PR03第一道数据质量与回归门槛。修正版仅调整隔离回归的Schema验收范围，不改变数据、导入逻辑、既有基线或预期统计。

## 文件

- `scripts/audit_m3_3_5_root_cause.py`：对M3.3.4的180条异常记录逐条回查原始B1 JSON文件，校验作者、题名、paragraphs和原文，并核对原始文件SHA-256前后不变；输出JSON、CSV、Markdown报告。
- `scripts/run_pr03_gate1.ps1`：一键运行M3.3.5根因审计、四来源《江行無題一百首》对照、候选映射构建、400个SourceOccurrence回归导入及Schema验证。

## 安装

将ZIP解压到本地权威研发仓库根目录，例如：

`D:\GitHub\TangPoetry-RAG`

解压后覆盖/新增：

- `scripts\audit_m3_3_5_root_cause.py`
- `scripts\run_pr03_gate1.ps1`

## 执行

```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr03_gate1.ps1"
```

脚本优先使用当前用户的Python 3.15安装路径：`%LOCALAPPDATA%\Programs\Python\Python315\python.exe`；若不存在则使用PATH中的`python`。

## 本次Schema验收范围说明

《江行無題一百首》隔离回归本阶段只生成以下5种V1.0实体文件：

- source_datasets
- source_records
- source_occurrences
- text_versions
- work_candidates

Schema注册表共有9种实体类型。`work_entities`、`author_entities`、`evidence`、`rag_documents`尚未由本阶段回归程序生成，属于后续阶段，不应作为本次缺失文件判错。

修正版不传入`--fail-on-missing`，但会逐条验证所有已生成JSONL文件，并进一步机器检查上述5种必需实体均存在、记录数大于0、Invalid records为0且valid_records等于records。不会通过创建空文件来满足检查。

## 成功验收标准

### M3.3.5

- 原始B1记录核对：180/180；
- 仅含标点：176；空文本：4；缺题名：155；
- 8项来源链路检查均180/180；
- 原始B1文件审计前后SHA-256一致；
- 不自动补建作品关系或修改来源数据。

### 《江行無題一百首》

- SourceRecord：202；
- SourceOccurrence：400；
- TextVersion：800；
- WorkCandidate：205；
- 多来源精确文本簇：134；单来源候选：71；
- 作者字段冲突候选：73；跨序号候选：38；
- 两两精确匹配边：282；
- 本阶段生成的5种实体全部通过Schema验证，Invalid records=0。

## 输出与数据保护

每次运行生成独立目录：`data\processed\pr03_gate1_<时间戳>\`。其中包含根因审计、四来源对照、候选复核包和独立V1.0回归数据。

原始数据、现有`data\processed\v1`、现有`data\processed\v1_1`均只读；回归数据写入独立时间戳目录，不覆盖既有文件。四来源对照脚本会先备份旧的固定路径报告，再重新生成。

不要将完整原始语料或全量派生JSONL提交到公开课程仓库。执行成功后，先检查审计报告，再选择提交代码、精简报告和必要证据。
