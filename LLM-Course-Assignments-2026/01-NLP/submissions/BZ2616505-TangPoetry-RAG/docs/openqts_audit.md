# OpenQTS 数据审计说明（V0.3）

## 当前已由本地运行确认的事实

- Zenodo DOI：10.5281/zenodo.21333337
- 压缩包：OpenQTS.zip
- 下载文件大小：15,082,187 bytes
- 本地下载脚本报告：checksum verified
- ZIP 内文件：904
- JSON 文件：903
- 主文件：output/all_poems.json
- 主文件记录数：48,300
- 分卷文件：output/volume_001.json 至 volume_900.json（本次清单显示900个卷次文件）
- 作者文件：output/authors.json
- 统计文件：output/dataset_stats.json

以上是当前用户本地运行日志报告的结果，不代表已完成重复记录、空值、作者或卷次一致性审计。

## 重要口径

48,300 是 all_poems.json 中的来源记录数。不得未经审计就称为48,300首互不重复的独立作品。组诗分篇、同名作品、异文和重复记录均需分别统计及人工复核。

## 下一步：刷新元数据并运行完整数据审计

先重新运行下载脚本。它会检查本地压缩包的校验和；如果文件仍然有效，不会再次下载，而会刷新 Zenodo 的 `license`、`access_right` 等元数据字段：

```bat
python scripts\\download_openqts.py
```

随后运行完整审计：

在项目根目录执行：

```bat
python scripts\audit_openqts_dataset.py
```

脚本只读取 OpenQTS.zip，不修改原始压缩包，并生成：

- data/processed/openqts_quality_report.json
- data/processed/openqts_quality_report.md

报告统计字段覆盖率、UID重复、同名同作者候选、正文完全重复候选、组诗标记、序文/注释覆盖率、卷次文件与总表记录数一致性等。

注意：重复候选不是自动删除指令。原始记录必须保留，任何合并或去重都应生成可追溯的映射关系。
