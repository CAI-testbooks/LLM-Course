# 唐诗知识库构建说明（V0.3）

## 前置条件

已下载并审计 OpenQTS 数据包。原始压缩包位于：

data/raw/OpenQTS/OpenQTS.zip

## 运行方式

在项目根目录运行：

    python scripts\build_poetry_corpus.py

本脚本仅使用 Python 标准库，不需要额外安装依赖。

## 生成内容

1. data/processed/poems.jsonl：规范化主数据，每行一条来源记录。
2. data/txt/volume_001/ 等目录：按卷次分目录，每条来源记录一个 UTF-8 TXT 文件，文件名使用来源 UID。
3. data/processed/duplicate_candidates.json：同名同作者、正文完全相同及缺失题名候选清单。
4. data/processed/corpus_build_report.json 和 corpus_build_report.md：构建统计报告。

## 重要处理原则

- 48,300 条来源记录全部保留，不自动去重、不删除。
- 唯一 UID 用于记录追溯；TXT 文件名不使用诗名，避免重名和 Windows 非法字符。
- 原始诗句字形和行序保留，不做简繁转换、标点改写或文本校勘。
- 简体文本和检索文本暂时留空，后续作为独立派生字段生成。
- 组诗分篇信息、序文、注释、异文类字段及完整 source_raw 均保留。
- 同名同作者候选和正文完全相同候选仅进入复核清单，不视为已确认重复。
- 题名缺失记录不由模型补写，保留原始缺失状态。
- JSONL 是主数据；TXT 是人工阅读和抽查用的派生文件。

## 许可与仓库

OpenQTS 数据许可经本地 Zenodo 元数据读取为 CC BY-SA 4.0。全量 JSONL、TXT 和候选清单默认只保存在本地，不提交到公开 GitHub 仓库。报告和项目文档应保留数据集名称、DOI、版本和许可说明。
