# 唐诗数据集来源与许可说明

本文档记录本项目候选唐诗数据源、版本识别方式、用途边界和许可注意事项。数据导入前必须保留原始文件，不得覆盖或静默修改来源文本。

## 1. 主数据源：OpenQTS

- GitHub 仓库：https://github.com/rbnyng/OpenQTS
- 数据发布记录：https://zenodo.org/records/21333337
- DOI：10.5281/zenodo.21333337
- 论文：https://aclanthology.org/2026.aacl-long.64/
- README 声明的底本来源：中国维基文库《全唐诗》
- README 声明的数据许可：CC BY-SA 4.0（仍需与 Zenodo 发布记录的机器可读许可字段核对）
- README 声明的代码许可：AGPL-3.0

OpenQTS 提供诗歌 UID、卷次、作者元数据、组诗信息，以及可用时的序、注释和异文。数据记录示例包含 uid、volume、author、title、poem、part_index、total_parts、preface、notes 和 variants 等字段。

### 统计数字必须按实际版本核验

论文发表版本报告 48,300 首诗、2,602 位作者、900 卷。当前 GitHub README 使用约 50,000 首诗、4,000 多位作者的概数。不同数字可能来自版本或统计口径差异；本项目不得预先把其中任何数字写成实际下载结果。

完成下载后，应记录：
1. Zenodo DOI 和记录版本；
2. 文件名、文件大小、服务器提供的校验和及本地校验结果；
3. JSON 实际记录数、唯一 UID 数、作者数、卷次覆盖情况；
4. 空标题、空作者、空正文、重复 UID 和异常记录数量。

OpenQTS README 将作者资料的部分字段标注为 Wikidata、CBDB、VIAF 或算法推断来源。因此，作者生卒年、时期、性别、职业等扩展字段不得一概视为《全唐诗》原始典籍记载；必须保留字段级来源信息，并与诗歌原文和卷次证据区分。

## 2. 辅助数据源：chinese-poetry

- GitHub 仓库：https://github.com/chinese-poetry/chinese-poetry
- 唐诗目录：https://github.com/chinese-poetry/chinese-poetry/tree/master/全唐诗
- 仓库 README 声明约 5.5 万首唐诗；
- 仓库根目录 LICENSE 文件为 MIT。

该项目适合作为补充检索和交叉核验来源。但其 README 说明数据来源于互联网，未提供与 OpenQTS 相同粒度的逐条采集与出处追踪说明。因此：

- 不将其记录数与 OpenQTS 记录数直接相加；
- 不因题名和作者相同就自动合并记录；
- 不用它单独证明《全唐诗》卷次；
- 交叉核验时保留来源仓库、文件路径、记录 ID 或原始字段；
- 对底层文本、注释及第三方内容的权利状态保持审慎，仓库 MIT LICENSE 不应被解释为自动消除所有上游内容权利问题。

## 3. 本项目的数据源优先级

1. 原始诗歌文本和卷次：优先保留 OpenQTS 记录及其《全唐诗》卷次定位。
2. 作者扩展信息：保留 OpenQTS 的字段级来源标记；推断字段与典籍原始字段分开。
3. 辅助文本核对：使用 chinese-poetry 进行候选交叉比对，不自动覆盖主数据。
4. 争议文本、异文和归属问题：标记为待核验，不让生成模型自行补齐。

## 4. 许可与仓库管理

### Zenodo 许可字段核验注意事项

用户首次运行下载脚本时，终端显示 `License/rights metadata: None`。这并不能证明数据没有许可证：当时脚本只读取了 `metadata.rights`，没有读取 Zenodo API 的 `metadata.license` 字段。Zenodo API 文档将许可标识定义在记录的 metadata.license，并将开放状态放在 metadata.access_right。已更新的下载脚本会同时保存并显示这两个字段。请重新运行 `python scripts\\download_openqts.py` 刷新本地 `zenodo_record_metadata.json`；若 license 仍为空，再以 Zenodo 记录页面 Rights 区域和数据发布说明为准。在许可核验完成前，不上传完整原始语料或全量派生数据到公开仓库。


OpenQTS README 声明数据集采用 CC BY-SA 4.0，代码采用 AGPL-3.0。若分发基于该数据集形成的改编数据，应按适用许可履行署名、相同方式共享等义务。具体使用边界以数据发布记录和许可正文为准。

本项目当前采用以下保守做法：

- 原始压缩包、完整清洗数据、批量 TXT 和向量索引保存在本地，不默认上传到 GitHub；
- GitHub 主要保存本项目自编代码、数据处理脚本、数据字典、来源清单、统计报告模板及少量必要样例；
- 不复制 OpenQTS 的 AGPL-3.0 程序代码到本项目；
- 在实验报告、Demo 引用和数据说明中注明数据集名称、作者、DOI、来源及许可；
- 不在尚未核验许可前，将不同来源数据合并后以单一许可证重新发布。

## 5. 已核验的公开资料

- OpenQTS 论文：Young, R. (2026). OpenQTS: A Metadata-Rich Open Dataset for Tang Dynasty Poetry. AACL-IJCNLP 2026.
- OpenQTS 数据发布：Zenodo DOI 10.5281/zenodo.21333337.
- OpenQTS 数据和代码许可说明：OpenQTS GitHub README。
- chinese-poetry 数据规模说明：chinese-poetry GitHub README。
- chinese-poetry 仓库许可：chinese-poetry GitHub LICENSE。

最后更新时间：2026-12-12。
