# 拾词 · 基于 RAG 的大学英语四六级备考问答系统

系统先从本地词典、例句和备考卡片查找资料，再用 Qwen3-4B 组织回答。运行时只访问本机，未微调模型。

## 启动网页

1. 使用 Windows 11 x64、64 位 Python 3.12（安装时加入 PATH）、curl.exe 和支持 Vulkan 的显卡驱动。测试机有 16 GB 内存、RTX 3060 Laptop 6 GB。建议预留 10 GB 空间。
2. 双击“启动系统.cmd”。首次联网安装依赖、下载模型和词典、构建索引，完成后自动打开网页。下载中断可检查网络后重试。以后可离线运行。
3. 浏览器未打开时，复制窗口显示的地址，通常是 http://127.0.0.1:8870/ 。先问“abandon 是什么意思”，再问“查词典例句”，查看原句和中文译文。继续问“用它造句”，查看模型生成的句子。测试长文时，展开“添加笔记”，加载 34k 示例，选择全文模式，依次问“本周个人计划中，晨间听写每天安排多少分钟？”、把晨间听写换成午间精读、晚间翻译。预期依次为 17、43、26 分钟。清空笔记后回到普通问答。
4. 按 Ctrl+C 或双击“关闭系统.cmd”退出。关闭网页标签不会释放模型。

## 手动复现

在本文件所在目录打开 PowerShell。已完成首次启动时，关闭网页服务后直接运行最后一行即可比较两组。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r src\requirements.txt
.\.venv\Scripts\python.exe -X utf8 src\download.py
.\.venv\Scripts\python.exe -X utf8 src\indexer.py
.\.venv\Scripts\python.exe -X utf8 src\app.py --open
# 演示结束后按 Ctrl+C，再运行评估
.\.venv\Scripts\python.exe -X utf8 src\evaluate.py
```

评估只改变检索方式。基线使用字符 TF-IDF，优化组先识别明确的词义、词典例句和复习建议请求，按词头或主题查找。其余问题融合 BM25 与 BGE 后重排。两组都取第一条资料回答同样的 20 题，另用 100 道检索题和 24 道补充题分别测排名。检索耗时取每题平均值，包含分流判断，不含模型生成。评估跳过网页的主题置顶、改写和回退。结果直接打印。

- 准确率按预设关键词、用法模式和拒答判定。引用 F1 按全部问题的正确来源数、输出来源数和标准来源数计算。拒答不附来源。
- 幻觉率统计非拒答中出现无依据事实或建议的比例。AI 辅助逐条核对的标签只适用于问题、证据、回答三者完全一致的情况。若措辞改变，终端会展示原文请你复核。答非所据、把六级资料当四级用、增添材料没有的建议，输入 1。忠实改写或符合词义的自拟例句，输入 0。生成结果和耗时可能随机器和推理环境变化。
- 直接查表时只返回匹配项，最多 5 条。Top-k 命中率看前 k 项是否包含目标。MRR@5 是正确资料首次出现名次的倒数平均值，前五未出现计 0。

## 文件用途

| 文件 | 作用 |
|---|---|
| 启动系统.cmd、关闭系统.cmd | Windows 启停入口 |
| src/requirements.txt、src/hash.json | Python 依赖版本和词典校验值 |
| src/download.py、src/guide.py、src/indexer.py | 下载并校验资源、整理考试与复习卡片、清洗分块并建立 FAISS 索引 |
| src/search.py、src/engine.py、src/tutor.py | 检索和重排、本地模型推理、追问和回答核对 |
| src/app.py、src/index.html、src/stop.py | FastAPI 后端、网页、停止本机服务 |
| src/sample.py | 网页使用的长笔记示例 |
| src/evaluate.py | 两组共用的题目、判分规则与指标计算 |
| .gitignore | 排除自动生成的环境、缓存、模型和个人练习库 |

资料取自 [kajweb/dict](https://github.com/kajweb/dict) 的四、六级词书和[教育考试院](https://cet.neea.edu.cn/html1/folder/16113/1586-1.htm)的笔试信息。复习建议单独编写。模型下载地址在 download.py。运行后生成的 assets 和 .venv 只保留在本机。

