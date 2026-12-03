# 基于多模态大模型的虚假新闻核查助手
## 20261123进度报告
- 已完成选题，确定方向为 02-Multimodal。
- 独立代码仓库正在搭建中。
## 20261203进度报告
项目初始化与数据管道构建
**独立代码仓库链接**：https://github.com/Moony0517/Multimodal-FakeNews-Assistant
本周主要工作：
1. **工程体系搭建**：完成了独立代码仓库的目录规范化，配置了 `README.md`、`requirements.txt`（包含 Torch、Transformers、PEFT 等大模型微调依赖）以及 `.gitignore`，确保代码的可复现性。
2. **多模态数据拉取验证**：编写并跑通了 `test_load_data.py`，成功从 Hugging Face 加载 VLDBench 数据集，并提取了图文样例数据。
3. **指令微调数据构造（核心）**：编写了 `prepare_data.py`，将 VLDBench 原始的 `headline`、`article_text` 和 `image` 字段，清洗并拼接为 Qwen2.5-VL 支持的对话格式（System + Human + GPT）。目前已成功构建包含数百条样本的多模态指令微调数据集，为下周的模型训练打好了基础。
