# 进度更新：基于PathCoT的病理视觉推理系统

SX2624007 杨若诚，2026 课程作业 02-Multimodal

- [新版课程报告 PDF](SX2624007-杨若诚-02-Multimodal.pdf)
- [新版 Demo 录像](PathCoT-Demo.webm)
- [代码与复现步骤](https://github.com/MasterAlphZero/PathCoT_Platform)
- [上一版报告与演示 PR #124](https://github.com/CAI-testbooks/LLM-Course/pull/124)

本次新增网页「换序复核（选择题）」模式。对 PathMMU PathCLS / Tiny Test / No.100，同一张原图、原题和选项分别提交给真实的 LLaVA-1.5-7B：直接回答选 A；PathCoT 换序复核选 D，和参考结果一致。原题和选项依数据申请条款在公开录像和截图中隐藏。该单题用于展示复核过程，不代表总体准确率。

报告补充了直接回答、复核完成、阶段展开和历史记录四张实测界面图。在同一台 RTX 3060（12 GB）上，两种方法使用未量化 FP16 LLaVA、同一批 Tiny Test 图像、题干及完整选项。直接回答答对 320/921（34.74%），本项目 PathCoT 复核后答对 334/921（36.26%），提升 1.52 个百分点。报告表 3 列出了四个子集及总体结果。

报告第 7 节给出了环境、模型和数据准备，LLaVA 模型服务与网页启动，以及两种 FP16 方法的离线复现命令。
