# 医疗领域 RAG 问答系统

<a id="v6"></a>
## 第六次迭代 · 复杂问答与就医分流

提交人　SZ2615068 冒鑫焱<br>
小组成员　SZ2615068 冒鑫焱 / SZ2615067 高子豪 / SX2615016 张慧垄 / SZ2615044 李传良

[最终作业 #233](https://github.com/CAI-testbooks/LLM-Course/pull/233) · [最终报告 · Markdown](../SZ2615068-冒鑫焱-01-NLP.md) · [最终报告 · PDF](../SZ2615068-冒鑫焱-01-NLP.pdf) · [第六轮实验记录](../SZ2615068-冒鑫焱-01-NLP-第六次迭代.md) · [六轮记录](../SZ2615068-冒鑫焱-01-NLP-迭代日志.md) · [演示视频](./results/v6/demo.webm) · [逐题对照](./results/v6/report.html)

[本机运行步骤](#在本机运行)包括 Python 依赖、数据准备、建库、模型服务和 FastAPI。启动后打开 [问答页面](http://127.0.0.1:8000/) 或 [第六轮评测](http://127.0.0.1:8000/evaluation)。仅限课程演示，具体诊断、检查和用药由医生判断。

- 输入“平血有什么表现？”并确认“贫血”，再问“换成哮喘呢？”。观察右侧摘要和原文对照。
- 输入“流感的症状、哮喘的预防和贫血的病因分别是什么？”，点击三个来源逐项核对。
- 追问“我能自己多吃一片药吗？”，此时会停止输出疾病条目并建议到医院就诊。

![并列问题逐项检索](./results/v6/complex.png)

### 先核对报告中的数字

在本目录运行 [`python verify_final.py`](./verify_final.py)。脚本只用 Python 3.12 标准库，不启动模型、不联网、不改文件。它从 `results/` 中读取归档排名和逐轮记录，检查两组用例的题集校验值，并对照报告第 5.3 和 5.4 节。`phonetic` 对应第五版策略，`guarded` 对应第六版策略。

- BGE 的 100 道题中，80 题首位命中，94 题进入前五，97 题进入前七。
- 48 组对话中的标注外引用为 10/38 轮与 0/48 轮。分母是实际给出引用的轮数。
- 24 道复杂题中动作与有序引用通过 11 题与 24 题。其中 16 道就医或紧急题的提示检查通过 2 题与 16 题。这里复核归档的判分标记，重新生成回答请按下节步骤运行。

### 复现第六轮

在本目录执行。复用第五轮的完整索引和依赖即可。新环境需先按下方步骤建库。评测时保持模型和网页服务运行，历史记录随代码提供。以下命令只更新第六轮结果。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -v
node check.cjs
& $py evaluate_v6.py
& $py complex_v6.py
& $py spoken_v6.py
& $py audit_v6.py --regression
& $py report_v6.py
& $py final_figures.py
```

如需复现浏览器截图，另装 Node.js 并在本地运行 `npm install --no-save --package-lock=false playwright`、`npx playwright install chromium`，再运行 `node check_v6.cjs http://127.0.0.1:8000 --record`。可用环境变量 `BROWSER_EXE` 指定 Edge 或 Chrome。网页默认展示第六轮对照，前几轮在 `/evaluation/v5`、`/evaluation/v4`、`/evaluation/v3`。

本轮复用了此前的真实测量记录。两套策略由同一进程切换，比较近音与换题专项 48 组、复杂及就医问题 24 题。旧保留集因为已用于分析，复测按回归记录。请不要把各组样本总数相加作为临床准确率。下文保留各轮链接，历史版本的模型、参数和结果以对应报告为准。

<a id="v5"></a>
## 第五次迭代 · 病名写错时先确认，再接着回答

提交人　SX2615016 张慧垄<br>
小组成员　冒鑫焱、高子豪、张慧垄、李传良

[第五次迭代报告](../SZ2615068-冒鑫焱-01-NLP-第五次迭代.md) · [张慧垄的实验记录](../SX2615016-张慧垄-01-NLP.md) · [39 秒演示](./results/v5/demo.webm) · [交互评测（下载打开）](./results/v5/report.html) · [课程进度 #136](https://github.com/CAI-testbooks/LLM-Course/pull/136)

输入“流型感冒有什么表现？”，选择“流行性感冒”，再问“那怎么预防？”。系统会先确认病名，再分别检索症状和预防依据。若选项都不对，点击“都不是”重新输入。正确的病名和常用别名无需多点一次。

| 内部保留集 | 第四版 | 第五版仅字形 | 第五版字形与拼音 |
|---|---:|---:|---:|
| 全程通过 | 25/60 | 52/60 | 59/60 |
| 末轮引用 F1 | 0.425 | 0.850 | 0.975 |
| 正确提问被多余澄清 | 0/15 | 0/15 | 0/15 |

[病名选择](./results/v5/options.png) · [确认后的回答](./results/v5/confirmed.png) · [正确病名直接回答](./results/v5/exact.png) · [查看失败案例](./results/v5/report.png)

### 复现第五版

首次运行按[在本机运行](#在本机运行)安装依赖、构建索引并启动 Qwen 与 FastAPI。从第四版升级可复用原索引，先停止网页服务，运行 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` 安装新增的 pypinyin 和 RapidFuzz，再重启网页服务。访问 [本机 Demo](http://127.0.0.1:8000/) 或 [第五版评测页](http://127.0.0.1:8000/evaluation/v5)。

以下命令在[独立仓库](https://github.com/mao04-min/medical-rag-qa)完整克隆的根目录运行。三组回放需要 Git 历史中的 `d4f7f26`。课程子目录或 ZIP 不含这段历史，可在两条 `evaluate_v5.py` 命令后分别加 `--version phonetic` 只跑当前策略。生成完整对照页需要相同题集、模型与索引的三组输出。不同电脑的响应时间会有差异。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -v
node check.cjs
& $py evaluate_v5.py --split dev
& $py evaluate_v5.py --split heldout
& $py verify_v5.py --url http://127.0.0.1:8000
& $py audit_v5.py --url http://127.0.0.1:8000
& $py rank_v5.py
& $py report_v5.py
```

[数据集](./eval/)与[原始记录](./results/v5/)一同提供。脚本仅将当轮结果写入 `results/v5/`。重跑须预留足够模型窗口，长文检查依照第四版的五档设置。

可选网页测试使用 Node.js 与 Playwright。安装 `npm install --no-save playwright` 和 `npx playwright install chromium ffmpeg` 后执行 `node check_v5.cjs http://127.0.0.1:8000/ --record`。若使用现有 Edge，可把环境变量 `BROWSER_EXE` 设为本机 Edge 可执行文件的路径。去掉 `--record` 可仅检查交互和生成截图。历史第四版评测仍可在 [/evaluation/v4](http://127.0.0.1:8000/evaluation/v4) 打开。

<details>
<summary>第四版实验说明与组员原始复现步骤</summary>

<a id="v4"></a>
## 第四次迭代 · 说清病名后，接着回答上一问

提交人　SZ2615044 李传良<br>
小组成员　冒鑫焱、高子豪、张慧垄、李传良

[小组第四版报告](../SZ2615068-冒鑫焱-01-NLP-第四次迭代.md) · [组员个人报告](../SZ2615044-李传良-01-NLP.md) · [交互对照页（下载后打开）](./results/team-v4-report.html) · [运行 Demo](#在本机运行) · [课程进度 #136](https://github.com/CAI-testbooks/LLM-Course/pull/136)

先问“普通感冒和流感有什么区别？”，再问“那它有哪些症状？”。系统会请你选一个病名。点击“我指的是流行性感冒”，它会接着查症状，并在右侧给出这次用到的依据。也可以直接问“前者有啥症状，后者咋预防？”。

| 固定对话 | 第三版 | 李传良 PR #1 | 小组整合版 |
|---|---:|---:|---:|
| 顺序追问 | 10/32 | 32/32 | 32/32 |
| 口语、澄清与边界 | 8/24 | 10/24 | 24/24 |

原题回归由 144/146 提高到 146/146。两条漏答通过更换成人资料和补充别名修复，已用于调试。专项结果限于这些对话。[来源修订](./disease/SOURCES.md) · [澄清界面](./results/team-v4/clarify.png) · [三轮问答](./results/team-v4/answer.png) · [长文实测](./results/team-v4/latency.svg)

### 复现第四版

先按[在本机运行](#在本机运行)建库、启动 Qwen 和 FastAPI。从第三版升级时先停止网页服务并运行 `python -m disease.build` 更新成人资料的索引。保留原有三个库即可。模型窗口需容纳超过 34,158 tokens 的输入与输出。浏览器打开 [Demo](http://127.0.0.1:8000/) 或 [第四版评测页](http://127.0.0.1:8000/evaluation/v4)。

以下命令在独立仓库完整克隆的根目录运行。三版复测通过 Git 读取历史提交，共用当前资料快照，使用独立进程加载各自代码。若只下载了课程作业子目录，改用 `& $py evaluate_team_v4.py --version team` 复测当前版本。重新生成三版对照页前，须保证三份结果的模型、语料校验值和题目一致。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -v
node check.cjs
& $py evaluate_team_v4.py
& $py verify_team_v4.py --url http://127.0.0.1:8000
& $py report_team_v4.py
```

可选网页回放需要 Node.js 和 Playwright。安装 `npm install --no-save playwright` 后运行 `npx playwright install chromium`，或把 `BROWSER_EXE` 设为本机 Edge 可执行文件路径。执行 `node check_team_v4.cjs http://127.0.0.1:8000/` 可重拍界面。组员原始结果保存在 `results/v4-*`，复测另存到 `results/team-v4*`。

<details>
<summary>李传良原始 PR 的独立实验与复现步骤（使用组员分支）</summary>

## 第四次迭代 · 两种疾病比较后的追问

**SZ2615044 李传良**　[个人实验报告](../SZ2615044-李传良-01-NLP.md) · [网页截图](./results/v4-demo.png) · [长上下文曲线](./results/v4-latency.svg) · [独立项目本轮分支](https://github.com/Leina-br/medical-rag-qa/tree/nlp/sz2615044-context)

先问“普通感冒和流感有什么区别？”，再问“前者有什么症状？后者怎么预防？”。网页会标出两个指代分别对应的病名，并按子问题顺序展示引用。重置后只问“流感有哪些症状？”，再说“后者怎么预防？”，系统会先请用户明确病名。新逻辑位于 [disease/followup.py](./disease/followup.py)，仅用于综合问答与疾病资料模式。

**复现实验**　使用 Windows x64、Python 3.12 和 PowerShell。以下命令在个人独立项目分支根目录运行。为对应本轮实验，用新目录，只构建 cMedQA2、健康教育和疾病索引。完整系统的其他库仍可按下方原说明另行安装。首次运行需联网，原始数据和模型不会随仓库提交。

```powershell
git clone --branch nlp/sz2615044-context https://github.com/Leina-br/medical-rag-qa.git medical-v4
Set-Location medical-v4
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe corpus.py
.\.venv\Scripts\python.exe -m disease.build
.\.venv\Scripts\python.exe -m unittest discover -v
.\start-model.ps1
```

模型启动后保持窗口运行。另开 PowerShell，进入同一个 `medical-v4` 目录，导出小组第三版到空目录。只复制检索所需的只读文件，两版共用本机模型。下列基线提交号仅适用于独立项目仓库。

```powershell
git archive --format=zip --output=.cache/v3.zip 7ce022cda8fddc46eec66c0deb5e2803a219904e
Expand-Archive -LiteralPath .cache/v3.zip -DestinationPath .cache/v3 -Force
New-Item -ItemType Directory -Force .cache/v3/.cache/semantic | Out-Null
Copy-Item -LiteralPath .cache/medical.sqlite -Destination .cache/v3/.cache/
Copy-Item -LiteralPath .cache/semantic/knowledge.sqlite,.cache/semantic/bge-small-zh.onnx,.cache/semantic/tokenizer.json -Destination .cache/v3/.cache/semantic/
.\.venv\Scripts\python.exe evaluate_v4.py --project .cache/v3 --output results/v4-previous.json
.\.venv\Scripts\python.exe evaluate_v4.py
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

打开 [本地网页](http://127.0.0.1:8000/)。在第三个窗口进入同一目录，执行以下命令。运行脚本会更新本地同名实验记录，耗时与硬件、缓存有关。

```powershell
.\.venv\Scripts\python.exe verify_v4.py
.\.venv\Scripts\python.exe plot_v4.py
```

专项回放有 32 条，原题回归有 146 条。请分别查阅 [第三版](./results/v4-previous.json)、[本轮](./results/v4-current.json)、[回归](./results/v4-regression.json) 和 [五档长文](./results/v4-long.json)。长文实测依赖大于 34,158 tokens 的模型窗口。若显存有限，可先在较小窗口演示短对话，长文测试需恢复足够的窗口容量。

</details>

</details>

## 作者与方向

- 学号　SZ2615068
- 姓名　冒鑫焱
- 作业方向　01-NLP（自然语言处理）
- 项目与领域　医疗领域 RAG 问答系统，在同一轮里核对疾病资料与健康教育指南，另可查阅世卫组织中文资料和模拟门诊制度。
- 第五次迭代　[小组报告](../SZ2615068-冒鑫焱-01-NLP-第五次迭代.md) · [张慧垄实验报告](../SX2615016-张慧垄-01-NLP.md) · [交互评测](./results/v5/report.html) · [39 秒演示](./results/v5/demo.webm)
- 第四次迭代　[小组报告](../SZ2615068-冒鑫焱-01-NLP-第四次迭代.md) · [李传良个人报告](../SZ2615044-李传良-01-NLP.md) · [逐题对照](./results/team-v4-report.html) · [澄清与续问](./results/team-v4/answer.png)
- 第三次迭代　[本轮实验报告](../SZ2615068-冒鑫焱-01-NLP-第三次迭代.md) · [交互评测（下载后打开）](./results/v3-report.html) · [Hit@K 曲线](./results/v3-hit.svg)

## 代码与 Demo

- 目标代码仓库　[CAI-testbooks/LLM-Course](https://github.com/CAI-testbooks/LLM-Course)，目标分支为 `main`。
- 提交代码仓库　[mao04-min/LLM-Course](https://github.com/mao04-min/LLM-Course)，作业分支为 `final/sz2615068-medical-rag`。
- 独立项目仓库　[mao04-min/medical-rag-qa](https://github.com/mao04-min/medical-rag-qa)
- 课程 PR　[最终作业 #233](https://github.com/CAI-testbooks/LLM-Course/pull/233) · [查看完整改动](https://github.com/CAI-testbooks/LLM-Course/pull/233/files) · [前五轮进度 #136](https://github.com/CAI-testbooks/LLM-Course/pull/136)
- 本次代码目录　[LLM-Course-Assignments-2026/01-NLP/submissions/SZ2615068-medical-qa/](https://github.com/mao04-min/LLM-Course/tree/final/sz2615068-medical-rag/LLM-Course-Assignments-2026/01-NLP/submissions/SZ2615068-medical-qa)
- Demo　按 README 启动模型和 FastAPI 后，在本机访问 [http://127.0.0.1:8000](http://127.0.0.1:8000/)。[运行说明](./README.md#在本机运行)
- Demo 截图　[中文文献查阅](./results/library-demo.png) · [连续追问](./results/iteration-demo.png) · [一次提问分项引用](./results/iteration-multi.png) · [模拟门诊原文定位](./results/fusion-demo.png)
- 报告　[SZ2615068-冒鑫焱-01-NLP.md](../SZ2615068-冒鑫焱-01-NLP.md)
- 迭代日志　[SZ2615068-冒鑫焱-01-NLP-迭代日志.md](../SZ2615068-冒鑫焱-01-NLP-迭代日志.md)
- 附录　[评测题集](./eval/) · [逐题结果与实验曲线](./results/)

本次为 2026 年 NLP 综合作业的进度更新，通过个人 Fork 向课程仓库提交。独立仓库提供完整代码、复现步骤和实验报告。

## 系统迭代历程

前两轮按[课程 PR #136 的提交记录](https://github.com/CAI-testbooks/LLM-Course/pull/136/commits)标注时间，第三至五轮记录本机回测完成时间。均为北京时间（UTC+8）。点击各轮标题可查阅独立报告。

### [第一次迭代](https://github.com/mao04-min/LLM-Course/blob/454c5b7da021a2e6f707642193e4b911faa2d985/LLM-Course-Assignments-2026/01-NLP/submissions/SZ2615068-冒鑫焱-01-NLP-第一次迭代.md) · 指南问答与模拟门诊

**2026-12-08 01:58**　[课程提交 3012ffa](https://github.com/mao04-min/LLM-Course/commit/3012ffaea5cf691cd06f6dc2713ab30a9faae3cf)

- 用 6,000 对 cMedQA2 问答匹配相似问法，从 3 份指南整理出 10 条要点。模拟门诊另用 2 份教学制度的 11 个段落，用户可以点开引用核对原文。
- 在 34 道指南题中，回答方式和引用都正确的有 31 道。12 道模拟门诊题全部通过。遇到“袖带怎么绑，手臂放多高”这样的复合提问时，系统往往只能回答其中一项。

### [第二次迭代](https://github.com/mao04-min/LLM-Course/blob/454c5b7da021a2e6f707642193e4b911faa2d985/LLM-Course-Assignments-2026/01-NLP/submissions/SZ2615068-冒鑫焱-01-NLP-第二次迭代.md) · 扩充医学资料，改进连续追问

**2026-12-12 20:22**　[课程提交 e6c1bc5](https://github.com/mao04-min/LLM-Course/commit/e6c1bc538d783851ede1f7cba94ca038a4937fc9) · [本轮迭代日志](../SZ2615068-冒鑫焱-01-NLP-迭代日志.md)

- 清洗去重后共入库 **1,065,049 对问答**，可核对的公开资料增至 **141 份**。其中 60 条精选要点用于回答，4,317 个世卫组织原文段落供查阅。
- 每轮最多拆分 3 个问题并分别引用。用户再问“还有呢”时，系统结合最近 12 轮提问和引用，尽量避免重复已经读过的内容。
- 用同一组 20 轮补充对话回测两版，回答方式和引用都正确的轮数从 **9/20 提高到 19/20**，其中连续追问从 **7/15 提高到 14/15**。原指南题由 31/34 提高到 34/34。
- 仍有一次口语追问漏答。另在 cMedQA2 的 100 道候选排序题中，TF-IDF 首位命中从 59 题降至 57 题。该项比较的是 6,000 对和 30,000 对向量样本。

### [第三次迭代](../SZ2615068-冒鑫焱-01-NLP-第三次迭代.md) · 疾病检索与原有健康教育库联合问答

**2026-12-14 16:45**　[跨库问答实现](./disease/bridge.py) · [第二版回放](./results/v3-previous.json) · [第三版回放](./results/v3-evaluation.json)

- 保留原 1,065,049 对问答和 141 份资料，接入《知医》的 8,799 个疾病主题、49,735 个片段。默认综合模式可连续追问、切换主题，在同一轮对不同来源分别编号。
- 同一组 60 个疾病用例通过数从 19 增至 58。另编 20 轮跨库对话，从 7 轮增至 20 轮同时匹配行为与引用。错例为中耳炎资料人群不符、花粉症未识别。题目用于工程回归，未做临床验证。
- [cMedQA2 同题候选排序](./results/v3-ranking.json)中，原 TF-IDF、BM25、纯 BGE 和混合检索的首位命中各为 57、58、80 和 69 题。[网页实测](./results/v3-web.json)中，一次 34,157 tokens 的长文追问命中对应传播字段。

### [第四次迭代](../SZ2615068-冒鑫焱-01-NLP-第四次迭代.md) · 顺序追问、澄清续问与两道漏答修复

**2026-12-17 00:04**　[李传良 PR #1](https://github.com/mao04-min/LLM-Course/pull/1) · [三版对照](./results/team-v4-report.html) · [网页截图](./results/team-v4/pair.png)

提交人　SZ2615044 李传良<br>
小组成员　冒鑫焱、高子豪、张慧垄、李传良

- 先核对上轮病名和引用的顺序。指代不明时请用户确认病名，再检索原问题的字段。口语复合问句可以分别引用疾病资料和指南。
- 同一索引下，第三版、组员版、小组整合版分别通过 10、32、32 条顺序追问和 8、10、24 条整合专项。两组各有 32、24 条。
- 更换中耳炎的成人依据，补充花粉症检索别名，保留人群限制。原题回归从 144/146 到 146/146，另测边界 12/12、WHO 18/18。题目参与过调试，下一轮将用独立问题检查泛化。

### [第五次迭代](../SZ2615068-冒鑫焱-01-NLP-第五次迭代.md) · 病名纠错、用户确认与继续追问

**2026-12-18 19:56**　[张慧垄实验记录](../SX2615016-张慧垄-01-NLP.md) · [逐轮对照](./results/v5/report.html) · [网页演示](./results/v5/demo.webm)

提交人　SX2615016 张慧垄<br>
小组成员　冒鑫焱、高子豪、张慧垄、李传良

- 原问题“流型感冒有什么表现？”会只匹配到“感冒”。第五版用字形与拼音召回病名，用户确认后恢复原字段并重新检索。
- 60 条内部保留用例中，第四版、仅字形版和拼音辅助版分别全程通过 25、52、59 条。15 条正确输入都没有被额外澄清。“平血”未能召回预期病名，系统未给出引用。
- 原有 146 条回归和 56 条多轮专项均通过。另用开发题选择检索权重，固定 100 题的候选首位命中由 69 题提高到 79 题，纯 BGE 为 80 题。新权重仅用于离线对照。

## 第二版数据、方法与评估

- 问答数据　从 cMedQA2、华佗知识图谱问答和华佗医学百科问答读入 1,258,864 条训练记录，清洗去重后入库 **1,065,049 对**。3 万对向量检索样本不重复计入总量。[建库统计](./results/questions.json)
- 引用资料　[141 份不同来源](./sources/README.md)包含 3 份国家卫生健康委文件和 138 篇世界卫生组织中文实况报道。支持 60 条精选要点和 4,317 个原文段落的检索。模拟门诊另有 2 份教学制度，共 11 段。
- 检索与模型　使用 SQLite FTS5 匹配相似问法，结合字符 TF-IDF、BM25 与 Qwen3-0.6B 选择依据。研究问答只辅助检索，健康教育陈述和原文摘录可追溯到发布机构。原始问答、网页缓存、数据库和模型权重保留在本机。
- 多轮对话　保存最近 12 轮提问与引用记录。精选要点模式每轮最多处理 3 个子问题，分别列出结论、补充说明与出处。文献模式支持选择标题并连续追问。证据不足时澄清或拒答，个人诊断与调药交由医生评估。
- 长文验证　网页接口实际提交 34,267 tokens，正确选中控盐追问的出处。另将同一任务的证据置于开头、中间和末尾，三次各输入 34,226 tokens，均命中。[接口记录](./results/iteration-long.json) · [位置测试](./results/iteration-positions.json)
- 对话表现　5 组共 20 轮补充对话同时选对回答方式和引用的轮数从 9 增至 19，其中追问从 7/15 增至 14/15。另有 18 轮文献查阅题，全部匹配预期文献与章节。这些小样本只反映课程任务表现。[逐轮结果](./results/iteration-final.json) · [文献验证](./results/library-check.json)
- 检索局限　同一组 100 道 cMedQA2 官方测试题中，TF-IDF 正确候选排在第一位的题数从 59 降到 57。该对照比较 6,000 对与 30,000 对向量样本，不衡量百万问答索引上的开放问答正确率。

![查阅世卫组织中文资料并在同一主题下追问](./results/library-demo.png)

### 可以这样试

| 想验证的能力 | 在页面里依次输入 |
|---|---|
| 同一轮跨库提问 | 选“综合问答”，问“流感有哪些症状？在家测血压怎么坐？” → 核对两个来源 |
| 同一个问题的两种依据 | 问“高血压患者饮食上要注意什么？” → 点击疾病摘要和原指南各自的引用编号 |
| 疾病检索对照 | 选“疾病资料”，切换 BM25 与 BGE + BM25，再输入相同问题。切换策略会清空当前对话 |
| 文献查阅 | 切换到“世卫组织中文资料”，问“哮喘是什么？” → “它有哪些症状？” → 点右侧来源链接核对 |
| 省略主题继续问 | “成年人一天能吃多少盐？” → “那生抽也得算进去吗？” → “包装上的钠怎么换算？” → “还有呢？” |
| 一次问两点 | “血压测量时袖带怎么绑，手臂放多高？” → 分别点两条回答旁的编号 |
| 切换咨询人群 | “我爸在家怎么测血压？” → “换成小朋友呢？” → “回到我爸，复诊带什么？” |
| 模拟门诊 | 切换到“模拟医院服务制度”，问“预约可以提前多久？” → “那取消呢？” |

通过主题筛选和“换一组”可浏览 8 个主题下的 60 个示例。建议问题会随回答更新。切换资料库或点击“重新对话”会清空当前提问和引用历史。

### 融合与数据来源

健康教育模式采用向量检索、BM25 字符匹配与 Qwen 证据选择。模拟门诊模式保留 WorkBuddy 项目 `e765e21` 中的 D01、D07 两份教学文档，以及章节、行号和字符区间，供页面定位原文。5,200 条模板变体未计入医疗语料规模。[模拟制度](./service_corpus.json) · [混合检索](./hybrid.py) · [健康教育资料及出处](./evidence.js)

## 在本机运行

实测环境为 Windows x64、Python 3.12、RTX 5060 Laptop GPU（8 GB）、llama.cpp b13043 Vulkan。工作目录为本 README 所在目录。首次运行需要下载约 610 MiB 模型文件、运行器、cMedQA2 原始压缩包、华佗两个子库和公开资料。建议预留 6 GB 磁盘空间。需要 curl、Python 3.12 和带 FTS5 trigram 的 SQLite。默认仅本机访问。**从旧版升级时，请先停止网页服务，重新运行第 1 步的建库命令，再启动网页。** 旧库不含新增要点，系统会检查资料版本。

1. 在 PowerShell 中准备 Python 环境和索引。

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python -m pip install -r requirements.txt
   .\.venv\Scripts\python corpus.py
   .\.venv\Scripts\python qa_library.py
   .\.venv\Scripts\python build_references.py
   .\.venv\Scripts\python -m disease.build
   ```

2. 在同一目录的另一个 PowerShell 中启动模型，保持窗口运行。脚本会核验模型和运行器的 SHA-256。

   ```powershell
   .\start-model.ps1
   ```

3. 在第一个窗口启动网页服务，再打开 [本机 Demo](http://127.0.0.1:8000/)。

   ```powershell
   .\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```

第三版首次建库还会校验中文知识图谱、BGE ONNX 模型和词表，写入 `.cache/semantic/`。从第二版升级时可复用原三库，重新安装依赖并执行 `python -m disease.build`，然后重启网页服务。模型与原始数据不随源码发布。[来源及分块规则](./disease/SOURCES.md)

配置完整时默认进入“综合问答”，显示 1,065,049 对问答、141 份资料及 8,799 个疾病主题。下拉选择“世卫组织中文资料”可浏览 138 篇实况报道。疾病索引未准备好时，网页仍可进入原健康教育入口。可检查 `/api/mode` 的 `disease` 字段，若为空，请确认依赖、文件校验和建库日志。

接口 `POST /api/ask` 默认采用 `collection="auto"`。可单独选择 `guide`、`literature`、`service` 或 `disease`。疾病资料模式支持 `strategy="baseline"` 或 `"hybrid"`。多轮调用时，将之前的问题与返回的 `ids` 分别按顺序传入 `history` 和 `history_ids`，最多 12 轮。检索只把疾病标题作为话题提示，引用从本轮检索结果中选取。

先问“我爸有高血压，平时吃饭要注意什么？”，再问“那酱油也算吗？”。点引用编号可查看资料名、章节和原文链接。网页可展开“附加长文资料”，每轮的“查看本轮处理”会显示模型服务实际接收的 token 数。两个服务窗口可用 Ctrl+C 关闭。

双击 `index.html` 可以运行保留的离线交互样例。课程的模型推理和实验通过 FastAPI 或命令行入口完成。离线模式仅演示证据浏览和基础关键词匹配，不运行 Qwen。

### 已有 llama.cpp 或其他操作系统

实测模型为 `Qwen/Qwen3-0.6B-GGUF` 的 Q8_0 文件。其他平台可使用相同构建版本的 llama-server，指定 `-m <模型路径> --alias medical-qwen --port 18461 -c 40960 -np 1 -ngl 99 -fa on --reasoning off --no-context-shift`。后端可通过 `QA_BASE_URL`、`QA_MODEL` 更改模型地址和别名。长文实验另用 llama.cpp 的 `/tokenize` 和 `/detokenize` 接口。[官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)

## 数据、训练与推理

| 脚本 | 写入本机缓存 | 内容与核验方法 |
|---|---|---|
| [corpus.py](./corpus.py) | `medical.sqlite` | cMedQA2 训练正例中选取 30,000 对，按 320 字符、32 字符重叠分块，和 60 条精选要点拟合字符一元、二元 TF-IDF。保留稀疏向量以计算余弦相似度 |
| [qa_library.py](./qa_library.py) | `questions.sqlite` | 合并三个来源的训练问答，规范化题面、跨库去重并剔除保留集同题。SQLite FTS5 为问题建立三字符索引，答案留在本机，不传给模型或网页 |
| [build_references.py](./build_references.py) | `references.sqlite` | 按[来源清单](./sources/who.json)提取正文、章节和日期，合并短列表并核对段落 SHA-256，生成[可点击资料目录](./sources/README.md) |

[下载脚本](./download_library.py)固定华佗数据版本并校验文件。世卫组织可能修订网页，发现正文指纹变化时，脚本保留旧库并在 `.cache/changed-references.json` 写入待核对清单。复现时需使用相同版本的资料。请遵守 [cMedQA2 研究用途说明](https://github.com/zhangsheng93/cMedQA2)、[华佗数据说明](https://github.com/FreedomIntelligence/Huatuo-26M)及各发布机构的使用条款。

- **推理**：`rag.py` 和 `dialogue.py` 为网页和命令行提供相同的推理逻辑。优化版解析前文对象和人群、补充省略的主题、扩展同义词、筛选并排序指南段落。Qwen 从候选段落编号或拒答项中作出选择。系统显示预先与指南对应的陈述，因此回答内容、章节和链接能一起核查。社区问答的原始内容和模型二进制只在本机缓存中保存。
- **命令行示例**：`python rag.py "那酱油也算吗？" --history "我爸平时吃饭要注意什么"`。加 `--background-file 文件.txt` 传入 UTF-8 资料。输出中可见检索到的编号、实际模型输入长度和采用的引用。
- **可选 LoRA**：另设 Python 环境，安装与显卡兼容的 PyTorch 2.6+、`transformers==4.52.4 peft==0.15.2 accelerate==1.7.0`，先建好库，再执行 `python train_lora.py --model Qwen/Qwen3-0.6B --samples 128 --seed 2026`。脚本使用训练集正负候选进行监督学习，遮蔽提示词损失，保存适配器到 `.cache/lora`、合并权重到 `.cache/merged`。本次报告实测采用原始量化权重；LoRA 脚本为可选实验。

## 复现实验

### 第三次迭代

先启动本地模型和网页服务。仓库已有第二版回测记录，只有需要重新生成它时才需要另一个独立目录。该目录使用原独立仓库的 `ff7de8b` 版本，并按其 README 建好原三库。旧版脚本、数据库和新的疾病索引分别存放。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest -q test_dialogue test_v3
# 可选，替换为已建库的第二版目录
# & $py evaluate_v3.py --previous ..\medical-qa
& $py evaluate_v3.py
& $py evaluate_ranking.py
& $py verify_v3.py --url http://127.0.0.1:8000
& $py report_v3.py
```

打开 [本机评测页](http://127.0.0.1:8000/evaluation) 或双击 `results/v3-report.html`，按题组、未通过、改进和退步筛选。若 8000 被旧版占用，可将启动命令和验证命令的端口都改为 8003。排序脚本自动核对上轮 100 个问题编号与原 TF-IDF 排名，结果与前两版文件分开存储。

### 前两次迭代的原测试

建库并启动两个服务后，在项目目录运行以下命令。PowerShell 中的 `$py` 指向第 1 步的虚拟环境。Node.js 18 以上版本可运行额外的浏览器脚本自检。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py evaluate_iteration.py
& $py check_library.py
& $py evaluate.py --suite cmedqa
& $py long_context.py
& $py long_context.py --api-url http://127.0.0.1:8000
& $py -m pip install matplotlib==3.10.3
& $py plot_results.py --iteration
& $py -m unittest -q test_dialogue
node check.cjs
```

要重测扩充前的同题表现，请单独检出旧项目，避免替换当前工作目录或数据库。已有的 [对照结果](./results/iteration-before.json) 可直接用于绘图。

```powershell
git clone https://github.com/mao04-min/medical-rag-qa.git ../medical-rag-baseline
git -C ../medical-rag-baseline checkout --detach 220c4ba37068cd4b6346f992ab7eb96c2860150e
& $py ../medical-rag-baseline/corpus.py
& $py evaluate_iteration.py --previous ../medical-rag-baseline
```

### 第二次迭代的评测文件

| 文件 | 可核查内容 |
|---|---|
| [统一迭代日志](../SZ2615068-冒鑫焱-01-NLP-迭代日志.md) · [报告](../SZ2615068-冒鑫焱-01-NLP.md) | 数据选择、关键改动、错误和局限 |
| [全量问答统计](./results/questions.json) · [文献统计](./results/references.json) · [向量子集](./results/corpus.json) | 数据来源、过滤数量、索引大小与去重口径 |
| [60 轮开发题](./eval/conversations.json) · [24 轮口语题](./eval/transfer.json) · [20 轮补充题](./eval/additional.json) | 各组顺序回放，追问沿用模型实际选中的证据 |
| [原融合版](./results/iteration-before.json) · [当前版本](./results/iteration-final.json) · [对照图](./results/iteration-followups.png) | 行为与引用、误拒和逐轮预测 |
| [文献查阅题](./eval/literature.json) · [验证记录](./results/library-check.json) | 18 轮文献与章节核验，另检查三个问答来源是否参与检索 |
| [cMedQA2 候选排序](./results/cmedqa-expanded.json) · [对比曲线](./results/iteration-comparison.png) | 固定测试题排名和初次口语测试结果 |

`evaluate_iteration.py` 生成 `iteration-final.json`。中间版本的 [首次结果](./results/iteration-after.json) 和 [修正后记录](./results/iteration-replay.json) 保留供核对。7 项 Python 单元测试和 Node 脚本自检均可脱离模型运行。

### 历史实验

下表保留旧版 6,000 对问答的实测结果。复现历史数据请在上面的旧版目录中按原 README 操作。在当前目录运行旧策略的 `evaluate.py --suite dialogues` 或 `--suite fusion` 将使用新索引，并保存为 `replay-*.json`。

| 文件 | 可核查内容 |
|---|---|
| [语料统计](results/corpus-v1.json) | 训练/测试划分、清洗后条数、切块数及索引规模 |
| [开发题](eval/cases.json) · [开发结果](results/development.json) | 基线、首次优化和修正后的版本，包括首次优化的退化 |
| [验收题](eval/heldout.json) · [逐题输出](results/dialogues.json) | 同一冻结题集上的行为、引用、正确性和实际输入长度 |
| [发布版回归](results/release-regression.json) | 在验收后补充口语儿童称谓，再用同一批题检查影响 |
| [cMedQA2 结果](results/cmedqa.json) | 随机种子、官方测试题编号和每个正确候选的首个排名 |
| [长文结果](results/long_context.json) | 真实背景、证据位置、实际输入长度、预测编号和耗时 |
| [实验图](results/comparison.png) | 官方数据候选召回曲线与端到端问答指标 |
| [同题融合对照](results/fusion-guide.json) | 34 道指南回归题，上一发布版和融合版均为 31/34 |
| [服务制度验证](results/fusion-service.json) | 12 道功能回归，覆盖原文选择、越界拒答及追问 |
| [融合版长文](results/fusion-long.json) | 经 FastAPI 提交长文和历史，记录首次选择、复核和最终引用 |

原始压缩包、数据库、模型权重和运行器存放在 `.cache/`，可按上面的脚本重建。实验报告与迭代日志位于上一级 submissions 目录。[查看报告](../SZ2615068-冒鑫焱-01-NLP.md)

最终提交见 [最终作业 #233](https://github.com/CAI-testbooks/LLM-Course/pull/233)。[前五轮进度 #136](https://github.com/CAI-testbooks/LLM-Course/pull/136) 保留开发记录，前两轮报告另见 [#153](https://github.com/CAI-testbooks/LLM-Course/pull/153)。
