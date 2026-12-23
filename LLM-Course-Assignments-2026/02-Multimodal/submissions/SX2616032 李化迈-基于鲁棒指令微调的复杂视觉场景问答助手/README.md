知景 · 基于鲁棒指令微调的复杂视觉场景问答助手

大模型课程 · 方向 02 图形图像及多模态综合作业 · 初版

用中文向图片或视频提问。可以同时比较 6 张图，也可以对视频均匀取帧，追问物体的位置、变化和图表中的数量关系。页面可切换基座与微调模型，并对同一问题加入图像和文字干扰。



一键启动

在 Windows 上解压到可写目录，双击 start.bat。保留启动窗口，打开 本地演示，看到绿色的“模型已就绪”即可提问。首次加载权重需要等待。关闭服务可在启动窗口按 Ctrl+C。

- 使用 64 位 Python 3.11 或 3.12。实测环境为 Windows、Python 3.12.3 和 RTX 3060 Laptop 6 GB。推荐 NVIDIA 显卡及支持 CUDA 12.8 的驱动。
- 已附鲁棒微调和普通微调两套 LoRA 权重。新电脑首次运行会建立 .venv、安装依赖并从魔搭下载约 4.26 GB 的基座文件。建议预留 25 GB 空间。安装了 uv 时优先使用 uv，否则使用 pip。模型文件按 SHA-256 校验。无需 API 密钥，运行 Demo 无需下载训练集。
- 模型与依赖已齐备时可以离线运行。问答服务仅监听本机，图片在内存中处理，视频解码使用临时目录。视频仅分析抽取的画面，不分析音频，采样可能漏掉短暂事件。
- 原始上传限制为 64 MB。支持 JPG、PNG、WebP、BMP 和常用视频封装，如 MP4、WebM、MOV。视频能否播放和取帧取决于浏览器和 OpenCV 支持的编码。单图最多 3600 万像素，模型端普通和高清模式的总像素预算分别约为 50 万和 105 万，多图或多帧共享预算。

其他启动方式在项目根目录执行。Linux 使用 python3 start.py，下文命令中的 .venv\Scripts\python.exe 对应 Linux 的 .venv/bin/python。

  场景                          	命令                                   
  正常启动                        	python start.py                      
  检查安装和所有模型文件的校验值             	python start.py --check              
  切换下载源                       	python start.py --source huggingface 
  更换端口，不自动打开浏览器               	python start.py --port 7861 --no-open
  仅用 CPU 推理，速度较慢，建议至少 16 GB 内存	python start.py --cpu                

课堂演示

1. 街景推理　选择街景，问“穿黄色外套的人在哪里？右侧有哪些交通工具？”，再问“那个人的帽子是什么颜色？”。同一组素材保留最近三轮上下文。
2. 干扰测试　输入“前方背对镜头、戴红色帽子的人，外套是什么颜色？”。打开干扰开关再次提问。服务端将画面亮度降至 54%，按 JPEG 质量 28 重编码，并在问题前加入未经核实的“蓝色”猜测。左侧只预览亮度变化。可以切回基座比较。切换模型或干扰开关后上下文重置，上一个问题会回填到空输入框。
3. 图表计算　借阅量最高的周四为 84 册，最低的周一为 36 册，差 48 册。
4. 多图对比　三月东区 74 单，西区 89 单，西区多 15 单。点击缩略图切换预览，推理时按编号传入全部图片。
5. 视频时序　示例中红色货车从 A 开往 B。可以选择 2、4、6 或 8 帧。回答下方列出采样时间，按视频帧率估算。

演示素材和问题由浏览器提供，回答由本机模型生成。实际截图可查看 街景问答、受干扰的街景、图表、双图、视频。

复现数据与训练

请先退出占用 GPU 的演示窗口，再运行下列命令。只有复现数据、训练或重新推理评分时才需要这一节。

    python start.py --check
    .venv\Scripts\python.exe prepare.py
    .venv\Scripts\python.exe train.py --mode robust --name robust_run
    .venv\Scripts\python.exe train.py --mode clean --name clean_run

数据来源与对齐　ChartQA 用于图表读数和推理，A-OKVQA 用于真实场景常识选择题。脚本从 Hugging Face 获取固定版本的首个训练分片、ChartQA 测试集和 A-OKVQA 验证集，共约 811 MB。只读取 Parquet，按文件摘要校验来源。图像统一方向和色彩，过滤坏图、空问题和无效标注，按图像与问题去重，并排除与评测集像素内容完全重复的训练图像。

默认随机种子 42。训练包含 32 条图表题、32 条场景选择题、30 条依据 A-OKVQA 训练照片另写的中文问答。中文标注在 data/zh.json，第一列为首个训练分片的行号，涵盖空间关系、错误前提和无法确定的细节。评测包含 16 道图表题和 16 道场景选择题。可用 prepare.py --train 256 --test 100 扩大样本，两个参数分别是每个数据集的英文题目抽样数。设为 0 时使用对应的整个已下载分片或评测集。处理结果写入 data/aligned/。

训练方法　基座为 Qwen3-VL-2B-Instruct，用 Transformers 加载，采用 PEFT 量化微调。冻结基座，以 NF4 量化语言层，在 28 层语言自注意力的 q_proj 和 v_proj 上训练秩为 8 的 LoRA，共 1,605,632 个可训练参数。只计算助手答案和结束标记的交叉熵。每次累积 4 条样本梯度，默认 47 次参数更新。

  训练方式       	每条样本的两次输入                               
  clean 普通微调 	原图、原始问题重复两次                             
  robust 鲁棒微调	一次原始输入，一次亮度 72%、JPEG 质量 42 并添加“红色”干扰猜测的输入，监督答案保持相同

两组使用相同样本顺序及更新次数。可用 --rank 16 调整秩，--epochs 2 增加轮次，--checkpoint 减少训练激活占用。训练依赖 CUDA。显存紧张时尝试 --side 352 --checkpoint。新训练请指定新的 --name 以保留随包模型。要在页面试用普通微调，请先关闭当前服务，再运行以下 PowerShell 命令。

    $env:SCENE_ADAPTER = "adapters/clean"
    python start.py

默认使用 adapters/robust。在新终端启动可恢复默认选择。

验证与评分

    .venv\Scripts\python.exe -m unittest discover -s tests -v
    .venv\Scripts\python.exe evaluate.py --adapter adapters/robust_run --out results/robust_run
    .venv\Scripts\python.exe evaluate.py --adapter adapters/clean_run --only tuned --out results/clean_run

每个样本使用原始和受干扰两种输入，评测扰动与页面“干扰测试”一致，生成时使用贪心解码。ChartQA 采用 Relaxed Accuracy，数字允许 5% 相对误差，目标为零时要求数值等于零，文本忽略大小写和空白差异。A-OKVQA 按选择题正确率计分，B 和 B. 选项内容 都按 B 判定。是否只输出字母另行统计。每个任务同时记录两次回答的一致率和两次都正确的比例。

随包保留 基座与鲁棒微调结果、普通微调结果，以及同目录的逐题预测。无需下载模型即可用 python evaluate.py --rescore --out results/robust 从已有预测重算指标，此命令会更新对应目录中的结果文件，依赖 Pillow。

初版边界　32 题抽样中三种配置的答题准确率相同。两种微调改善了选择题只输出字母的格式遵循情况。当前样本没有显示鲁棒微调相对普通微调的准确率优势，不能据此推断完整基准性能。图表计算、计数、细小文字和时序推断仍需人工核对。

文件与素材

  位置                                  	用途                                      
  start.bat、start.py、download_model.py	依赖安装、模型下载、启动与检查                         
  app.py、media.py、vision.py、web/      	FastAPI 流式服务、图片与视频处理、推理、交互页面            
  prepare.py、train.py、evaluate.py     	构建数据、微调、评测                              
  adapters/{clean,robust}/            	适配器、参数和逐步训练日志                           
  make_examples.py                    	生成两组图表和短视频。已附成品，重新生成时可用 SCENE_FONT 指定中文字体路径
  tests/、docs/、results/               	自动化测试、浏览器实测截图和评分输出                      

街景原图为 Kristoffer Trolle 拍摄的 Pedestrians and traffic on Waterloo Bridge, London (2016)，采用 CC BY 4.0 许可。干扰模式在内存中改变亮度与压缩质量，原图保留。基座、数据集及来源图片遵循各自许可，仓库不包含基座权重或公共数据集原始分片。
