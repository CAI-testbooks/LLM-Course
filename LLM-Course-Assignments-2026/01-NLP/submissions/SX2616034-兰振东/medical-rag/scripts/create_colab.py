from __future__ import annotations

import json

from medical_rag.io import resolve_path


def main() -> None:
    cells = []

    def markdown(text):
        cells.append(
            {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}
        )

    def code(text):
        cells.append(
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": text.splitlines(keepends=True),
            }
        )

    markdown(
        """# SX2616034 兰振东 · 中文医疗 RAG\n\n在 Colab 中选择 **运行时 → 更改运行时类型 → T4 GPU**，然后按顺序运行。免费 GPU 的分配由 Colab 决定。\n\n本 Notebook 尚未在 Colab 执行，输出为空。它会运行数据准备、BGE 建库、开发集调参、测试集评估、Qwen-7B 64K 验证和 Web demo；只保存执行后实际得到的结果。CPU 实测结果在随附报告中，不能当作本 Notebook 的 GPU 结果。\n\n将本作业的 `SX2616034-兰振东-01-NLP-代码.zip` 上传到下一格。"""
    )
    code("""from pathlib import Path
import zipfile, subprocess, sys
from google.colab import files

BASE = Path("/content")
PROJECT = BASE / "medical-rag"
if not (PROJECT / "pyproject.toml").exists():
    uploaded = files.upload()
    archive_name = next(name for name in uploaded if name.endswith(".zip"))
    with zipfile.ZipFile(archive_name) as archive:
        for member in archive.infolist():
            if not (BASE / member.filename).resolve().is_relative_to(BASE.resolve()):
                raise ValueError("Unsafe ZIP path")
        archive.extractall(BASE)
assert (PROJECT / "pyproject.toml").exists(), "ZIP must contain the medical-rag project folder"
%cd /content/medical-rag
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[models,train,dev]"], check=True)
subprocess.run(["nvidia-smi"], check=True)
""")
    markdown(
        "## 1. 数据与官方划分\n下载只针对公共数据。cMedQA2 用于非商业研究；原始数据、索引和权重不随代码 ZIP 分发。官方开发集调参，测试集只在选定配置后评估。WHO 页面可能更新，新的数据指纹会写入回执。"
    )
    code("""def run(*arguments):
    subprocess.run([sys.executable, "-m", *arguments], cwd=PROJECT, check=True)

run("scripts.download_data")
run("scripts.prepare_data", "--train-pairs", "6000", "--dev-size", "64", "--test-size", "128")
run("scripts.prepare_sft")
""")
    markdown(
        "## 2. CUDA 推理运行时\n编译固定版本 llama.cpp。T4 使用 FP16 运算，并启用 Q8 KV 缓存以降低 64K 上下文的显存占用。此步骤可能需要数分钟。"
    )
    code("""LLAMA = BASE / "llama.cpp"
if not LLAMA.exists():
    subprocess.run(["git", "clone", "--depth", "1", "--branch", "b12843", "https://github.com/ggml-org/llama.cpp.git", str(LLAMA)], check=True)
subprocess.run(["cmake", "-S", str(LLAMA), "-B", str(LLAMA / "build"), "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release"], check=True)
subprocess.run(["cmake", "--build", str(LLAMA / "build"), "--config", "Release", "--target", "llama-server", "-j", "2"], check=True)
""")
    markdown(
        "## 3. 固定权重版本与 GPU BGE 索引\n此处使用 BGE 原始 PyTorch 权重；报告中的本机版本使用 ONNX int8 转换，两者应作为不同实验记录。"
    )
    code("""import json, torch
from huggingface_hub import snapshot_download, hf_hub_download

assert torch.cuda.is_available(), "This path requires a Colab CUDA GPU"
bge_dir = PROJECT / "models/bge-pytorch"
snapshot_download("BAAI/bge-small-zh-v1.5", revision="7999e1d3359715c523056ef9478215996d62a620", local_dir=bge_dir, allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*.json"])
cloud = json.loads((PROJECT / "configs/neural.json").read_text())
cloud["name"] = "colab-bge-pytorch"
cloud["index_path"] = "indexes/bge-colab"
cloud["embedding"].update({"kind": "sentence_transformer", "model_path": "models/bge-pytorch", "model_revision": None, "dimension": 512, "batch_size": 32})
(PROJECT / "configs/colab.json").write_text(json.dumps(cloud, ensure_ascii=False, indent=2))
run("scripts.build_index", "--config", "configs/colab.json")
run("scripts.tune_retrieval", "--config", "configs/colab.json", "--output-config", "configs/colab-tuned.json")
run("scripts.benchmark_retrieval", "--config", "configs/colab-tuned.json", "--output", "artifacts/colab_retrieval")

qwen_dir = PROJECT / "models/qwen-7b"
parts = [hf_hub_download("Qwen/Qwen2.5-7B-Instruct-GGUF", revision="bb5d59e06d9551d752d08b292a50eb208b07ab1f", filename=f"qwen2.5-7b-instruct-q4_k_m-{i:05d}-of-00002.gguf", local_dir=qwen_dir) for i in [1, 2]]
""")
    markdown(
        "## 4. 64K 模型服务与真实 >32K 验证\nYaRN 扩展不等于已经验证的长文本质量。运行下一格读取实际 prompt token 用量并核验中间位置的记录；失败时保留失败回执。"
    )
    code("""import requests, time
log = (PROJECT / "llama-colab.log").open("w")
server = subprocess.Popen([str(LLAMA / "build/bin/llama-server"), "-m", parts[0], "--alias", "Qwen2.5-7B-Instruct", "--host", "127.0.0.1", "--port", "8080", "-ngl", "99", "-np", "1", "-c", "65536", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--rope-scaling", "yarn", "--rope-scale", "2", "--yarn-orig-ctx", "32768", "--no-context-shift"], stdout=log, stderr=log)
for _ in range(120):
    if server.poll() is not None:
        raise RuntimeError("Model server stopped; inspect llama-colab.log")
    try:
        if requests.get("http://127.0.0.1:8080/health", timeout=2).status_code == 200:
            break
    except requests.RequestException:
        pass
    time.sleep(1)
else:
    raise TimeoutError("Model server did not become ready")

cloud = json.loads((PROJECT / "configs/colab-tuned.json").read_text())
cloud["name"] = "colab-qwen7b-64k"
cloud["retrieval"].update({"abstention_enabled": True, "min_dense_score": 0.55, "min_lexical_coverage": 0.06})
cloud["generation"] = {"backend": "llama_cpp", "model": "Qwen2.5-7B-Instruct", "base_url": "http://127.0.0.1:8080", "max_context_tokens": 65536, "max_output_tokens": 384, "request_timeout": 900, "strict_citations": True, "prompt_version": "source_selection_v3"}
(PROJECT / "configs/colab-llm.json").write_text(json.dumps(cloud, ensure_ascii=False, indent=2))
run("scripts.verify_long_context", "--config", "configs/colab-llm.json", "--output", "artifacts/colab_long_context.json")
run("scripts.evaluate", "--config", "configs/colab-llm.json", "--output", "artifacts/colab_qa")
""")
    markdown(
        "## 5. Web demo\n展示的是本次 Colab 运行的模型与资料库。关闭运行时后，临时服务会结束。"
    )
    code("""from google.colab import output
web_log = (PROJECT / "web-colab.log").open("w")
web = subprocess.Popen([sys.executable, "-m", "scripts.serve", "--config", "configs/colab-llm.json", "--host", "0.0.0.0", "--port", "8000"], cwd=PROJECT, stdout=web_log, stderr=web_log)
time.sleep(5)
output.serve_kernel_port_as_iframe(8000, width="100%", height=880)
""")
    markdown(
        "## 6. 可选 QLoRA\n默认不运行。开启后先停止推理与 Web 服务以释放显存；训练结果只在 Trainer 实际执行后写入。它不属于本机报告中的已测结果。"
    )
    code("""RUN_QLORA = False
if RUN_QLORA:
    web.terminate()
    server.terminate()
    web.wait(timeout=30)
    server.wait(timeout=30)
    run("scripts.train_lora", "--model", "Qwen/Qwen2.5-1.5B-Instruct", "--qlora", "--epochs", "1")
""")
    markdown(
        "## 7. 导出新实验结果\n只下载本次生成的 JSON 指标、日志与可选适配器。发布代码和报告时，请继续排除原始问答、索引及受上游许可约束的素材。"
    )
    code("""import shutil
result_zip = shutil.make_archive("/content/SX2616034-colab-results", "zip", PROJECT / "artifacts")
files.download(result_zip)
""")
    path = resolve_path("notebooks/SX2616034-兰振东-01-NLP-附录.ipynb")
    path.parent.mkdir(parents=True, exist_ok=True)
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": path.name},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    for i, cell in enumerate(cells):
        cell["id"] = f"medical-{i:02d}"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
