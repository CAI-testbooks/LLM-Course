"""可选的检索重排：用本地交叉编码器给候选片段重新打分。

为什么需要：
- 现在为了证据覆盖 ≥60% 得用 top_k=8 + small-to-big，上下文长、生成慢；
- 交叉编码器能把真正相关的片段排到前 5，用更小的 top_k 维持覆盖，
  顺带缓解"正确片段排在 6-10 名但向量相似度不够"的语义鸿沟问题。

运行方式（由环境变量控制，全都没配时自动跳过、不影响主流程）：
    RERANK_MODEL=D:/111/models/bge-reranker-base
        # 必须：本地模型目录
    RERANK_POOL=16
        # 可选：参与重排的候选数
    RERANK_GPU_PYTHON=D:/111/PythonProject/.venv/Scripts/python.exe
        # 可选：项目 venv 的 torch 是 CPU 版时，用这个带 CUDA 的 python
        # 启动 amrag/rerank_worker.py 子进程，把打分放到 GPU 上（~0.12s/16条）
"""

import json
import os
import subprocess
import threading

from .config import RERANK_GPU_PYTHON, RERANK_MODEL

_lock = threading.Lock()
_loaded = False
_model = None
_tokenizer = None
_worker = None
_load_error = ""


def available():
    return bool(RERANK_MODEL) and os.path.isdir(RERANK_MODEL)


def status():
    """返回当前状态描述（供调试/日志）。"""
    if not RERANK_MODEL:
        return "未配置 RERANK_MODEL"
    if not os.path.isdir(RERANK_MODEL):
        return f"模型目录不存在：{RERANK_MODEL}"
    if _worker is not None:
        return f"已加载（GPU 子进程）：{RERANK_MODEL}"
    if _model is not None:
        return f"已加载（本地）：{RERANK_MODEL}"
    if _load_error:
        return f"加载失败：{_load_error[:120]}"
    if RERANK_GPU_PYTHON:
        return f"待启动 GPU 子进程：{RERANK_MODEL}"
    return f"待加载：{RERANK_MODEL}"


def _start_worker():
    """启动 GPU 子进程（若 RERANK_GPU_PYTHON 可用），失败返回 None。"""
    global _worker, _load_error
    if not RERANK_GPU_PYTHON:
        return None
    if not os.path.exists(RERANK_GPU_PYTHON):
        _load_error = f"RERANK_GPU_PYTHON 不存在：{RERANK_GPU_PYTHON}"
        return None
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rerank_worker.py")
    env = dict(os.environ)
    env.setdefault("USE_HUB_KERNELS", "0")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        _worker = subprocess.Popen(
            [RERANK_GPU_PYTHON, "-u", script, "--model", RERANK_MODEL],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1, env=env,
        )
        return _worker
    except Exception as e:  # noqa: BLE001
        _load_error = str(e)
        _worker = None
        return None


def _load():
    global _loaded, _model, _tokenizer, _load_error
    if _loaded:
        return _worker is not None or _model is not None
    with _lock:
        if _loaded:
            return _worker is not None or _model is not None
        _loaded = True
        if not available():
            _load_error = "RERANK_MODEL 未配置或目录不存在"
            return False
        if _start_worker() is not None:
            return True
        try:
            # 同 train_lora.py：transformers 5.x 默认拉取需要 triton 的 kernel，Windows 上会失败
            os.environ.setdefault("USE_HUB_KERNELS", "0")
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            _tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
            _model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL)
            _model.eval()
            if torch.cuda.is_available():
                _model = _model.to("cuda")
        except Exception as e:  # noqa: BLE001
            _load_error = str(e)
            _model = None
            _tokenizer = None
        return _model is not None


def scores(query, docs, max_length=512):
    """对 (query, doc) 打分，返回与 docs 等长的浮点分数列表；不可用时返回 None。"""
    if not docs or not _load():
        return None
    if _worker is not None:
        try:
            req = json.dumps({
                "query": query,
                "docs": [(d or "")[:2000] for d in docs],
                "max_length": max_length,
            }, ensure_ascii=False)
            _worker.stdin.write(req + "\n")
            _worker.stdin.flush()
            line = _worker.stdout.readline()
            resp = json.loads(line) if line else {}
            sc = resp.get("scores")
            return [float(x) for x in sc] if sc is not None else None
        except Exception:
            return None
    try:
        import torch

        pairs = [[query, (d or "")[:2000]] for d in docs]
        feats = _tokenizer(
            pairs, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        device = next(_model.parameters()).device
        feats = {k: v.to(device) for k, v in feats.items()}
        with torch.no_grad():
            logits = _model(**feats).logits
        return [float(x) for x in logits.view(-1).tolist()]
    except Exception:
        return None
