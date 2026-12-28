import time

import requests

from .config import EMBED_MODEL, LLM_MODEL, OLLAMA_BASE_URL


class OllamaError(RuntimeError):
    pass


def _post_json(url, payload, timeout, attempts=2):
    """POST JSON，失败重试一次。

    Ollama 在切换模型（chat 模型 ↔ 向量模型）时偶尔会返回 500 或短暂超时，
    单次失败就中断整条评估代价太大，所以给一次重试。
    """
    last_exc = None
    for attempt in range(attempts):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last_exc = e
            if attempt + 1 < attempts:
                time.sleep(1.0)
    raise last_exc


def check_ollama():
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=8)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise OllamaError(
            "无法连接 Ollama："
            f"{OLLAMA_BASE_URL}。请先安装并启动 Ollama（https://ollama.com/download），"
            f"再在终端执行 ollama list 确认服务可用。详情：{e}"
        ) from e


def embed_texts(texts, model=None):
    """调用 Ollama 本地 /api/embed，返回 list[list[float]]。"""
    if not texts:
        return []
    model = model or EMBED_MODEL
    payload = {"model": model, "input": texts}
    try:
        data = _post_json(f"{OLLAMA_BASE_URL}/api/embed", payload, timeout=180)
        vectors = data.get("embeddings")
        if not vectors:
            raise OllamaError(f"Ollama embedding 响应中没有 embeddings：{data}")
        return vectors
    except requests.RequestException as e:
        raise OllamaError(
            f"向量模型调用失败。请确认已执行：ollama pull {model}。详情：{e}"
        ) from e


def chat(messages, model=None, temperature=0.2, num_ctx=None):
    model = model or LLM_MODEL
    options = {"temperature": temperature}
    if num_ctx:
        options["num_ctx"] = int(num_ctx)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options,
    }
    try:
        data = _post_json(f"{OLLAMA_BASE_URL}/api/chat", payload, timeout=300)
        return data["message"]["content"]
    except requests.RequestException as e:
        raise OllamaError(
            f"本地大模型调用失败。请确认已执行：ollama pull {model}。详情：{e}"
        ) from e
