"""检索式扩展：把问题额外翻译成英文学术检索式，与中文原问题一起检索。

为什么需要：
语料以英文论文为主，而 BM25 是词法检索。中文问句送进 BM25，在英文语料上
几乎命中不到任何词项，混合检索直接退化成纯向量检索。而向量检索容易返回
"语义相近但术语不对口"的段落——问"SLA 为什么翘曲"，回来的是
"mask projection 曝光速度""hatch spacing 重叠"。

补一条英文检索式后，BM25 能精确命中 warpage / shrinkage / porosity 这类术语。
实测 SLM 孔隙问题：中文检索式命中 1/4 个要点、首条距离 0.373；
加英文检索式后命中 2/4，首条距离 0.303，返回段落变成
"increasing the laser scan speed while maintaining sufficient..."。

扩展失败不影响主链路：拿不到结果就只用原问题检索。
"""

import re

from .config import AUX_MODEL
from .ollama_client import OllamaError, chat

EXPAND_PROMPT = """把下面的增材制造领域问题改写成 {n} 条英文学术检索式，用来检索英文论文。

要求：
- 每条不超过 12 个英文单词，保留工艺名和关键术语（缺陷、参数、材料）。
- 用论文里的常见术语，例如 warping、shrinkage、residual stress、porosity、interlayer bonding。
- 只输出 {n} 行，每行一条检索式，不要编号、不要解释、不要中文。

问题：{question}"""

_ASCII_WORD = re.compile(r"[A-Za-z]{3,}")
_NUM_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.、)])\s*")

MAX_QUERY_CHARS = 120


def _clean_line(line):
    line = _NUM_PREFIX.sub("", (line or "").strip())
    line = line.strip().strip("`\"'“”").strip()
    return line


def _usable(line):
    if not line or len(line) > MAX_QUERY_CHARS:
        return False
    if len(line) < 8:
        return False
    # 必须是英文：中文检索式对英文语料的 BM25 没有贡献
    words = _ASCII_WORD.findall(line)
    if len(words) < 2:
        return False
    ascii_chars = sum(1 for ch in line if ch.isascii())
    return ascii_chars / max(len(line), 1) >= 0.7


def expand_queries(question, n=2):
    """返回最多 n 条英文检索式；模型不可用或输出不合格时返回空列表。"""
    question = (question or "").strip()
    if not question:
        return []

    try:
        raw = chat(
            [{"role": "user", "content": EXPAND_PROMPT.format(n=n, question=question)}],
            model=AUX_MODEL,
            temperature=0.0,
        )
    except OllamaError:
        return []

    out = []
    for line in (raw or "").splitlines():
        line = _clean_line(line)
        if _usable(line) and line.lower() not in {x.lower() for x in out}:
            out.append(line)
        if len(out) >= n:
            break
    return out
