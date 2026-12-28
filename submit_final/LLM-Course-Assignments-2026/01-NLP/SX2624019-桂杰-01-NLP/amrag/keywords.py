"""关键词匹配，供工艺打标与问题改写共用。

英文关键词必须按词边界匹配。早先用 `kw in text` 做子串匹配时，
DED 的关键词 "ded" 会命中 "added"、"provided"、"modeled"，
于是几乎每篇文档都被判出几十段 DED 内容，工艺标签彻底失真。
中文没有词边界概念，仍按子串匹配。
"""

import re

_boundary_cache = {}


def _ascii_pattern(kw):
    pat = _boundary_cache.get(kw)
    if pat is None:
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])")
        _boundary_cache[kw] = pat
    return pat


def match_count(text, keywords):
    """返回命中的关键词个数（同一个关键词只计一次）。"""
    if not text:
        return 0
    lowered = text.lower()
    hits = 0
    for kw in keywords:
        kw = (kw or "").strip()
        if not kw:
            continue
        if kw.isascii():
            if _ascii_pattern(kw).search(lowered):
                hits += 1
        elif kw in text:
            hits += 1
    return hits


def score_by_key(text, key_keywords):
    """对 {key: [关键词]} 逐个打分，返回 {key: 命中数}（未命中的 key 不出现）。"""
    scores = {}
    for key, keywords in key_keywords.items():
        hits = match_count(text, keywords)
        if hits:
            scores[key] = hits
    return scores
