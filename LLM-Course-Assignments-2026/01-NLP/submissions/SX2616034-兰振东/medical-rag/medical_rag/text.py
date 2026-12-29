from __future__ import annotations

import re
import unicodedata
from collections import Counter


ARTICLE = re.compile(
    r"^(第[零〇一二三四五六七八九十百千万\d]+条(?:之[零一二三四五六七八九十\d]+)?)\s*"
)
STOP_TERMS = {
    "什么",
    "如何",
    "可以",
    "是否",
    "这个",
    "那个",
    "哪些",
    "多少",
    "应该",
    "有关",
    "规定",
    "法律",
    "根据",
    "问题",
    "请问",
    "一下",
    "中国",
    "我们",
    "他们",
}


def clean_line(line: str) -> str:
    line = unicodedata.normalize("NFKC", line).replace("\x00", "")
    line = re.sub(r"<!--.*?-->", "", line)
    line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
    line = re.sub(r"<[^>]*>", "", line)
    return re.sub(r"[\t \u3000]+", " ", line).strip()


def lexical_tokens(text: str) -> list[str]:
    """CJK bigrams plus Latin/number terms; no whitespace segmentation assumption."""
    tokens: list[str] = []
    for run in re.findall(r"[\u3400-\u9fff]+|[a-zA-Z0-9]+", text.lower()):
        if re.fullmatch(r"[\u3400-\u9fff]+", run):
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            tokens.append(run)
    return [token for token in tokens if token not in STOP_TERMS]


def query_terms(text: str, limit: int = 64) -> list[str]:
    # Query strings, rather than retrieved text, are the only FTS input.
    return list(dict.fromkeys(lexical_tokens(text)))[:limit]


def lexical_coverage(query: str, text: str) -> float:
    terms = set(query_terms(query))
    return len(terms & set(lexical_tokens(text))) / max(len(terms), 1)


def character_f1(prediction: str, reference: str) -> float:
    def chars(value: str) -> Counter:
        return Counter(
            re.findall(r"[\u3400-\u9fffa-z0-9]", unicodedata.normalize("NFKC", value.lower()))
        )

    predicted, gold = chars(prediction), chars(reference)
    overlap = sum((predicted & gold).values())
    if not predicted or not gold:
        return float(predicted == gold)
    precision, recall = overlap / sum(predicted.values()), overlap / sum(gold.values())
    return 2 * precision * recall / (precision + recall) if overlap else 0.0
