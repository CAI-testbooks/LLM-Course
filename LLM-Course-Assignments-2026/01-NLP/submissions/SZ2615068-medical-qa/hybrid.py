"""WorkBuddy's BM25 / character n-gram retrieval and paragraph locator, adapted for both corpora."""
import json
import math
import re
from collections import Counter
from functools import lru_cache

from corpus import ROOT, facts


STOP = set("什么 怎么 怎样 如何 为何 是否 能否 可以 需要 哪些 哪个 请问 关于 一下 我们 我的 以及 还有 这个 那个 进行 提供 说明 介绍 方面 时候 其中 对应 应该 请说 告诉 帮我".split())


def grams(text):
    tokens = Counter()
    for group in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower()):
        if group.isascii():
            tokens[group] += 1
            continue
        for length in (2, 3, 4):
            for pos in range(len(group) - length + 1):
                gram = group[pos:pos + length]
                if not any(gram[i:i+2] in STOP for i in range(length - 1)):
                    tokens[gram] += 1
    return tokens


class PassageSearch:
    def __init__(self, texts):
        self.rows = {key: grams(text) for key, text in texts.items()}
        df = Counter(term for row in self.rows.values() for term in row)
        self.idf = {t: math.log1p((len(texts) - n + .5) / (n + .5)) for t, n in df.items()}
        self.lengths = {key: sum(row.values()) for key, row in self.rows.items()}
        self.mean_length = sum(self.lengths.values()) / len(texts)

    def search(self, query):
        tokens = grams(query)
        pairs = {t for t in tokens if len(t) == 2 or t.isascii()}
        hits = []
        for key, row in self.rows.items():
            common = tokens.keys() & row.keys()
            matched = len(pairs & common)
            coverage = matched / max(1, len(pairs))
            length_ratio = self.lengths[key] / self.mean_length
            score = sum(self.idf[t] * max(1, len(t)-1) * row[t] * 2.5 /
                        (row[t] + 1.5 * (.25 + .75 * length_ratio)) for t in sorted(common))
            if matched:
                hits.append((key, score, coverage, matched))
        return sorted(hits, key=lambda h: (-h[1], -h[2], h[0]))


@lru_cache(maxsize=1)
def guide_search():
    return PassageSearch({f["id"]: " ".join([f["title"], f["ask"], f["answer"], f["detail"], *f["terms"]]) for f in facts()})


@lru_cache(maxsize=1)
def service_sources():
    data = json.loads((ROOT / "service_corpus.json").read_text(encoding="utf-8"))
    sources = {}
    for doc in data["docs"]:
        lines = [doc["title"]]
        entries = []
        for si, section in enumerate(doc["sections"], 1):
            lines.append(section["title"])
            for pi, paragraph in enumerate(section["paragraphs"], 1):
                key = f"{doc['id']}-S{si:02d}-P{pi:02d}"
                entries.append((key, len(lines), section["title"], paragraph))
                lines.append(paragraph)
        full = "\n".join(lines)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line) + 1)
        for key, line, section, paragraph in entries:
            start = offsets[line]
            sources[key] = dict(id=key, document=doc["title"], section=section,
                                quote=paragraph, answer=paragraph, source=doc["source"],
                                full=full, line=line+1, start=start, end=start+len(paragraph))
    return sources


@lru_cache(maxsize=1)
def service_search():
    return PassageSearch({k: r["section"]+" "+r["quote"] for k, r in service_sources().items()})
