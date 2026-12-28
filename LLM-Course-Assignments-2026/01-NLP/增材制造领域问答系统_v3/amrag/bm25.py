"""轻量 BM25 词法检索，用于与向量检索做 RRF 融合。

为什么需要它：
向量检索对"语义泛化"的片段容易误召回——"SLA 光固化"和"多材料光固化"在
向量空间里很近，于是讲多材料、陶瓷、金属的综述会挤掉讲翘曲的段落。
而"翘曲""孔隙""残余应力"这类术语的词面匹配非常稳定，BM25 恰好补这一块。

为什么不引入 jieba：
中文按 2-gram 切分的召回足够，高频无意义组合由 IDF 自动压掉；
少一个依赖，也少一处换词表就能影响全库的隐性风险。
"""

import math
import re
from collections import Counter, defaultdict

import numpy as np

# 英文/数字/型号：fdm、pa12、0.05、tp-a
_ASCII_RE = re.compile(r"[a-z0-9][a-z0-9\.\+\-_]*")
# 连续汉字串，之后切成 2-gram
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")

_K1 = 1.5
_B = 0.75


def tokenize(text):
    """中文 2-gram + 英文词。单字中文（如"金""铝"）保留为独立 token。"""
    low = (text or "").lower()
    tokens = _ASCII_RE.findall(low)
    for seq in _CJK_RE.findall(low):
        if len(seq) == 1:
            tokens.append(seq)
        else:
            tokens.extend(seq[i:i + 2] for i in range(len(seq) - 1))
    return tokens


class BM25:
    """倒排索引 + 向量化打分。

    postings 用 numpy 数组存放，全部 postings 加起来约 5 MB（1200 段规模），
    比逐文档保存 Counter 省一个数量级。
    """

    def __init__(self, docs, k1=_K1, b=_B):
        self.n = len(docs)
        self.k1 = k1
        self.b = b

        postings = defaultdict(lambda: ([], []))
        lengths = []
        for i, doc in enumerate(docs):
            counts = Counter(tokenize(doc))
            lengths.append(sum(counts.values()))
            for token, freq in counts.items():
                postings[token][0].append(i)
                postings[token][1].append(freq)

        self.postings = {
            token: (np.asarray(ids, dtype=np.int32), np.asarray(freqs, dtype=np.float32))
            for token, (ids, freqs) in postings.items()
        }
        self.lengths = np.asarray(lengths, dtype=np.float32)
        self.avgdl = float(self.lengths.mean()) if self.n else 0.0
        # 长度归一化因子，查询时按 doc_id 直接索引
        self.denom = k1 * (1 - b + b * (self.lengths / (self.avgdl or 1.0)))

    def score(self, query):
        """返回 (scores, hit_counts)。

        hit_counts 是该文档命中的不同查询词数量，用来判断"词面证据"强弱，
        供检索层对词面强命中的片段豁免向量距离阈值。
        """
        scores = np.zeros(self.n, dtype=np.float32)
        hits = np.zeros(self.n, dtype=np.float32)
        if not self.n:
            return scores, hits

        seen = set()
        for token in tokenize(query):
            if token in seen:
                continue
            seen.add(token)
            post = self.postings.get(token)
            if post is None:
                continue
            ids, freqs = post
            df = len(ids)
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            scores[ids] += idf * freqs * (self.k1 + 1) / (freqs + self.denom[ids])
            hits[ids] += 1
        return scores, hits
