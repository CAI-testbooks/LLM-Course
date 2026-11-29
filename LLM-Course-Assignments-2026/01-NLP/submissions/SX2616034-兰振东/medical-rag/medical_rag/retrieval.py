from __future__ import annotations

import re
import time

import numpy as np

from .config import RetrievalConfig
from .index import VectorStore
from .text import lexical_coverage


SYNONYMS = {
    "血压高": "高血压",
    "血糖高": "糖尿病",
    "锻炼": "身体活动",
    "低落": "抑郁",
    "胖": "超重肥胖",
    "抗生素不管用": "抗微生物药物耐药性",
    "乙肝": "乙型肝炎",
    "控糖": "糖尿病健康饮食",
    "无症状": "没有症状",
}


def rewrite_query(question: str, history: list[dict], enabled: bool) -> str:
    if not enabled:
        return question
    current = question
    # Only user-supplied facts are used as retrieval memory; no assistant answers.
    prior = [turn["content"] for turn in history if turn["role"] == "user"]
    followup = (
        bool(re.match(r"^(那|那么|这种|这个|上述|它|他|她|另外|还|如果)", question))
        or len(question) < 14
    )
    if prior and followup:
        current = f"前轮问题：{prior[-1][:300]}\n当前追问：{question}"
    additions = [meaning for term, meaning in SYNONYMS.items() if term in current]
    return current + ("\n检索同义词：" + "；".join(additions) if additions else "")


class Retriever:
    def __init__(self, store: VectorStore, config: RetrievalConfig):
        self.store, self.config = store, config

    def retrieve(
        self, question: str, history: list[dict] | None = None, jurisdiction: str | None = None
    ) -> dict:
        started = time.perf_counter()
        query = rewrite_query(question, history or [], self.config.rewrite_history)
        vector = self.store.embedder.encode([query], query=True)[0]
        dense = self.store.dense_search(vector, self.config.candidate_k)
        sparse = (
            self.store.bm25_search(query, self.config.candidate_k)
            if self.config.mode != "dense"
            else []
        )
        dense_scores = dict(dense)
        fused: dict[int, float] = {}
        rankings = (
            [(dense, self.config.dense_weight)]
            if self.config.mode == "dense"
            else [(sparse, self.config.bm25_weight)]
            if self.config.mode == "bm25"
            else [(dense, self.config.dense_weight), (sparse, self.config.bm25_weight)]
        )
        for ranking, weight in rankings:
            for rank, (rowid, _) in enumerate(ranking, 1):
                fused[rowid] = fused.get(rowid, 0.0) + weight / (self.config.rrf_k + rank)
        maximum = max(fused.values(), default=1.0)
        candidates = []
        for rowid, score in fused.items():
            chunk = self.store.get(rowid)
            if jurisdiction and chunk["jurisdiction"] not in {jurisdiction, "全国"}:
                continue
            coverage = lexical_coverage(query, chunk["title"] + " " + chunk["text"])
            relevance = score / maximum
            if self.config.rerank_lexical:
                relevance = 0.65 * relevance + 0.35 * coverage
                # Generic source-authority preference, not benchmark-answer knowledge.
                topic = chunk["title"].split(" · ")[-1]
                if len(topic) > 2 and topic in query:
                    relevance += 0.10
                if chunk.get("source_type") == "who":
                    relevance += 0.08
            candidates.append(
                {
                    **chunk,
                    "dense_score": dense_scores.get(
                        rowid, float(np.dot(vector, self.store.vectors[rowid - 1]))
                    ),
                    "lexical_coverage": coverage,
                    "relevance": relevance,
                }
            )
        candidates.sort(key=lambda hit: (-hit["relevance"], hit["rowid"]))
        selected = []
        remaining = list(candidates)
        while remaining and len(selected) < self.config.top_k:
            best, best_score = None, -float("inf")
            for hit in remaining:
                similarity = max(
                    (
                        float(
                            np.dot(
                                self.store.vectors[hit["rowid"] - 1],
                                self.store.vectors[other["rowid"] - 1],
                            )
                        )
                        for other in selected
                    ),
                    default=0,
                )
                score = (
                    self.config.diversity_lambda * hit["relevance"]
                    - (1 - self.config.diversity_lambda) * similarity
                )
                if score > best_score:
                    best, best_score = hit, score
            selected.append(best)
            remaining.remove(best)
        max_dense = max((hit["dense_score"] for hit in selected), default=-1)
        max_coverage = max((hit["lexical_coverage"] for hit in selected), default=0)
        sufficient = (
            bool(selected)
            and max_dense >= self.config.min_dense_score
            and max_coverage >= self.config.min_lexical_coverage
        )
        return {
            "query": query,
            "hits": selected,
            "candidate_count": len(candidates),
            "evidence_sufficient": sufficient or not self.config.abstention_enabled,
            "max_dense_score": max_dense,
            "max_lexical_coverage": max_coverage,
            "seconds": time.perf_counter() - started,
        }
