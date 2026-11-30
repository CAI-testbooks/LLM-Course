from __future__ import annotations

from collections import defaultdict

import numpy as np

from .config import RetrievalConfig
from .index import VectorStore
from .retrieval import rewrite_query
from .text import lexical_coverage


class CandidateBenchmark:
    """cMedQA2 answer selection within each question's original candidate pool."""

    def __init__(self, store: VectorStore):
        self.store = store
        self.doc_rows = defaultdict(list)
        self.payloads = {}
        for row in store.db.execute("SELECT rowid, document_id, payload FROM chunks"):
            self.doc_rows[row["document_id"]].append(row["rowid"])
        self.cache = {}

    def features(self, item: dict, rewrite: bool) -> dict:
        cache_key = item["id"], rewrite
        if cache_key in self.cache:
            return self.cache[cache_key]
        query = rewrite_query(item["question"], [], rewrite)
        qvector = self.store.embedder.encode([query], query=True)[0]
        candidates = [f"cmed-answer-{aid}" for aid in item["candidate_answer_ids"]]
        missing = [doc for doc in candidates if not self.doc_rows[doc]]
        if missing:
            raise ValueError(f"Benchmark candidate documents absent from index: {missing[:3]}")
        sparse_by_row = dict(self.store.bm25_search(query, self.store.metadata["chunk_count"]))
        dense, sparse, coverage = {}, {}, {}
        for doc in candidates:
            rowids = self.doc_rows[doc]
            dense[doc] = max(
                float(np.dot(qvector, self.store.vectors[rowid - 1])) for rowid in rowids
            )
            sparse[doc] = max(sparse_by_row.get(rowid, 0.0) for rowid in rowids)
            texts = []
            for rowid in rowids:
                if rowid not in self.payloads:
                    self.payloads[rowid] = self.store.get(rowid)
                texts.append(self.payloads[rowid]["text"])
            coverage[doc] = lexical_coverage(query, " ".join(texts))
        result = {"dense": dense, "sparse": sparse, "coverage": coverage, "query": query}
        self.cache[cache_key] = result
        return result

    def rank(self, item: dict, config: RetrievalConfig) -> list[str]:
        features = self.features(item, config.rewrite_history)
        dense_order = sorted(
            features["dense"], key=lambda doc: (-features["dense"][doc], int(doc.split("-")[-1]))
        )
        sparse_order = sorted(
            (doc for doc in features["sparse"] if features["sparse"][doc] > 0),
            key=lambda doc: (-features["sparse"][doc], int(doc.split("-")[-1])),
        )
        if config.mode == "dense":
            return dense_order
        if config.mode == "bm25":
            return sparse_order + [doc for doc in dense_order if doc not in sparse_order]
        scores = {doc: 0.0 for doc in dense_order}
        for ordering, weight in [
            (dense_order, config.dense_weight),
            (sparse_order, config.bm25_weight),
        ]:
            for rank, doc in enumerate(ordering, 1):
                scores[doc] += weight / (config.rrf_k + rank)
        if config.rerank_lexical:
            maximum = max(scores.values())
            scores = {
                doc: 0.65 * score / maximum + 0.35 * features["coverage"][doc]
                for doc, score in scores.items()
            }
        return sorted(scores, key=lambda doc: (-scores[doc], int(doc.split("-")[-1])))

    def evaluate(self, items: list[dict], config: RetrievalConfig) -> tuple[dict, list[dict]]:
        rows = []
        for item in items:
            ranking = self.rank(item, config)
            gold = set(item["gold_document_ids"])
            first_relevant = next((i for i, doc in enumerate(ranking, 1) if doc in gold), None)
            rows.append(
                {
                    "id": item["id"],
                    "question_id": item["question_id"],
                    "candidate_count": len(ranking),
                    "gold_document_ids": sorted(gold),
                    "top_documents": ranking[:20],
                    "first_relevant_rank": first_relevant,
                    **{
                        f"hit_at_{k}": float(bool(gold & set(ranking[:k])))
                        for k in [1, 3, 5, 10, 20]
                    },
                    **{
                        f"recall_at_{k}": len(gold & set(ranking[:k])) / len(gold)
                        for k in [1, 3, 5, 10, 20]
                    },
                    "reciprocal_rank": 1 / first_relevant if first_relevant else 0.0,
                }
            )
        metrics = {
            "n": len(rows),
            "task": "cMedQA2 official-split sampled candidate answer selection",
            "accuracy_at_1": sum(row["hit_at_1"] for row in rows) / len(rows),
            "mrr": sum(row["reciprocal_rank"] for row in rows) / len(rows),
            **{
                f"hit_at_{k}": sum(row[f"hit_at_{k}"] for row in rows) / len(rows)
                for k in [1, 3, 5, 10, 20]
            },
            **{
                f"recall_at_{k}": sum(row[f"recall_at_{k}"] for row in rows) / len(rows)
                for k in [1, 3, 5, 10, 20]
            },
        }
        return metrics, rows
