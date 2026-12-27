"""Iteration 3: paired comparison on the exact iteration-2 cMedQA2 test questions.

The candidate set, label-blind tie breaking and seed are unchanged. Adapted
from evaluate.py and 知医/scripts/cmedqa.py. No QA texts are written to reports.
"""
import json
import random
import sqlite3
from collections import defaultdict
from contextlib import closing

import numpy as np

from corpus import Index, RESULTS, download, normalized, rows, terms, write_json
from disease.engine import Encoder, grams
from disease.ranking import fuse


def ranking():
    download()
    groups = defaultdict(dict)
    for item in rows("test"):
        groups[item["question_id"]][item["ans_id"]] = int(item["label"])
    keys = random.Random(2026).sample(sorted(groups), 100)
    old = json.loads((RESULTS / "cmedqa-expanded.json").read_text("utf-8"))
    if old["question_ids"] != keys:
        raise ValueError("旧版评测题号不一致，停止比较")
    used = {a for q in keys for a in groups[q]}
    questions = {r["question_id"]: r["content"] for r in rows("questions") if r["question_id"] in keys}
    answers = {r["ans_id"]: r["content"] for r in rows("answers") if r["ans_id"] in used}
    ids = sorted(used, key=lambda a: (len(answers[a]), int(a)))
    encoder = Encoder(threads=5)
    vectors = {}
    for start in range(0, len(ids), 48):
        batch = ids[start:start + 48]
        vectors.update(zip(batch, encoder.encode([answers[a] for a in batch])))
        if start % 1200 == 0:
            print(start, "/", len(ids), flush=True)
    idf = Index().idf
    ranks = defaultdict(list)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE lex USING fts5(body)")
        db.executemany("INSERT INTO lex(rowid,body) VALUES(?,?)",
                       ((int(a)+1, " ".join(grams(answers[a]))) for a in ids))
        for key in keys:
            pool = groups[key]
            ordered = sorted(pool, key=int)
            q = questions[key]
            expr = " OR ".join(f'"{w}"' for w in dict.fromkeys(grams(q)[:100]))
            scores = dict(db.execute("SELECT rowid,-bm25(lex) FROM lex WHERE lex MATCH ?", (expr,))) if expr else {}
            sparse = np.array([scores.get(int(a)+1, 0) for a in ordered])
            dense = np.stack([vectors[a] for a in ordered]) @ encoder.query(q)
            query = normalized(terms(q), idf)
            tfidf = []
            for a in ordered:
                doc = normalized(terms(answers[a]), idf)
                tfidf.append(sum(v*doc.get(k, 0) for k, v in query.items()))
            for name, score in (("tfidf", np.array(tfidf)), ("bm25", sparse),
                                ("bge", dense), ("hybrid", fuse(sparse, dense))):
                order = np.argsort(-score, kind="stable")
                ranks[name].append(next(i for i, pos in enumerate(order, 1) if pool[ordered[pos]] == 1))
    if old["first_positive_ranks"]["tfidf_1_2gram"] != ranks["tfidf"]:
        raise ValueError("旧版 TF-IDF 排名复现失败，请确认向量库版本")
    metrics = {}
    for name, positions in ranks.items():
        r = np.array(positions)
        metrics[name] = {"mrr": float(np.mean(1/r)),
                         "hit_at_k": {str(k): float(np.mean(r <= k)) for k in range(1, 11)}}
    result = dict(seed=2026, question_ids=keys, candidates=sum(len(groups[q]) for q in keys),
                  unique_answers=len(used), first_positive_ranks=ranks, metrics=metrics)
    print(metrics)
    write_json(RESULTS / "v3-ranking.json", result)


if __name__ == "__main__":
    ranking()
