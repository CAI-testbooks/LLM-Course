"""Offline cMedQA2 weight sweep. Only train-derived candidate sets select the weight."""
from collections import defaultdict
from contextlib import closing
import random
import sqlite3

import numpy as np

from corpus import RESULTS, download, rows, write_json
from disease.engine import Encoder, grams
from disease.ranking import fuse

SEED = 2026
WEIGHTS = [i/10 for i in range(11)]


def pools():
    test = defaultdict(dict)
    for row in rows("test"):
        test[row["question_id"]][row["ans_id"]] = int(row["label"])
    fixed = random.Random(SEED).sample(sorted(test), 100)
    used = {a for q in fixed for a in test[q]}
    # Avoid reusing any evaluation question or evaluated candidate. Construct
    # train-only 100-way pools; sampled distractors may contain false negatives.
    pos, neg = defaultdict(set), defaultdict(set)
    for r in rows("train"):
        q = r["question_id"]
        if q not in test:
            pos[q].add(r["pos_ans_id"])
            neg[q].add(r["neg_ans_id"])
    available = sorted(q for q in pos if len(pos[q])==1 and not (pos[q] & used))
    rng = random.Random(SEED)
    ids = sorted(set().union(*pos.values()) - used)
    dev = {}
    for q in rng.sample(available, 200):
        candidates = {a:1 for a in pos[q]}
        for a in sorted(neg[q] - used - pos[q])[:99]:
            candidates[a] = 0
        while len(candidates)<100:
            candidates.setdefault(rng.choice(ids),0)
        dev[q] = candidates
    return dev, {q:test[q] for q in fixed}


def normalize(scores):
    return (scores-scores.min()) / max(float(np.ptp(scores)),1e-8)


def run(groups, encoder, questions, answers, weights):
    ids = sorted({a for pool in groups.values() for a in pool},key=lambda a:(len(answers[a]),int(a)))
    vectors = {}
    for offset in range(0,len(ids),48):
        batch = ids[offset:offset+48]
        vectors.update(zip(batch, encoder.encode([answers[a] for a in batch])))
        if offset % 1200 == 0:
            print("encoded",offset,"/",len(ids),flush=True)
    ranks = {w:[] for w in weights}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE lex USING fts5(body)")
        db.executemany("INSERT INTO lex(rowid,body) VALUES(?,?)",
                       ((int(a)+1," ".join(grams(answers[a]))) for a in ids))
        for qid, pool in groups.items():
            q = questions[qid]
            order = sorted(pool,key=int)
            expr = " OR ".join(f'"{w}"' for w in dict.fromkeys(grams(q)[:100]))
            table = dict(db.execute("SELECT rowid,-bm25(lex) FROM lex WHERE lex MATCH ?",(expr,))) if expr else {}
            bm = np.array([table.get(int(a)+1,0.) for a in order])
            bge = np.stack([vectors[a] for a in order]) @ encoder.query(q)
            sparse,dense = normalize(bm), normalize(bge)
            for w in weights:
                values = fuse(bm,bge) if w == .4 else w*sparse+(1-w)*dense
                ranked = np.argsort(-values,kind="stable")
                ranks[w].append(next(i for i,j in enumerate(ranked,1) if pool[order[j]]))
    return ranks


def summary(values):
    numbers = np.array(values)
    return dict(hit1=float(np.mean(numbers<=1)),hit5=float(np.mean(numbers<=5)),mrr=float(np.mean(1/numbers)))


def main():
    download()
    dev,test = pools()
    both = {**dev,**test}
    wanted = {a for pool in both.values() for a in pool}
    questions = {r["question_id"]:r["content"] for r in rows("questions") if r["question_id"] in both}
    answers = {r["ans_id"]:r["content"] for r in rows("answers") if r["ans_id"] in wanted}
    encoder = Encoder(threads=5)
    results = run(dev,encoder,questions,answers,WEIGHTS)
    scores = {w:summary(ranks) for w,ranks in results.items()}
    selected = max(WEIGHTS,key=lambda w:(scores[w]["hit1"],scores[w]["mrr"],-w))
    print("dev",selected,scores[selected],flush=True)
    tests = run(test,encoder,questions,answers,sorted({0.,.4,1.,selected}))
    output = dict(seed=SEED,dev_question_ids=list(dev),test_question_ids=list(test),
                  dev_metrics=scores,selected_bm25_weight=selected,
                  test_metrics={w:summary(ranks) for w,ranks in tests.items()},ranks=tests)
    (RESULTS/"v5").mkdir(exist_ok=True)
    write_json(RESULTS/"v5"/"ranking.json",output)
    print(output["test_metrics"])


if __name__ == "__main__":
    main()
