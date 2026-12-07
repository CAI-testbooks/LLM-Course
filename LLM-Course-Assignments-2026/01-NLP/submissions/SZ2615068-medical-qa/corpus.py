"""Prepare cMedQA2, train a sparse TF-IDF encoder and persist exact cosine search in SQLite."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results"
DATABASE = CACHE / "medical.sqlite"
FILES = {
    "questions": ("question", "df4738599e20deed824757c40f78c5a3b752b262d2c730de72d69449d95daa89"),
    "answers": ("answer", "5fd8ba9f049e419929ff3526e7b6902aaa2caba43cf207ea086b1d7755394485"),
    "train": ("train_candidates", "e3219cfcd5fe0e84e926e815c2029e494ef776520ef32b09f2a24dc3cbac9ab1"),
    "test": ("test_candidates", "d358f5d6b5711a39942e3798f45b5a66887393d1858e88aa1953925e0b630c07"),
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def download():
    CACHE.mkdir(exist_ok=True)
    for key, (filename, digest) in FILES.items():
        path = CACHE / (key + ".zip")
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        url = f"https://raw.githubusercontent.com/zhangsheng93/cMedQA2/master/{filename}.zip"
        part = path.with_suffix(".part")
        with urlopen(url, timeout=180) as response, part.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        if hashlib.sha256(part.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{filename}: archive checksum mismatch")
        part.replace(path)


def rows(key):
    with zipfile.ZipFile(CACHE / (key + ".zip")) as z:
        with z.open(z.namelist()[0]) as stream:
            yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))


def clean(value):
    text = unicodedata.normalize("NFKC", re.sub("<[^<>]{1,300}>", "", value))
    text = re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+\.\w+|(?<!\d)1[3-9]\d{9}(?!\d)", "〔已省略〕", text)
    return " ".join(text.split())


def terms(text):
    tokens = Counter()
    for word in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower()):
        tokens.update(word)
        tokens.update(word[i:i+2] for i in range(len(word)-1))
    return tokens


def facts():
    text = (ROOT / "evidence.js").read_text(encoding="utf-8")
    return json.loads(text.split("const evidence = ", 1)[1].strip().removesuffix(";"))


def normalized(counts, idf):
    weighted = {k:(1+math.log(v))*idf[k] for k,v in counts.items() if k in idf}
    norm = math.sqrt(sum(x*x for x in weighted.values())) or 1
    return {k:v/norm for k,v in weighted.items()}


def fit(limit):
    if limit < 5000:
        raise ValueError("至少需要 5000 个不同问题")
    download()
    questions = {r["question_id"]:clean(r["content"]) for r in rows("questions")}
    # One positive answer per official training question. Never treat negatives as gold.
    positives = {}
    for row in rows("train"):
        positives.setdefault(row["question_id"], row["pos_ans_id"])
    held_out = {row["question_id"] for row in rows("test")}
    held_text = {questions[q] for q in held_out}
    answer_ids = set(positives.values())
    answers = {r["ans_id"]:(r["question_id"],clean(r["content"])) for r in rows("answers") if r["ans_id"] in answer_ids}
    topic = re.compile("血压|降压|低盐|控盐|血管|慢病|心脏|冠心病")
    order = sorted(positives, key=lambda q: (not bool(topic.search(questions[q])),int(q)))
    docs, seen = [], set()
    relevant = 0
    for qid in order:
        question = questions[qid]
        owner, answer = answers.get(positives[qid], ("",""))
        if qid in held_out or question in held_text or owner != qid or len(question)<5 or len(answer)<5 or question in seen:
            continue
        seen.add(question)
        relevant += bool(topic.search(question))
        for start in range(0,len(answer),288):
            piece = answer[start:start+320]
            docs.append((f"qa-{qid}-{start}", "qa", question, piece, question+" "+piece))
            if start+320 >= len(answer):
                break
        if len(seen) == limit:
            break
    if len(seen) != limit:
        raise ValueError("去重后可用语料不足")
    for f in facts():
        docs.append((f["id"],"guide",f["title"],f["answer"]," ".join([f["title"],*f["terms"],f["answer"]])))
    token_rows = [terms(d[-1]) for d in docs]
    df = Counter()
    for counts in token_rows:
        df.update(counts.keys())
    idf = {t:math.log((1+len(docs))/(1+n))+1 for t,n in df.items()}
    # Build off to the side so a failed or partial run cannot invalidate a working DB.
    pending = CACHE / f"index-{os.getpid()}.tmp"
    db = sqlite3.connect(pending)
    try:
        db.executescript("""
        CREATE TABLE doc(idx INTEGER PRIMARY KEY, id TEXT UNIQUE, kind TEXT, title TEXT, body TEXT);
        CREATE TABLE idf(term TEXT PRIMARY KEY, weight REAL);
        CREATE TABLE posting(term TEXT, idx INTEGER, weight REAL);
        """)
        db.executemany("INSERT INTO idf VALUES (?,?)",idf.items())
        for idx,(d,counts) in enumerate(zip(docs,token_rows)):
            db.execute("INSERT INTO doc VALUES (?,?,?,?,?)",(idx,*d[:4]))
            db.executemany("INSERT INTO posting VALUES (?,?,?)",((t,idx,v) for t,v in normalized(counts,idf).items()))
        db.execute("CREATE INDEX search_posting ON posting(term)")
        db.commit()
    finally:
        db.close()
    pending.replace(DATABASE)
    stats = dict(source="cMedQA2",official_training_questions=len(positives),official_test_questions=len(held_out),
                 unique_training_qa=len(seen),topic_keyword_matches=relevant,qa_chunks=len(docs)-len(facts()),
                 guide_chunks=len(facts()),vocabulary=len(idf),chunk_chars=320,overlap_chars=32,
                 test_id_overlap=len(set(positives).intersection(held_out)),database_bytes=DATABASE.stat().st_size)
    write_json(RESULTS/"corpus.json",stats)
    print(json.dumps(stats,ensure_ascii=False))


class Index:
    def __init__(self):
        if not DATABASE.is_file():
            raise RuntimeError("向量库尚未建立，请运行 python corpus.py")
        with sqlite3.connect(DATABASE) as db:
            self.idf = dict(db.execute("SELECT term,weight FROM idf"))

    def search(self, text, kind, k=3):
        vector = normalized(terms(text), self.idf)
        if not vector:
            return []
        with sqlite3.connect(DATABASE) as db:
            db.execute("CREATE TEMP TABLE query(term TEXT PRIMARY KEY, weight REAL)")
            db.executemany("INSERT INTO query VALUES (?,?)",vector.items())
            return db.execute("""SELECT d.id,d.title,SUM(q.weight*p.weight) AS cosine FROM query q
                CROSS JOIN posting p ON q.term=p.term JOIN doc d ON d.idx=p.idx
                WHERE d.kind=? GROUP BY d.idx ORDER BY cosine DESC,d.id LIMIT ?""",(kind,k)).fetchall()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit",type=int,default=6000)
    fit(parser.parse_args().limit)
