"""Build a local, deduplicated, full-training-split question index. No text is published."""
import hashlib
import json
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing

from corpus import CACHE, RESULTS, clean, download, rows, write_json
from download_library import FOLDER, HUATUO, download_qa

QA_DB = CACHE / "questions.sqlite"
DATASETS = ("cmedqa2", "graph", "encyclopedia")


def flatten(value):
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return " ".join(filter(None, (flatten(item) for item in value)))
    return ""


def prompts(source, split):
    with (FOLDER / f"{source}-{split}.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            entry = json.loads(line)
            yield flatten(entry["questions"]), flatten(entry["answers"])


def normalized_question(value):
    return "".join(re.findall(r"[a-z0-9\u3400-\u9fff]+", value.lower()))


def cmed_data():
    questions = {r["question_id"]: clean(r["content"]) for r in rows("questions")}
    targets = {}
    for row in rows("train"):
        targets.setdefault(row["question_id"], row["pos_ans_id"])
    for row in rows("answers"):
        qid = row["question_id"]
        if targets.get(qid) == row["ans_id"]:
            yield questions[qid], clean(row["content"])


def withheld():
    test = {r["question_id"] for r in rows("test")}
    omitted = {normalized_question(clean(r["content"])) for r in rows("questions") if r["question_id"] in test}
    for name in HUATUO:
        for split in ("validation", "test"):
            omitted.update(normalized_question(q) for q, _ in prompts(name, split))
    return omitted


def build():
    download()
    download_qa()
    blocked = withheld()
    temp = CACHE / f"questions-{os.getpid()}.tmp"
    stats = {}
    with closing(sqlite3.connect(temp)) as db:
        # The temporary database has no readers until it is checked and atomically renamed.
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-40960;
            CREATE TABLE qa(id INTEGER PRIMARY KEY, source TEXT, prompt TEXT, answer TEXT);
            CREATE TABLE seen(digest BLOB PRIMARY KEY) WITHOUT ROWID;
        """)
        for name in DATASETS:
            data = cmed_data() if name == "cmedqa2" else prompts(name, "train")
            counts = Counter()
            for title, answer in data:
                counts["read"] += 1
                key = normalized_question(title)
                if (len(key) < 5 or len(answer) < 5 or not re.search("[一-鿿]", key)
                        or len(title) > 1500 or len(answer) > 12000):
                    counts["invalid_length_or_language"] += 1
                    continue
                if key in blocked:
                    counts["held_out"] += 1
                    continue
                digest = hashlib.sha256(key.encode()).digest()
                if not db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest,)).rowcount:
                    counts["duplicate"] += 1
                    continue
                db.execute("INSERT INTO qa(source,prompt,answer) VALUES (?,?,?)", (name, title, answer))
                counts["indexed"] += 1
                if counts["indexed"] % 100000 == 0:
                    print(name, counts["indexed"], flush=True)
            db.commit()
            stats[name] = dict(counts)
            print(name, stats[name], flush=True)
        db.executescript("""
            DROP TABLE seen;
            CREATE VIRTUAL TABLE prompt_fts USING fts5(
              prompt,content='qa',content_rowid='id',tokenize='trigram',detail=none);
            INSERT INTO prompt_fts(prompt_fts) VALUES ('rebuild');
            INSERT INTO prompt_fts(prompt_fts,rank) VALUES ('integrity-check',1);
        """)
        total = db.execute("SELECT count(*) FROM qa").fetchone()[0]
        assert total == sum(item["indexed"] for item in stats.values())
        assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        db.commit()
    temp.replace(QA_DB)
    result = dict(datasets=stats, total=total, excluded_unique_questions=len(blocked),
                  database_bytes=QA_DB.stat().st_size, index="SQLite FTS5 trigram on normalized-source prompts",
                  huatuo_revisions={k: v[1] for k,v in HUATUO.items()})
    write_json(RESULTS/"questions.json", result)
    print(total, "distinct questions", flush=True)


def similar_questions(query, limit=4):
    """Return only internal question matches, never community answers or patient text to clients."""
    if not QA_DB.exists():
        return []
    pieces = re.findall(r"[a-z0-9\u3400-\u9fff]+", query.lower())
    triples = list(dict.fromkeys(part[i:i+3] for part in pieces for i in range(len(part)-2)))
    if not triples:
        return []
    expression = " OR ".join(f'"{term}"' for term in triples[:15])
    with closing(sqlite3.connect(QA_DB.as_uri()+"?mode=ro", uri=True)) as db:
        return db.execute("""
            SELECT qa.source, qa.prompt FROM
            (SELECT rowid FROM prompt_fts WHERE prompt_fts MATCH ? ORDER BY rank LIMIT ?) AS chosen
            JOIN qa ON qa.id=chosen.rowid
        """, (expression,limit)).fetchall()


if __name__ == "__main__":
    build()
