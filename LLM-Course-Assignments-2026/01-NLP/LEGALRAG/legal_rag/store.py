import json
import os
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from .text import (ARTICLE_RE, CONTINUATION, SELF_TITLES, article_number, grams,
                   normalize, preceding_title, short_title, title_index)

UPSTREAM = "https://github.com/lttxzmj/chinese-law-dataset"
OFFICIAL_PORTAL = "https://flk.npc.gov.cn/"
SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE laws (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, category TEXT NOT NULL,
    authority TEXT NOT NULL, promulgated TEXT NOT NULL, effective TEXT NOT NULL,
    official_id TEXT NOT NULL, source_url TEXT NOT NULL
);
CREATE TABLE aliases (name TEXT NOT NULL, law_id TEXT NOT NULL REFERENCES laws,
    PRIMARY KEY (name, law_id));
CREATE TABLE articles (
    id TEXT PRIMARY KEY, law_id TEXT NOT NULL REFERENCES laws,
    number TEXT NOT NULL, display_number TEXT NOT NULL, section TEXT NOT NULL,
    body TEXT NOT NULL
);
CREATE INDEX article_law_number ON articles(law_id, number);
CREATE VIRTUAL TABLE article_search USING fts5(heading, body, content='');
CREATE TABLE citations (source_id TEXT NOT NULL REFERENCES articles,
    target_id TEXT NOT NULL REFERENCES articles, evidence TEXT NOT NULL,
    PRIMARY KEY (source_id, target_id));
CREATE INDEX citations_incoming ON citations(target_id);
"""

ARTICLE_COLUMNS = """
    a.id, a.law_id, a.display_number, a.section, a.body,
    l.title, l.category, l.authority, l.promulgated, l.effective,
    l.official_id, l.source_url
"""


def dataset_commit(dataset):
    if not (dataset / ".git").exists():
        return ""
    try:
        result = subprocess.run(
            ["git", "-C", str(dataset), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def build(dataset, database, minimum=3001):
    files = sorted(path for path in (dataset / "laws").glob("*.json") if path.name != "index.json")
    if not files:
        raise ValueError(f"未找到数据集的 laws/*.json：{dataset}")
    revision = dataset_commit(dataset)
    database.parent.mkdir(parents=True, exist_ok=True)
    # 在相同磁盘构建，校验完成后原子替换，失败时保留前一版索引。
    with tempfile.TemporaryDirectory(prefix=".build-", dir=database.parent) as temporary:
        staging = Path(temporary) / "index.sqlite3"
        with closing(sqlite3.connect(staging)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(SCHEMA)
            db.executemany("INSERT INTO metadata VALUES (?, ?)", [
                ("dataset", UPSTREAM), ("revision", revision),
            ])
            for path in files:
                law = json.loads(path.read_text(encoding="utf-8-sig"))
                if law["status"] == "effective":
                    insert_law(db, law, path.name, revision)
            count = db.execute("SELECT count(*) FROM articles").fetchone()[0]
            if count < minimum:
                raise ValueError(f"仅导入 {count} 条现行法条，至少需要 {minimum} 条")
            insert_citations(db)
            db.commit()
        os.replace(staging, database)


def insert_law(db, law, filename, revision):
    title = law["title"]
    law_id = law["id"]
    url = f"{UPSTREAM}/blob/{revision or 'master'}/laws/{quote(filename)}"
    db.execute("INSERT INTO laws VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
        law_id, title, law["category"], law.get("issuingAuthority") or "",
        law.get("promulgationDate") or "", law.get("effectiveDate") or "",
        law.get("officialId") or "", url,
    ))
    db.executemany("INSERT INTO aliases VALUES (?, ?)", [
        (name, law_id) for name in {normalize(title), normalize(short_title(title))}
    ])
    seen = set()
    for article in law["articles"]:
        body = article["text"].strip()
        display = article["displayNumber"]
        section = " / ".join(article.get("path") or [])
        # 同标题文件可能内嵌多个文书并重复条号，用正文辨别内容。
        number = article_number(display) if ARTICLE_RE.fullmatch(normalize(display)) else ""
        identity = (number or display, normalize(body))
        if not body or identity in seen:
            continue
        seen.add(identity)
        cursor = db.execute("INSERT INTO articles VALUES (?, ?, ?, ?, ?, ?)", (
            article["id"], law_id, number, display, section, body,
        ))
        db.execute("INSERT INTO article_search(rowid, heading, body) VALUES (?, ?, ?)", (
            cursor.lastrowid, " ".join(grams(f"{title} {section}")), " ".join(grams(body)),
        ))


def insert_citations(db):
    aliases = {}
    for name, law_id in db.execute("SELECT name, law_id FROM aliases"):
        aliases.setdefault(name, set()).add(law_id)
    names = title_index(aliases)
    by_number = {}
    for article_id, law_id, number in db.execute("SELECT id, law_id, number FROM articles WHERE number <> ''"):
        by_number.setdefault((law_id, number), []).append(article_id)

    max_title = max(map(len, aliases), default=0) + 6
    for article_id, law_id, body in db.execute("SELECT id, law_id, body FROM articles"):
        wording = normalize(body)
        previous_end = 0
        law_ids = set()
        mention_start = 0
        for match in ARTICLE_RE.finditer(wording):
            prefix_start = max(previous_end, match.start() - max_title)
            before = wording[prefix_start:match.start()].rstrip()
            title, quoted = preceding_title(before, names)
            self_title = next((name for name in SELF_TITLES if before.endswith(name)), "")
            if title:
                law_ids = aliases[title]
                mention_start = prefix_start + before.rfind("《" + title if quoted else title)
            elif self_title and not quoted:
                law_ids = {law_id}
                mention_start = prefix_start + before.rfind(self_title)
            elif quoted or not CONTINUATION.fullmatch(before):
                law_ids = set()
            previous_end = match.end()
            if len(law_ids) != 1:
                continue
            number = article_number(match.group())
            candidates = by_number.get((next(iter(law_ids)), number), [])
            if len(candidates) == 1 and candidates[0] != article_id:
                db.execute("INSERT OR IGNORE INTO citations VALUES (?, ?, ?)", (
                    article_id, candidates[0], wording[mention_start:match.end()],
                ))


def open_database(path):
    if not path.is_file():
        raise ValueError(f"未找到法条索引，请先运行 build：{path}")
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def stats(db):
    return {
        **dict(db.execute("SELECT key, value FROM metadata")),
        "laws": db.execute("SELECT count(*) FROM laws").fetchone()[0],
        "articles": db.execute("SELECT count(*) FROM articles").fetchone()[0],
        "citation_edges": db.execute("SELECT count(*) FROM citations").fetchone()[0],
        "articles_by_category": dict(db.execute("""
            SELECT category, count(*) FROM articles JOIN laws ON laws.id = articles.law_id
            GROUP BY category ORDER BY count(*) DESC
        """)),
    }


def graph(db, article_id):
    article = db.execute(f"""
        SELECT {ARTICLE_COLUMNS} FROM articles a JOIN laws l ON l.id = a.law_id WHERE a.id = ?
    """, (article_id,)).fetchone()
    if article is None:
        raise ValueError(f"找不到法条 ID：{article_id}")
    law = db.execute("SELECT * FROM laws WHERE id = ?", (article["law_id"],)).fetchone()
    neighbors = db.execute("""
        SELECT 'outgoing' AS direction, c.target_id AS related_id, c.evidence,
               l.title, a.display_number
        FROM citations c JOIN articles a ON a.id = c.target_id JOIN laws l ON l.id = a.law_id
        WHERE c.source_id = ?
        UNION ALL
        SELECT 'incoming', c.source_id, c.evidence, l.title, a.display_number
        FROM citations c JOIN articles a ON a.id = c.source_id JOIN laws l ON l.id = a.law_id
        WHERE c.target_id = ?
        ORDER BY direction, related_id
    """, (article_id, article_id))
    return {"law": dict(law), "article": dict(article), "citations": [dict(row) for row in neighbors]}
