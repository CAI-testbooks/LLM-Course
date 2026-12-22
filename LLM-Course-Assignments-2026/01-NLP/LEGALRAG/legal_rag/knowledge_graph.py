import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


CONCEPTS = ("押金", "劳动报酬", "经济补偿", "工伤", "个人信息",
            "退货", "违约责任", "诉讼时效", "借款合同", "担保物权")
RELATIONS = ("contains", "classified_as", "cites", "mentions")
APPLICATION_ID = 0x4C4B4731

SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE nodes (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL, source_url TEXT
);
CREATE TABLE edges (
    source TEXT NOT NULL REFERENCES nodes(id), relation TEXT NOT NULL,
    target TEXT NOT NULL REFERENCES nodes(id), evidence TEXT,
    PRIMARY KEY (source, relation, target)
) WITHOUT ROWID;
CREATE INDEX edges_incoming ON edges(target, relation, source);
"""


def populate(db):
    db.execute("INSERT INTO metadata SELECT key, value FROM corpus.metadata")
    db.execute("""
        INSERT INTO nodes SELECT 'law:' || id, 'law', title, source_url FROM corpus.laws
    """)
    db.execute("""
        INSERT INTO nodes SELECT DISTINCT 'category:' || category, 'category', category, NULL
        FROM corpus.laws WHERE category <> ''
    """)
    db.execute("""
        INSERT INTO nodes SELECT 'article:' || a.id, 'article',
            l.title || ' ' || a.display_number, l.source_url
        FROM corpus.articles a JOIN corpus.laws l ON l.id = a.law_id
    """)
    db.execute("""
        INSERT INTO edges SELECT 'law:' || id, 'classified_as', 'category:' || category, NULL
        FROM corpus.laws WHERE category <> ''
    """)
    db.execute("""
        INSERT INTO edges SELECT 'law:' || law_id, 'contains', 'article:' || id, NULL
        FROM corpus.articles
    """)
    db.execute("""
        INSERT INTO edges SELECT 'article:' || source_id, 'cites', 'article:' || target_id, evidence
        FROM corpus.citations
    """)
    for concept in CONCEPTS:
        node_id = "concept:" + concept
        db.execute("INSERT INTO nodes VALUES (?, 'concept', ?, NULL)", (node_id, concept))
        db.execute("""
            INSERT INTO edges
            SELECT 'article:' || id, 'mentions', ?,
                   substr(body, max(1, instr(body, ?) - 24), length(?) + 48)
            FROM corpus.articles WHERE instr(body, ?) > 0
        """, (node_id, concept, concept, concept))


def open_graph(path):
    if not path.is_file():
        raise ValueError(f"未找到知识图谱，请先运行 kg-build：{path}")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
            raise ValueError(f"该文件不是 LEGALRAG 知识图谱：{path}")
    except (ValueError, sqlite3.Error):
        db.close()
        raise
    db.row_factory = sqlite3.Row
    return db


def graph_stats(db):
    return {
        **dict(db.execute("SELECT key, value FROM metadata")),
        "nodes": dict(db.execute("SELECT kind, count(*) FROM nodes GROUP BY kind")),
        "edges": dict(db.execute("SELECT relation, count(*) FROM edges GROUP BY relation")),
    }


def build_graph(database, output):
    if not database.is_file():
        raise ValueError(f"未找到法条索引，请先运行 build：{database}")
    if output.exists():
        if output.samefile(database):
            raise ValueError("法条索引和知识图谱需要使用不同的文件")
        open_graph(output).close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kg-", dir=output.parent) as temporary:
        staging = Path(temporary) / "knowledge.sqlite3"
        with closing(sqlite3.connect(staging, uri=True)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            db.execute("ATTACH DATABASE ? AS corpus", (database.resolve().as_uri() + "?mode=ro",))
            db.executescript(SCHEMA)
            with db:
                populate(db)
            result = graph_stats(db)
        os.replace(staging, output)
    return result


def neighborhood(db, node_id, relation=None, limit=10, offset=0):
    if offset < 0:
        raise ValueError("起始偏移量须大于或等于 0")
    node = db.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
    if node is None:
        raise ValueError(f"找不到图谱节点：{node_id}")
    rows = db.execute("""
        SELECT e.source, e.relation, e.target, e.evidence, n.label AS neighbor_label,
               n.source_url AS neighbor_url
        FROM edges e JOIN nodes n ON n.id = CASE WHEN e.source = :node THEN e.target ELSE e.source END
        WHERE (e.source = :node OR e.target = :node) AND (:relation IS NULL OR e.relation = :relation)
        ORDER BY e.relation, e.source, e.target LIMIT :count OFFSET :offset
    """, {"node": node_id, "relation": relation, "count": limit + 1, "offset": offset}).fetchall()
    return {"node": dict(node), "edges": [dict(row) for row in rows[:limit]],
            "has_more": len(rows) > limit}
