"""轻量向量存储：sqlite 保存文本与向量，numpy 做余弦相似度检索。

为什么不用 ChromaDB：
1. ChromaDB 1.x 的 Rust 后端在 Windows 上 HNSW 索引无法持久化——写入成功，
   但进程退出后索引丢失，下次打开报 "Error loading hnsw index"。
2. 降到 0.5.x（hnswlib）后，与 pyarrow / pypdf 的 C 扩展在同一进程内组合
   会触发段错误（0xC0000005）。
在几千到几万条数据规模下，sqlite + numpy 暴力检索更稳定，延迟同样是毫秒级。
"""

import hashlib
import json
import os
import sqlite3

import numpy as np

from .config import CHROMA_PATH, COLLECTION_NAME, GENERAL_LABEL
from .ollama_client import embed_texts

DB_FILE = os.path.join(CHROMA_PATH, f"{COLLECTION_NAME}.sqlite3")

_conn = None
_cache = {"ids": None, "matrix": None, "docs": None, "metas": None}


def _connect():
    global _conn
    if _conn is None:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        _conn = sqlite3.connect(DB_FILE, check_same_thread=False)
        _conn.execute(
            "CREATE TABLE IF NOT EXISTS items ("
            "id TEXT PRIMARY KEY, "
            "document TEXT NOT NULL, "
            "metadata TEXT, "
            "vector BLOB NOT NULL)"
        )
        _conn.commit()
    return _conn


def stable_id(source, text):
    raw = f"{source}|{text}".encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()


def _normalize(vec):
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm else arr


def add_documents(records, batch_size=48):
    """records: [{text, source, metadata}]，按内容哈希去重后 upsert。"""
    conn = _connect()
    added = 0
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        texts = [x["text"][:12000] for x in batch]
        vectors = embed_texts(texts)

        rows = []
        for item, txt, vec in zip(batch, texts, vectors):
            md = {k: str(v) for k, v in item.get("metadata", {}).items() if v is not None}
            md["source"] = str(item.get("source", "unknown"))
            md.setdefault("process", GENERAL_LABEL)
            md.setdefault("process_all", md["process"])
            rows.append((
                stable_id(item.get("source", "unknown"), txt),
                txt,
                json.dumps(md, ensure_ascii=False),
                _normalize(vec).tobytes(),
            ))

        conn.executemany(
            "INSERT INTO items (id, document, metadata, vector) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "document=excluded.document, metadata=excluded.metadata, vector=excluded.vector",
            rows,
        )
        conn.commit()
        added += len(rows)
        _cache["ids"] = None  # 写入后失效缓存
    return added


def _load():
    if _cache["ids"] is not None:
        return _cache

    ids, docs, metas, vecs = [], [], [], []
    for row in _connect().execute("SELECT id, document, metadata, vector FROM items"):
        ids.append(row[0])
        docs.append(row[1])
        metas.append(json.loads(row[2]) if row[2] else {})
        vecs.append(np.frombuffer(row[3], dtype=np.float32))

    matrix = np.vstack(vecs) if vecs else np.zeros((0, 0), dtype=np.float32)
    _cache.update(ids=ids, matrix=matrix, docs=docs, metas=metas)
    return _cache


class _Store:
    def count(self):
        return _connect().execute("SELECT COUNT(*) FROM items").fetchone()[0]


def get_collection():
    return _Store()


def _tags_of(meta):
    raw = meta.get("process_all") or meta.get("process") or GENERAL_LABEL
    return [t.strip() for t in str(raw).split(",") if t.strip()]


def search_documents(query, n_results=5, process="全部"):
    data = _load()
    if not data["ids"]:
        return []

    q = _normalize(embed_texts([query])[0])
    scores = data["matrix"] @ q  # 向量已归一化，点积即余弦相似度
    order = np.argsort(-scores)

    rows, fallback = [], []
    for idx in order:
        meta = data["metas"][idx]
        tags = _tags_of(meta)
        item = {
            "text": data["docs"][idx],
            "metadata": meta,
            "distance": float(1.0 - scores[idx]),
        }
        if process == "全部" or process in tags:
            rows.append(item)
            if len(rows) >= n_results:
                break
        elif GENERAL_LABEL in tags:
            fallback.append(item)

    if len(rows) < n_results:
        rows.extend(fallback[: n_results - len(rows)])
    return rows[:n_results]
