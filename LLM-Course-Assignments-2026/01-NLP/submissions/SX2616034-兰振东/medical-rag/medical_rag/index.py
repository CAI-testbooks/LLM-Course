from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np
import sqlite_vec

from .config import EmbeddingConfig
from .embeddings import create_embedder
from .io import environment, read_jsonl, resolve_path, sha256_file, utc_now, write_json
from .text import lexical_tokens, query_terms


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, check_same_thread=False)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.row_factory = sqlite3.Row
    return db


def build_index(
    chunks_path: str, output_path: str, config: EmbeddingConfig, force: bool = False
) -> dict:
    started = time.perf_counter()
    output = resolve_path(output_path)
    if output.exists() and not force:
        raise FileExistsError(
            f"Index already exists: {output}. Select a new version or use --force."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp-" + uuid.uuid4().hex[:8])
    temporary.mkdir()
    chunks_file = resolve_path(chunks_path)
    chunks = list(read_jsonl(chunks_file))
    texts = [
        chunk["text"]
        if chunk.get("source_type") == "cmedqa2"
        else f"{chunk['title']} {chunk['article']}\n{chunk['text']}"
        for chunk in chunks
    ]
    embedder = create_embedder(config, temporary)
    print(f"Fitting {config.kind} on {len(chunks):,} chunks", flush=True)
    embedder.fit(texts)
    dimension = embedder.dimension
    vectors = np.lib.format.open_memmap(
        temporary / "vectors.npy", mode="w+", dtype="float32", shape=(len(chunks), dimension)
    )
    db = connect(temporary / "store.db")
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute(
        "CREATE TABLE chunks (rowid INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, document_id TEXT NOT NULL, tokens TEXT NOT NULL, payload TEXT NOT NULL)"
    )
    db.execute(f"CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{dimension}])")
    db.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(tokens)")
    step = max(128, config.batch_size)
    for start in range(0, len(chunks), step):
        stop = min(start + step, len(chunks))
        batch_vectors = embedder.encode(texts[start:stop])
        if batch_vectors.shape != (stop - start, dimension) or not np.isfinite(batch_vectors).all():
            raise ValueError("Invalid embedding output")
        vectors[start:stop] = batch_vectors
        for i in range(start, stop):
            chunk = chunks[i]
            rowid = i + 1
            tokens = " ".join(lexical_tokens(texts[i]))
            db.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                (
                    rowid,
                    chunk["chunk_id"],
                    chunk["document_id"],
                    tokens,
                    json.dumps(chunk, ensure_ascii=False),
                ),
            )
            db.execute(
                "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                (rowid, batch_vectors[i - start].tobytes()),
            )
            db.execute("INSERT INTO chunks_fts(rowid, tokens) VALUES (?, ?)", (rowid, tokens))
        db.commit()
        if start == 0 or stop % 4096 < step or stop == len(chunks):
            print(
                f"Indexed {stop:,}/{len(chunks):,}; {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    vectors.flush()
    del vectors
    db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
    db.commit()
    db.close()
    metadata = {
        "created_at": utc_now(),
        "chunks_sha256": sha256_file(chunks_file),
        "chunk_count": len(chunks),
        "document_count": len({chunk["document_id"] for chunk in chunks}),
        "embedding_config": config.model_dump(),
        "embedding_state": embedder.save(),
        "database": "SQLite + sqlite-vec vec0 (normalized vectors, exact L2 search) + FTS5",
        "vectors_sha256": sha256_file(temporary / "vectors.npy"),
        "seconds": time.perf_counter() - started,
        "environment": environment(),
    }
    write_json(temporary / "metadata.json", metadata)
    if output.exists():
        output.rename(output.with_name(output.name + ".previous-" + uuid.uuid4().hex[:8]))
    temporary.rename(output)
    return metadata


class VectorStore:
    def __init__(self, path: str):
        self.path = resolve_path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
        self.db = connect(self.path / "store.db")
        self.config = EmbeddingConfig.model_validate(self.metadata["embedding_config"])
        self.embedder = create_embedder(self.config, self.path)
        self.embedder.load(self.metadata["embedding_state"])
        self.vectors = np.load(self.path / "vectors.npy", mmap_mode="r", allow_pickle=False)
        if self.vectors.shape != (self.metadata["chunk_count"], self.embedder.dimension):
            raise ValueError("Vector matrix shape differs from recorded index")
        if (
            self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            != self.metadata["chunk_count"]
        ):
            raise ValueError("Vector index is incomplete")

    def get(self, rowid: int) -> dict:
        row = self.db.execute("SELECT payload FROM chunks WHERE rowid = ?", (rowid,)).fetchone()
        return {**json.loads(row[0]), "rowid": rowid}

    def dense_search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        if np.linalg.norm(vector) < 1e-8:
            return []
        k = min(k, self.metadata["chunk_count"])
        rows = self.db.execute(
            "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            (np.asarray(vector, dtype=np.float32).tobytes(), k),
        ).fetchall()
        return [(row["rowid"], float(np.clip(1 - row["distance"] ** 2 / 2, -1, 1))) for row in rows]

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = query_terms(query)
        if not terms:
            return []
        expression = " OR ".join('"' + term + '"' for term in terms)
        rows = self.db.execute(
            "SELECT rowid, bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
            (expression, k),
        ).fetchall()
        return [(row["rowid"], -float(row["score"])) for row in rows]

    def close(self) -> None:
        self.db.close()
