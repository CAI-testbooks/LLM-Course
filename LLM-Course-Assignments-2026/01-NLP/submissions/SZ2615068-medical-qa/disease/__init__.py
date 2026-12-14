"""Optional disease collection for the course RAG service."""
from contextlib import closing
from functools import lru_cache
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def status():
    """A clean v2 install can still use its original three collections."""
    if not (ROOT / ".cache/semantic/knowledge.sqlite").is_file():
        return {}
    try:
        from .engine import DB, CURATED, MODEL, VOCAB, digest
        with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
            values = dict(db.execute("SELECT * FROM metadata"))
        if (values["encoder"] != digest(MODEL) + digest(VOCAB)
                or values["extra_sha256"] != digest(CURATED)):
            return {}
        return {k: int(values[k]) for k in ("documents", "topics", "curated", "chunks", "dimensions")}
    except (ImportError, OSError, sqlite3.Error, ValueError, KeyError):
        return {}
