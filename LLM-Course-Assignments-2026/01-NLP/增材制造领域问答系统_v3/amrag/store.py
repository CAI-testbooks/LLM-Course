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
from collections import Counter

import numpy as np

from .bm25 import BM25
from .config import CHROMA_PATH, COLLECTION_NAME, GENERAL_LABEL
from .ollama_client import embed_texts

DB_FILE = os.path.join(CHROMA_PATH, f"{COLLECTION_NAME}.sqlite3")

_conn = None
_cache = {"ids": None, "matrix": None, "docs": None, "metas": None,
          "bm25": None, "tags": None}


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
        _cache["bm25"] = None  # 词法索引也要跟着失效
        _cache["tags"] = None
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
    _cache.update(ids=ids, matrix=matrix, docs=docs, metas=metas, tags=None)
    return _cache


class _Store:
    def count(self):
        return _connect().execute("SELECT COUNT(*) FROM items").fetchone()[0]


def get_collection():
    return _Store()


def reset_collection():
    """清空向量库并重置内存缓存，返回删除的条数。

    切块参数、打标规则变更后必须重建：入库按内容哈希 upsert，
    旧块不会被新块覆盖，只会和它们一起堆在库里。
    """
    conn = _connect()
    removed = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    conn.execute("DELETE FROM items")
    conn.commit()
    _cache.update(ids=None, matrix=None, docs=None, metas=None, bm25=None, tags=None)
    return removed


def _tags_of(meta):
    raw = meta.get("process_all") or meta.get("process") or GENERAL_LABEL
    return [t.strip() for t in str(raw).split(",") if t.strip()]


def iter_documents():
    """遍历库内全部记录，产出 (id, document, metadata)。"""
    for row in _connect().execute("SELECT id, document, metadata FROM items"):
        meta = json.loads(row[2]) if row[2] else {}
        yield row[0], row[1], meta


def update_metadata(updates, batch_size=500):
    """批量改写 metadata，不动文本和向量。

    updates: [(metadata_json, id)]。只用于重算工艺标签这类元数据调整，
    改完要重置内存缓存，否则检索还在用旧的标签。
    """
    conn = _connect()
    total = 0
    for start in range(0, len(updates), batch_size):
        batch = updates[start:start + batch_size]
        conn.executemany("UPDATE items SET metadata=? WHERE id=?", batch)
        conn.commit()
        total += len(batch)
    if total:
        _cache.update(ids=None, tags=None)
    return total


def _doc_key(source):
    """同一篇文档的 source 形如 "local:SLA\\S6 · xxx.pdf#30"，后缀是片段序号。

    去冗余要按"篇"而不是按"段"来判断，这里截掉 #序号。
    """
    return str(source or "").split("#")[0]


def _bm25():
    """BM25 索引按库内容懒构建，写入后随 _cache 一起失效。"""
    data = _load()
    if _cache.get("bm25") is None:
        _cache["bm25"] = BM25(data["docs"])
    return _cache["bm25"]


def _tags_all():
    """工艺标签列表，按文档下标缓存，避免每次检索重复 split。"""
    data = _load()
    if _cache.get("tags") is None:
        _cache["tags"] = [_tags_of(m) for m in data["metas"]]
    return _cache["tags"]


# 词法强命中的加权：约等于一票 RRF（1/61 ≈ 0.016），
# 让"提到 warping 的段落"能压过"主题最像但没提翘曲的段落"。
_LEXICAL_BONUS = 0.02


def _rrf(rankings, k=60):
    """Reciprocal Rank Fusion：只看名次不看分数，两路检索的分数尺度差异不影响融合。"""
    fused = {}
    for ranking in rankings:
        for pos, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return sorted(fused.items(), key=lambda kv: -kv[1])


def _normalize_rows(vectors):
    """把多个查询向量按行做 L2 归一化。"""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _rank(queries, process="全部", keep=40, hybrid=True):
    """多查询的向量 + 词法混合召回，并按工艺过滤。

    queries 是查询列表，第一个是用户真正的问题（主查询）。多出来的通常是
    检索式扩展生成的英文查询，它们只贡献排名，不参与距离阈值判断——
    证据是否充分要由用户原问题决定，不然一条宽松的扩展式就能把拒答绕过去。

    返回 (主候选, General 兜底候选, 主查询的最佳距离)。

    注意：BM25 榜必须先按工艺过滤再参与融合。词法检索不认识"工艺"这个
    硬约束，"SLA" 这种词会命中讲 FDM 的文档（对比段落、参考文献里都有），
    不过滤的话它们会挤掉真正对口的 SLA 段落。
    """
    data = _load()
    if not data["ids"]:
        return [], [], None

    if isinstance(queries, str):
        queries = [queries]
    queries = [q for q in (queries or []) if (q or "").strip()] or [""]

    tags_list = _tags_all()
    q_matrix = _normalize_rows(embed_texts(queries))      # (Q, d)
    score_matrix = data["matrix"] @ q_matrix.T             # (N, Q)
    primary_scores = score_matrix[:, 0]
    best_distance = float(1.0 - primary_scores.max())

    pool = max(keep, 40)
    rankings = []
    for i in range(len(queries)):
        order = np.argsort(-score_matrix[:, i])[:pool]
        rankings.append([int(x) for x in order])

    bm_best = {}
    if hybrid:
        bm25 = _bm25()
        for query in queries:
            bm_scores, _ = bm25.score(query)
            picked = []
            for i in np.argsort(-bm_scores):
                idx = int(i)
                if len(picked) >= pool or bm_scores[idx] <= 0:
                    break
                tags = tags_list[idx]
                if process == "全部" or process in tags or GENERAL_LABEL in tags:
                    picked.append(idx)
            if picked:
                rankings.append(picked)
                for rank, idx in enumerate(picked):
                    if idx not in bm_best or rank < bm_best[idx]:
                        bm_best[idx] = rank

    fused = _rrf(rankings) if len(rankings) > 1 else [(i, 1.0) for i in rankings[0]]
    # 词法强命中额外加一票。放在建池之前：候选池有同源配额，
    # 若先建池再加权，被加权的段落可能根本进不了池子。
    fused = [
        (idx, score + (_LEXICAL_BONUS if bm_best.get(idx, 99) < 3 else 0.0))
        for idx, score in fused
    ]
    fused.sort(key=lambda kv: -kv[1])

    # 候选池也要限单篇配额：一篇被切出几百段的综述会占满整个池子，
    # 后续 MMR 即使想换来源也没得可选。
    pool_cap = max(4, keep // 4)
    per_source = Counter()
    rows, fallback = [], []
    for idx, _score in fused:
        if len(rows) >= keep:
            break
        meta = data["metas"][idx]
        tags = tags_list[idx]
        item = {
            "text": data["docs"][idx],
            "metadata": meta,
            "distance": float(1.0 - primary_scores[idx]),
            # 在所有 BM25 榜单里的最好名次（None 表示词法未命中）
            "bm_rank": bm_best.get(idx),
            "_rel": float(_score),
            "_idx": idx,
        }
        if process == "全部" or process in tags:
            src = _doc_key(meta.get("source"))
            if per_source[src] >= pool_cap:
                continue
            per_source[src] += 1
            rows.append(item)
        elif GENERAL_LABEL in tags and len(fallback) < keep:
            fallback.append(item)

    return rows, fallback, best_distance


def _mmr(items, matrix, n_results, lam=0.7, max_per_source=2):
    """最大边际相关性去冗余 + 同源条数上限。

    只靠 MMR 往往不够：同一篇综述里的段落相关性远高于其他文档，
    0.7/0.3 的惩罚抵不过相关性差距。max_per_source 是硬约束，
    保证 top-k 不会全被一篇 PDF 占满。
    同源限制导致条数不够时，再放开限制补足，不牺牲召回。
    """
    if len(items) <= 1:
        return items[:n_results]

    vecs = np.vstack([matrix[x["_idx"]] for x in items])
    # 相关性用融合分数（含词法加权），而不是纯向量相似度：
    # 否则 MMR 会把"术语命中但向量偏远"的段落当成不相关，刚捞回来的又丢掉
    rel = np.asarray([x.get("_rel", 1.0 - x["distance"]) for x in items], dtype=np.float32)
    span = float(rel.max() - rel.min())
    rel = (rel - rel.min()) / span if span > 1e-6 else np.ones_like(rel)
    sources = [_doc_key(x["metadata"].get("source")) for x in items]
    # 池子里本来就没有足够的来源可换时，硬卡只会让结果变少，直接放开
    if len(set(sources)) <= max_per_source:
        max_per_source = n_results

    def pick(candidates, selected, per_source):
        best_i, best_score = None, -1e9
        for i in candidates:
            if per_source[sources[i]] >= max_per_source:
                continue
            overlap = float(np.max(vecs[selected] @ vecs[i])) if selected else 0.0
            score = lam * float(rel[i]) - (1 - lam) * overlap
            if score > best_score:
                best_i, best_score = i, score
        return best_i

    selected, candidates = [], list(range(len(items)))
    per_source = Counter()
    while candidates and len(selected) < n_results:
        best_i = pick(candidates, selected, per_source)
        if best_i is None:
            break
        selected.append(best_i)
        candidates.remove(best_i)
        per_source[sources[best_i]] += 1
    return [items[i] for i in selected]


def search_with_stats(query, n_results=5, process="全部", max_distance=None,
                      hybrid=True, mmr=True, mmr_lambda=0.7, max_per_source=2):
    """检索并返回 (hits, stats)。

    query：字符串，或查询列表（第一个为主查询，其余通常是检索式扩展）。
           距离阈值只按主查询判断，扩展查询只影响排名。
    max_distance：逐条筛选的距离上限。超过上限的候选只有在词法强命中
                  （任一查询的 BM25 前 3 名）时才保留——"提到翘曲的段落"
                  向量距离往往 0.55 左右，而"整体主题最像的段落"只有 0.33，
                  单靠距离会把真正含答案的段落统统筛掉。
                  是否该拒答要看 stats["best_distance"]，由调用方判断。
                  None 或 <=0 关闭，此时不做逐条筛选。
    hybrid：是否启用 BM25 + 向量 RRF 融合。
    mmr：是否对结果做去冗余（MMR + 同源条数上限 max_per_source）。
    """
    keep = max(n_results * 4, 40)
    rows, fallback, best_distance = _rank(query, process, keep=keep, hybrid=hybrid)
    before = len(rows) + len(fallback)

    limit = max_distance if (max_distance is not None and max_distance > 0) else None
    lexical_kept = 0

    def _pass(item):
        nonlocal lexical_kept
        if limit is None:
            return True
        if item["distance"] <= limit:
            return True
        # 词法强命中（任一查询的 BM25 前 3 名）可以放宽阈值：
        # "提到翘曲的段落"向量距离常在 0.55 上下，单靠距离会被全部筛掉。
        if item["bm_rank"] is not None and item["bm_rank"] < 3:
            lexical_kept += 1
            return True
        return False

    rows = [x for x in rows if _pass(x)]
    fallback = [x for x in fallback if _pass(x)]
    candidates = len(rows) + len(fallback)

    if len(rows) < n_results:
        rows.extend(fallback[: n_results - len(rows)])

    if mmr and len(rows) > 1:
        rows = _mmr(rows, _load()["matrix"], n_results, mmr_lambda, max_per_source)

    kept = rows[:n_results]
    for item in kept:
        item.pop("_idx", None)
        item.pop("bm_rank", None)
        item.pop("_rel", None)

    stats = {
        "best_distance": best_distance,
        "threshold": max_distance,
        # 过阈值后仍可用的候选数
        "candidates": candidates,
        # 工艺过滤后、过阈值前的候选数（为 0 说明该工艺范围内压根没有资料）
        "process_candidates": before,
        "dropped_by_distance": before - candidates,
        # 因词法强命中而被放宽阈值保留的条数
        "lexical_kept": lexical_kept,
        "hybrid": bool(hybrid),
        "mmr": bool(mmr),
    }
    return kept, stats


def search_documents(query, n_results=5, process="全部", max_distance=None, **kwargs):
    """兼容旧接口：只返回命中列表。"""
    hits, _ = search_with_stats(query, n_results, process, max_distance, **kwargs)
    return hits
