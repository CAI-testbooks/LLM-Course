# -*- coding: utf-8 -*-
"""数据审计、清洗、去重、token 分块与 Chroma 索引构建。

用法：
    python data_preprocess.py --help
    python data_preprocess.py --group both                 # 构建主索引与消融索引
    python data_preprocess.py --group main                 # 只构建 bge-m3 主索引
    python data_preprocess.py --group main --rebuild       # 忽略 manifest 强制重建
    python data_preprocess.py --audit-only                 # 只做数据审计，不建索引

CI/CD 与评测集无关：本脚本永远不会读取四份评测集写入 Chroma，只做只读审计与重合检查。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNK_TOKENIZER,
    CHUNK_VERSION,
    DATA_DIR,
    DATA_5K_THRESHOLD,
    EMBED_CONFIG,
    EVAL_FILES,
    KB_FILES,
    MIN_CHUNK_TOKENS,
    RESULTS_DIR,
    model_path,
)

MANIFEST_VERSION = "1"

# 控制字符与零宽字符清洗
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")
_WS_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


# --------------------------------------------------------------------------- 基础工具
def read_json(path: Path):
    """读取 UTF-8 JSON；兼容 BOM。失败时抛出带文件名的中文错误。"""
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在：{path}")
    for enc in ("utf-8", "utf-8-sig"):
        try:
            with path.open("r", encoding=enc) as f:
                return json.load(f)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"无法以 UTF-8 解码：{path}")


def clean_text(text) -> str:
    """清洗控制字符、压缩空白；非字符串返回空串。"""
    if not isinstance(text, str):
        return ""
    text = _CONTROL_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm_key(text: str) -> str:
    """用于精确去重的归一化键：小写 + 压缩空白。"""
    return re.sub(r"\s+", " ", text.lower()).strip()


def shingles(text: str, k: int = 4) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def near_dup_pairs(texts: list[str], min_jaccard: float = 0.9, probe: int = 10) -> list[tuple[int, int]]:
    """基于 shingle 采样的近重复检测（无需第三方依赖）。

    先用少量采样 shingle 做桶索引找候选，再用真实 Jaccard 复核。
    """
    sigs = [shingles(t) for t in texts]
    buckets: dict[str, list[int]] = {}
    for i, s in enumerate(sigs):
        for key in sorted(s)[:probe]:  # 固定顺序，保证多次运行结果一致
            buckets.setdefault(key, []).append(i)

    candidates: Counter[tuple[int, int]] = Counter()
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                candidates[(ids[a], ids[b])] += 1

    pairs: list[tuple[int, int]] = []
    for (i, j), shared in candidates.items():
        if shared < 4:  # 至少 4 个采样 shingle 命中才进入复核
            continue
        si, sj = sigs[i], sigs[j]
        if not si or not sj:
            continue
        inter = len(si & sj)
        jac = inter / (len(si) + len(sj) - inter)
        if jac >= min_jaccard:
            pairs.append((i, j))
    return pairs


# --------------------------------------------------------------------------- 知识库文档抽取
def iter_kb_docs(file_name: str) -> tuple[list[dict], dict]:
    """从一份知识库文件抽取可入库文档。

    返回 (docs, stats)。docs 元素字段：
      doc_id / source_file / source_index / field_type / question / text
    字段语义按真实数据确认：
      - Long text diagnosis.json：subject_id / result（长病历叙述）/ QA（dict，三组 Doctor 视角 Q/A）
      - Cross modal ...json：A 是**问题**，Q 是**回答**（与命名相反），另有 report_0/1/3 与测量值
    """
    path = DATA_DIR / file_name
    raw = read_json(path)
    if not isinstance(raw, list):
        raise RuntimeError(f"{file_name} 顶层不是数组，实际为 {type(raw).__name__}，请人工确认后再继续")

    docs: list[dict] = []
    stats = {
        "raw_records": len(raw),
        "valid_records": 0,
        "invalid_records": 0,
        "empty_field_records": 0,
        "docs": 0,
        "field_types": Counter(),
    }

    for idx, rec in enumerate(raw):
        if not isinstance(rec, dict) or not rec:
            stats["invalid_records"] += 1
            continue

        produced = 0

        # ---- Cross modal：A=问题，Q=回答
        if "report_0" in rec or ("A" in rec and "Q" in rec and "result" not in rec):
            q = clean_text(rec.get("A"))
            a = clean_text(rec.get("Q"))
            if not q or not a:
                # 真实存在的空问题/空答案记录（审计已发现），按无效记录跳过
                stats["invalid_records"] += 1
                continue
            findings = " / ".join(
                x for x in (clean_text(rec.get(f"report_{i}")) for i in (0, 1, 3)) if x
            )
            parts = []
            if findings:
                parts.append(f"ECG findings: {findings}")
            meas = []
            for k in ("rr_interval", "p_onset", "p_end", "qrs_onset", "qrs_end", "t_end"):
                v = rec.get(k)
                if isinstance(v, (int, float)):
                    meas.append(f"{k}={v}")
            if meas:
                parts.append("Measurements: " + ", ".join(meas))
            parts.append(f"Patient question: {q}")
            parts.append(f"Clinical answer: {a}")
            text = "\n".join(parts)
            docs.append({
                "doc_id": f"{file_name}#{idx}#cross_modal",
                "source_file": file_name,
                "source_index": idx,
                "field_type": "cross_modal_qa",
                "question": q,
                "text": text,
            })
            stats["field_types"]["cross_modal_qa"] += 1
            produced += 1

        # ---- Long text：result 长叙述 + QA 字典三组问答
        elif "result" in rec:
            narrative = clean_text(rec.get("result"))
            if narrative:
                docs.append({
                    "doc_id": f"{file_name}#{idx}#result",
                    "source_file": file_name,
                    "source_index": idx,
                    "field_type": "diagnosis_result",
                    "question": "",
                    "text": "Clinical ECG record:\n" + narrative,
                })
                stats["field_types"]["diagnosis_result"] += 1
                produced += 1

            qa = rec.get("QA")
            if isinstance(qa, dict):
                for key, val in qa.items():
                    if not isinstance(val, dict):
                        continue
                    q = clean_text(val.get("Question"))
                    a = clean_text(val.get("Answer"))
                    if not q or not a:
                        continue
                    field_type = "qa_" + re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
                    docs.append({
                        "doc_id": f"{file_name}#{idx}#{field_type}",
                        "source_file": file_name,
                        "source_index": idx,
                        "field_type": field_type[:60],
                        "question": q,
                        "text": f"{key}\nQuestion: {q}\nAnswer: {a}",
                    })
                    stats["field_types"][field_type[:60]] += 1
                    produced += 1
            elif isinstance(qa, list):
                for t_i, turn in enumerate(qa):
                    if not isinstance(turn, dict):
                        continue
                    q = clean_text(turn.get("Q"))
                    a = clean_text(turn.get("A"))
                    if not q or not a:
                        continue
                    docs.append({
                        "doc_id": f"{file_name}#{idx}#turn{t_i}",
                        "source_file": file_name,
                        "source_index": idx,
                        "field_type": "qa_turn",
                        "question": q,
                        "text": f"Question: {q}\nAnswer: {a}",
                    })
                    stats["field_types"]["qa_turn"] += 1
                    produced += 1

        if produced == 0:
            stats["invalid_records"] += 1
        else:
            stats["valid_records"] += 1
            stats["docs"] += produced

    return docs, stats


def collect_kb(kb_files: list[str]) -> tuple[list[dict], dict]:
    """汇总并去重两份知识库。"""
    all_docs: list[dict] = []
    per_file: dict[str, dict] = {}
    for name in kb_files:
        docs, st = iter_kb_docs(name)
        per_file[name] = st
        all_docs.extend(docs)

    raw_total = sum(s["raw_records"] for s in per_file.values())
    valid_total = sum(s["valid_records"] for s in per_file.values())
    docs_before = len(all_docs)

    # 1) 精确去重（归一化文本 sha1）
    seen: dict[str, int] = {}
    exact_dups = 0
    deduped: list[dict] = []
    for d in all_docs:
        key = hashlib.sha1(norm_key(d["text"]).encode("utf-8")).hexdigest()
        if key in seen:
            exact_dups += 1
            continue
        seen[key] = len(deduped)
        deduped.append(d)

    # 2) 近重复检测（Jaccard >= 0.9）
    near_pairs = near_dup_pairs([d["text"] for d in deduped])
    dropped_near = 0
    if near_pairs:
        keep = [True] * len(deduped)
        for i, j in near_pairs:
            # 保留长度更长（信息更多）的一条
            if len(deduped[i]["text"]) >= len(deduped[j]["text"]):
                keep[j] = False
            else:
                keep[i] = False
        dropped_near = keep.count(False)
        deduped = [d for d, k in zip(deduped, keep) if k]

    stats = {
        "per_file": {k: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()}
                     for k, v in per_file.items()},
        "raw_records_total": raw_total,
        "valid_records_total": valid_total,
        "docs_before_dedup": docs_before,
        "exact_duplicates": exact_dups,
        "near_duplicate_pairs": len(near_pairs),
        "near_duplicates_dropped": dropped_near,
        "docs_after_dedup": len(deduped),
    }
    return deduped, stats


# --------------------------------------------------------------------------- 评测集只读审计
def audit_eval_sets(kb_docs: list[dict]) -> dict:
    """只读审计四份评测集，检查空记录、字段与知识库重合。"""
    kb_question_norm = {norm_key(d["question"]) for d in kb_docs if d["question"]}
    kb_question_list = [d["question"] for d in kb_docs if d["question"]]

    result: dict = {"files": {}}

    for key, name in EVAL_FILES.items():
        path = DATA_DIR / name
        data = read_json(path)
        info = {
            "file": name,
            "records": len(data) if isinstance(data, list) else -1,
            "top_type": type(data).__name__,
            "fields": [],
            "empty_records": 0,
            "turns": 0,
            "questions": [],
        }
        if not isinstance(data, list):
            info["error"] = "顶层不是数组"
            result["files"][key] = info
            continue

        info["fields"] = sorted({k for rec in data[:200] if isinstance(rec, dict) for k in rec.keys()})
        info["empty_records"] = sum(1 for r in data if not r)

        questions: list[str] = []
        for rec in data:
            if not isinstance(rec, dict):
                continue
            if isinstance(rec.get("QA"), list):          # 多轮医生-患者对话
                for turn in rec["QA"]:
                    if isinstance(turn, dict) and clean_text(turn.get("Q")):
                        questions.append(clean_text(turn.get("Q")))
                        info["turns"] += 1
            elif rec.get("Q"):
                questions.append(clean_text(rec["Q"]))
        info["questions_count"] = len(questions)
        info["questions"] = questions

        # 与知识库的精确重合
        q_norm = {norm_key(q) for q in questions if q}
        exact_overlap = q_norm & kb_question_norm

        # 与知识库的近重复（Jaccard >= 0.8）
        near = 0
        if kb_question_list:
            near_pairs = near_dup_pairs_pairs_only(questions[:2000], kb_question_list, 0.8)
            near = len(near_pairs)

        info["exact_overlap_with_kb"] = len(exact_overlap)
        info["near_overlap_with_kb_sample2000"] = near
        result["files"][key] = info

    result["kb_docs_for_overlap"] = len(kb_docs)
    return result


def near_dup_pairs_pairs_only(query_texts: list[str], ref_texts: list[str], min_jaccard: float) -> list[tuple[int, int]]:
    """跨集合近重复：query 的 shingle 是否与 ref 高度重合。"""
    if not query_texts or not ref_texts:
        return []
    ref_sigs = [shingles(t) for t in ref_texts]
    buckets: dict[str, list[int]] = {}
    for i, s in enumerate(ref_sigs):
        for key in sorted(s)[:10]:  # 固定顺序，保证可复现
            buckets.setdefault(key, []).append(i)

    pairs: list[tuple[int, int]] = []
    for qi, t in enumerate(query_texts):
        qsig = shingles(t)
        if not qsig:
            continue
        cand = Counter()
        for key in sorted(qsig)[:10]:  # 固定顺序，保证可复现
            for ri in buckets.get(key, []):
                cand[ri] += 1
        for ri, shared in cand.items():
            if shared < 4:
                continue
            rsig = ref_sigs[ri]
            inter = len(qsig & rsig)
            jac = inter / (len(qsig) + len(rsig) - inter)
            if jac >= min_jaccard:
                pairs.append((qi, ri))
    return pairs


# --------------------------------------------------------------------------- 分块
def chunk_text(text: str, tokenizer, chunk_size: int, overlap: int) -> list[dict]:
    """按 bge-m3 tokenizer 的真实 token 数切块，并保留字符起止位置。"""
    enc = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    n = len(ids)
    step = max(1, chunk_size - overlap)

    chunks: list[dict] = []
    i = 0
    while i < n:
        j = min(i + chunk_size, n)
        start_char = int(offsets[i][0])
        end_char = int(offsets[j - 1][1])
        piece = text[start_char:end_char]
        token_count = j - i
        if token_count >= MIN_CHUNK_TOKENS and piece.strip():
            chunks.append({
                "text": piece,
                "start_char": start_char,
                "end_char": end_char,
                "token_count": token_count,
            })
        if j >= n:
            break
        i += step
    return chunks


def build_chunks(docs: list[dict], tokenizer) -> tuple[list[dict], dict]:
    chunks: list[dict] = []
    skipped_docs = 0
    for d in docs:
        pieces = chunk_text(d["text"], tokenizer, CHUNK_SIZE, CHUNK_OVERLAP)
        if not pieces:
            skipped_docs += 1
            continue
        for ci, p in enumerate(pieces):
            chunk_id = hashlib.sha1(
                f"{d['doc_id']}|{ci}|{CHUNK_VERSION}|{p['text'][:64]}".encode("utf-8")
            ).hexdigest()[:20]
            chunks.append({
                "chunk_id": chunk_id,
                "text": p["text"],
                "source_file": d["source_file"],
                "source_index": int(d["source_index"]),
                "chunk_index": ci,
                "field_type": d["field_type"],
                "start_char": p["start_char"],
                "end_char": p["end_char"],
                "token_count": p["token_count"],
            })
    stats = {
        "docs": len(docs),
        "skipped_docs": skipped_docs,
        "chunks": len(chunks),
        "avg_tokens": round(sum(c["token_count"] for c in chunks) / max(1, len(chunks)), 1),
        "max_tokens": max((c["token_count"] for c in chunks), default=0),
        "min_tokens": min((c["token_count"] for c in chunks), default=0),
    }
    return chunks, stats


# --------------------------------------------------------------------------- manifest
def manifest_path(group: str) -> Path:
    return CHROMA_DIR / EMBED_CONFIG[group]["chroma_subdir"] / "manifest.json"


def expected_manifest(group: str) -> dict:
    sources = {}
    for name in KB_FILES:
        p = DATA_DIR / name
        sources[name] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    return {
        "manifest_version": MANIFEST_VERSION,
        "group": group,
        "sources": sources,
        "chunk_params": {
            "tokenizer": CHUNK_TOKENIZER,
            "chunk_size": CHUNK_SIZE,
            "overlap": CHUNK_OVERLAP,
            "min_chunk_tokens": MIN_CHUNK_TOKENS,
            "version": CHUNK_VERSION,
        },
        "embedding_model": EMBED_CONFIG[group]["model"],
        "collection": EMBED_CONFIG[group]["collection"],
    }


def manifest_matches(group: str) -> tuple[bool, str]:
    p = manifest_path(group)
    if not p.exists():
        return False, "manifest 不存在"
    try:
        with p.open("r", encoding="utf-8") as f:
            old = json.load(f)
    except Exception as exc:  # noqa: BLE001
        return False, f"manifest 读取失败：{exc}"

    exp = expected_manifest(group)
    for key in ("manifest_version", "chunk_params", "embedding_model", "collection"):
        if old.get(key) != exp[key]:
            return False, f"manifest 字段不一致：{key}"
    if old.get("sources") != exp["sources"]:
        return False, "源文件哈希变化"
    if not old.get("chunks"):
        return False, "manifest 中 chunk 数为 0"
    return True, f"manifest 命中（chunks={old.get('chunks')}）"


# --------------------------------------------------------------------------- 建索引
def shard_root(group: str) -> Path:
    """分片向量缓存目录（用于多进程并行编码与断点续跑）。"""
    return CHROMA_DIR / EMBED_CONFIG[group]["chroma_subdir"] / "emb_shards"


def _load_model(cfg: dict, threads: int):
    import torch
    from sentence_transformers import SentenceTransformer

    if threads > 0:
        torch.set_num_threads(threads)
        print(f"[索引] torch 线程数设为 {threads}")
    print(f"[索引] 加载 embedding 模型：{cfg['model']}（路径：{model_path(cfg['model'])}，device=cpu）")
    model = SentenceTransformer(model_path(cfg["model"]), device="cpu")
    model.max_seq_length = CHUNK_SIZE
    dim = model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension") \
        else model.get_sentence_embedding_dimension()
    return model, int(dim)


def encode_chunks(model, chunks: list[dict], batch_size: int, dim: int = 0,
                  ckpt_path: Path | None = None, slice_size: int = 500):
    """按 token 长度排序后分批编码，降低 batch 内 padding 浪费；返回原顺序的向量。

    ckpt_path 不为空时，每编码 slice_size 条就把已完成向量落盘，进程中断后可续跑。
    """
    import numpy as np

    order = sorted(range(len(chunks)), key=lambda i: (chunks[i]["token_count"], i))
    embeddings = np.zeros((len(chunks), int(dim)), dtype=np.float32)
    done = 0
    elapsed_before = 0.0
    if ckpt_path is not None and ckpt_path.exists():
        st = np.load(ckpt_path, allow_pickle=False)
        prev = st["embeddings"]
        if prev.shape == embeddings.shape:
            embeddings = prev.astype(np.float32)
            done = int(st["done"])
            elapsed_before = float(st["seconds"])
            print(f"[断点] 发现已完成 {done}/{len(chunks)} 条向量，继续编码")

    t0 = time.time()
    total = len(chunks)
    while done < total:
        end = min(done + slice_size, total)
        idx = order[done:end]
        sorted_texts = [chunks[i]["text"] for i in idx]
        part = model.encode(
            sorted_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        embeddings[np.asarray(idx)] = part
        done = end
        if ckpt_path is not None:
            np.savez(ckpt_path, embeddings=embeddings, done=done,
                     seconds=elapsed_before + (time.time() - t0))
        print(f"[进度] {done}/{total}（{done / max(elapsed_before + time.time() - t0, 1e-6):.2f} chunk/s）")

    secs = round(elapsed_before + (time.time() - t0), 1)
    return embeddings, secs



def build_index(group: str, chunks: list[dict], batch_size: int, threads: int = 0) -> dict:
    cfg = EMBED_CONFIG[group]
    model, dim = _load_model(cfg, threads)
    embeddings, encode_seconds = encode_chunks(model, chunks, batch_size, dim)
    print(f"[索引] 向量化完成：{len(chunks)} chunk，{encode_seconds}s "
          f"（{len(chunks) / max(encode_seconds, 1e-6):.2f} chunk/s）")
    return write_collection(group, chunks, embeddings, batch_size, int(dim), encode_seconds)


def save_fallback_data(group: str, chunks: list[dict], embeddings) -> None:
    """保存 chunk 文本与完整向量矩阵，供 Chroma HNSW 段无法打开时回退使用。"""
    import pickle

    import numpy as np

    persist_dir = CHROMA_DIR / EMBED_CONFIG[group]["chroma_subdir"]
    persist_dir.mkdir(parents=True, exist_ok=True)

    chunks_file = persist_dir / "chunks.pkl"
    tmp_chunks = persist_dir / "chunks.tmp.pkl"
    fields = ("chunk_id", "text", "source_file", "source_index", "chunk_index",
              "field_type", "start_char", "end_char", "token_count")
    with tmp_chunks.open("wb") as f:
        pickle.dump([{k: c.get(k) for k in fields} for c in chunks], f, protocol=4)
    os.replace(tmp_chunks, chunks_file)

    emb_file = persist_dir / "embeddings.npy"
    tmp_emb = persist_dir / "embeddings.tmp.npy"
    np.save(tmp_emb, np.asarray(embeddings, dtype=np.float32))
    os.replace(tmp_emb, emb_file)
    print(f"[索引] 回退数据已保存：{chunks_file.name} / {emb_file.name}")


def write_collection(group: str, chunks: list[dict], embeddings, batch_size: int,
                     dim: int, encode_seconds: float) -> dict:
    import chromadb

    cfg = EMBED_CONFIG[group]
    persist_dir = CHROMA_DIR / cfg["chroma_subdir"]
    persist_dir.mkdir(parents=True, exist_ok=True)
    save_fallback_data(group, chunks, embeddings)
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        client.delete_collection(cfg["collection"])
        print(f"[索引] 已删除旧集合 {cfg['collection']}")
    except Exception:  # noqa: BLE001  集合不存在时忽略
        pass
    collection = client.create_collection(
        name=cfg["collection"],
        metadata={"hnsw:space": "cosine", "embedding_model": cfg["model"]},
    )

    total = len(chunks)
    for start in range(0, total, batch_size):
        part = chunks[start:start + batch_size]
        collection.add(
            ids=[c["chunk_id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[{
                "source_file": c["source_file"],
                "source_index": c["source_index"],
                "chunk_index": c["chunk_index"],
                "field_type": c["field_type"],
                "start_char": c["start_char"],
                "end_char": c["end_char"],
                "token_count": c["token_count"],
            } for c in part],
            embeddings=[e.tolist() for e in embeddings[start:start + batch_size]],
        )
        done = min(start + batch_size, total)
        if done % 1000 == 0 or done == total:
            print(f"[索引] 已写入 {done}/{total}")

    collection_count = collection.count()

    # Chroma 1.5.x 的 HNSW 段在 close() 时才把 data_level0.bin 等落盘。
    # 写入后先做一次查询，触发 HNSW 段构建；否则下一次打开集合会报
    # "Error loading hnsw index"（只有 sqlite 数据，没有 hnsw 文件）。
    if total and len(embeddings):
        try:
            collection.query(query_embeddings=[embeddings[0].tolist()], n_results=1)
            print("[索引] HNSW 索引预热完成")
        except Exception as exc:  # noqa: BLE001
            print(f"[警告] HNSW 预热查询失败：{exc}")

    # close() 之后 collection 句柄不可再用，因此先取 count 再关闭。
    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass

    return {
        "embedding_dim": int(dim),
        "collection_count": collection_count,
        "encode_seconds": encode_seconds,
        "persist_dir": str(persist_dir),
    }


def build_shard(group: str, chunks: list[dict], batch_size: int, threads: int,
                shard: int, shards: int) -> dict:
    """只编码第 shard 个分片（按 chunk 下标取模），并把向量落盘，支持中断后续跑。"""
    import numpy as np

    cfg = EMBED_CONFIG[group]
    root = shard_root(group)
    root.mkdir(parents=True, exist_ok=True)

    idx = list(range(shard, len(chunks), shards))
    sub = [chunks[i] for i in idx]
    npy_path = root / f"shard_{shard:02d}.npy"
    meta_path = root / f"shard_{shard:02d}.json"
    fingerprint = hashlib.sha1(
        ("|".join(chunks[i]["chunk_id"] for i in idx) + f"|{CHUNK_VERSION}|{cfg['model']}").encode("utf-8")
    ).hexdigest()[:16]

    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fingerprint and meta.get("count") == len(sub):
            print(f"[分片 {shard}/{shards}] 已存在（count={len(sub)}），跳过编码")
            return meta
        print(f"[分片 {shard}/{shards}] 缓存与当前数据不一致，重新编码")

    print(f"[分片 {shard}/{shards}] 本分片 chunk={len(sub)}")
    model, dim = _load_model(cfg, threads)
    ckpt = root / f"shard_{shard:02d}.ckpt.npz"
    embeddings, seconds = encode_chunks(model, sub, batch_size, dim, ckpt_path=ckpt)
    print(f"[分片 {shard}/{shards}] 编码完成：{len(sub)} chunk，{seconds}s"
          f"（{len(sub) / max(seconds, 1e-6):.2f} chunk/s）")

    tmp = root / f"shard_{shard:02d}.tmp.npy"
    np.save(tmp, embeddings)
    os.replace(tmp, npy_path)
    if ckpt.exists():
        ckpt.unlink()
    meta = {
        "shard": shard,
        "shards": shards,
        "count": len(sub),
        "embedding_dim": int(dim),
        "seconds": seconds,
        "fingerprint": fingerprint,
        "corpus_fingerprint": hashlib.sha1(
            "|".join(c["chunk_id"] for c in chunks).encode("utf-8")).hexdigest()[:16],
        "chunks_total": len(chunks),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[分片 {shard}/{shards}] 向量已落盘：{npy_path}")
    return meta


def merge_shards(group: str, chunks: list[dict], batch_size: int) -> dict:
    """把各分片向量按 chunk 下标拼回完整矩阵，写入 Chroma 并返回构建信息。"""
    import numpy as np

    root = shard_root(group)
    metas = sorted((json.loads(p.read_text(encoding="utf-8"))
                    for p in root.glob("shard_*.json")), key=lambda m: m["shard"])
    if not metas:
        raise RuntimeError(f"未找到任何分片缓存：{root}，请先运行 --shards N --shard-index i")
    shards = metas[0]["shards"]
    missing = [i for i in range(shards) if i not in {m["shard"] for m in metas}]
    if missing:
        raise RuntimeError(f"分片缺失：{missing}（共需 {shards} 片）")

    dim = int(metas[0]["embedding_dim"])
    if len({m.get("corpus_fingerprint") for m in metas}) != 1:
        raise RuntimeError("各分片的语料指纹不一致（chunk 列表不同），请删除 emb_shards 后重新编码")
    emb = np.zeros((len(chunks), dim), dtype=np.float32)
    for m in metas:
        i = m["shard"]
        arr = np.load(root / f"shard_{i:02d}.npy")
        expected = len(range(i, len(chunks), shards))
        if arr.shape[0] != expected:
            raise RuntimeError(f"分片 {i} 行数 {arr.shape[0]} != 期望 {expected}")
        emb[np.asarray(range(i, len(chunks), shards))] = arr

    seconds = round(sum(float(m["seconds"]) for m in metas), 1)
    print(f"[合并] {shards} 个分片共 {len(chunks)} 条向量，累计编码耗时 {seconds}s")
    return write_collection(group, chunks, emb, batch_size, dim, seconds)


def save_manifest(group: str, chunks: list[dict], build_info: dict) -> Path:
    exp = expected_manifest(group)
    exp.update({
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "chunks": len(chunks),
        "embedding_dim": build_info["embedding_dim"],
        "collection_count": build_info["collection_count"],
        "encode_seconds": build_info["encode_seconds"],
        "avg_chunk_tokens": round(sum(c["token_count"] for c in chunks) / max(1, len(chunks)), 1),
    })
    p = manifest_path(group)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(exp, f, ensure_ascii=False, indent=2)
    return p


# --------------------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    parser = argparse.ArgumentParser(
        description="ECG 心电问答系统 —— 数据审计 / 分块 / 向量索引构建",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--group", choices=["main", "ablation", "both"], default="both",
                        help="main=bge-m3 主索引；ablation=bge-small-zh 消融索引；both=两个都建")
    parser.add_argument("--rebuild", action="store_true", help="忽略 manifest，强制重建索引")
    parser.add_argument("--batch-size", type=int, default=32, help="embedding/写入批大小（默认 32）")
    parser.add_argument("--threads", type=int, default=0,
                        help="torch CPU 线程数（0=用默认；4 核机器建议 4）")
    parser.add_argument("--shards", type=int, default=1,
                        help="分片总数：>1 时把编码拆成多个进程并行，向量先落盘")
    parser.add_argument("--shard-index", type=int, default=-1, help="当前进程负责的分片编号（从 0 开始）")
    parser.add_argument("--merge-shards", action="store_true", help="合并已落盘的分片向量并写入索引")
    parser.add_argument("--audit-only", action="store_true", help="只做数据审计与重合检查，不建索引")
    parser.add_argument("--skip-eval-overlap", action="store_true",
                        help="跳过评测集近重复检测（较慢，默认执行）")
    args = parser.parse_args(argv)

    print("=" * 78)
    print("ECG 心电专科 RAG 数据预处理")
    print(f"工作区：{DATA_DIR.parent}")
    print("=" * 78)

    # ---- 1. 检查数据文件
    missing = [n for n in list(KB_FILES) + list(EVAL_FILES.values()) if not (DATA_DIR / n).exists()]
    if missing:
        print("[错误] 缺少数据文件：")
        for m in missing:
            print("  -", m)
        print("修复：把课程提供的 6 份 JSON 放回 data/ 后重试。")
        return 2

    # ---- 2. 知识库抽取与去重
    print("\n[1/5] 读取知识库并去重 …")
    kb_docs, kb_stats = collect_kb(KB_FILES)
    for name, st in kb_stats["per_file"].items():
        print(f"  {name}")
        print(f"    原始记录={st['raw_records']} 有效记录={st['valid_records']} "
              f"无效/空={st['invalid_records']} 文档={st['docs']}")
        print(f"    字段类型分布={st['field_types']}")
    print(f"  去重前文档={kb_stats['docs_before_dedup']} 精确重复={kb_stats['exact_duplicates']} "
          f"近重复对={kb_stats['near_duplicate_pairs']} 近重复剔除={kb_stats['near_duplicates_dropped']} "
          f"去重后={kb_stats['docs_after_dedup']}")

    if kb_stats["docs_after_dedup"] < 100:
        print("[中止] 知识库去重后文档数过少，疑似数据异常，请检查 data/ 目录。")
        return 3

    # ---- 3. 评测集审计（只读）
    print("\n[2/5] 评测集只读审计 …")
    eval_audit = audit_eval_sets(kb_docs) if not args.skip_eval_overlap else {"files": {}, "skipped": True}
    eval_total = 0
    for key, info in eval_audit.get("files", {}).items():
        print(f"  [{key}] {info['file']}")
        print(f"    记录数={info['records']} 空记录={info['empty_records']} "
              f"问题数={info.get('questions_count', 0)} 多轮轮次={info['turns']}")
        print(f"    字段={info['fields']}")
        print(f"    与知识库精确重合={info['exact_overlap_with_kb']} "
              f"近重复(前2000采样)={info['near_overlap_with_kb_sample2000']}")
        if key != "medical_inquiry":
            eval_total += info["records"]
        else:
            eval_total += info["records"]

    total_all = kb_stats["docs_after_dedup"] + eval_total
    print(f"\n  知识库去重后={kb_stats['docs_after_dedup']} 评测集记录(含多轮记录数)={eval_total} "
          f"合计={total_all}")
    if total_all < DATA_5K_THRESHOLD:
        print(f"[中止] 去重记录总数 {total_all} < {DATA_5K_THRESHOLD}，未达到作业数据量要求。")
        return 4
    print(f"  已满足 {DATA_5K_THRESHOLD} 条数据量要求。")

    results_dir = RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    audit_out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "kb_stats": kb_stats,
        "eval_files": {k: {kk: vv for kk, vv in v.items() if kk != "questions"}
                       for k, v in eval_audit.get("files", {}).items()},
        "total_dedup_records": total_all,
        "threshold": DATA_5K_THRESHOLD,
    }
    with (results_dir / "data_audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit_out, f, ensure_ascii=False, indent=2, default=str)
    print(f"  审计结果已保存：{results_dir / 'data_audit.json'}")

    if args.audit_only:
        print("\n--audit-only 已指定，跳过索引构建。")
        return 0

    # ---- 4. 分块
    print("\n[3/5] 使用 bge-m3 tokenizer 分块 …")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path(CHUNK_TOKENIZER))
    chunks, chunk_stats = build_chunks(kb_docs, tokenizer)
    print(f"  文档={chunk_stats['docs']} 跳过文档={chunk_stats['skipped_docs']} "
          f"chunk={chunk_stats['chunks']} 平均token={chunk_stats['avg_tokens']} "
          f"最大={chunk_stats['max_tokens']} 最小={chunk_stats['min_tokens']}")
    if chunk_stats["chunks"] < 1000:
        print("[中止] chunk 数异常偏少（<1000），请检查分块逻辑或数据。")
        return 5
    if chunk_stats["max_tokens"] > CHUNK_SIZE:
        print(f"[中止] 存在超过 {CHUNK_SIZE} token 的 chunk，分块逻辑异常。")
        return 6

    # ---- 5. 建索引
    groups = ["main", "ablation"] if args.group == "both" else [args.group]
    for group in groups:
        print("\n" + "-" * 78)
        cfg = EMBED_CONFIG[group]
        print(f"[索引组：{group}] 模型={cfg['model']} 目录={CHROMA_DIR / cfg['chroma_subdir']}")

        shard_mode = args.shards > 1 or args.merge_shards
        if not args.rebuild and not shard_mode:
            ok, reason = manifest_matches(group)
            if ok:
                print(f"  {reason}，跳过重建（如需强制重建请加 --rebuild）")
                continue
            print(f"  manifest 未命中：{reason} → 开始构建")

        if args.merge_shards:
            info = merge_shards(group, chunks, args.batch_size)
            if info["collection_count"] != len(chunks):
                print(f"  [错误] 集合内数量 {info['collection_count']} != chunk 数 {len(chunks)}")
                return 7
            mp = save_manifest(group, chunks, info)
            print(f"  合并完成：chunk={info['collection_count']} dim={info['embedding_dim']} "
                  f"向量化耗时={info['encode_seconds']}s")
            print(f"  manifest：{mp}")
            continue

        if args.shards > 1:
            if not (0 <= args.shard_index < args.shards):
                print(f"  [错误] --shards={args.shards} 时需指定 0..{args.shards - 1} 之间的 --shard-index")
                return 8
            build_shard(group, chunks, args.batch_size, args.threads, args.shard_index, args.shards)
            continue

        info = build_index(group, chunks, args.batch_size, args.threads)
        if info["collection_count"] != len(chunks):
            print(f"  [错误] 集合内数量 {info['collection_count']} != chunk 数 {len(chunks)}")
            return 7
        mp = save_manifest(group, chunks, info)
        print(f"  完成：chunk={info['collection_count']} dim={info['embedding_dim']} "
              f"向量化耗时={info['encode_seconds']}s")
        print(f"  manifest：{mp}")

    print("\n全部完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
