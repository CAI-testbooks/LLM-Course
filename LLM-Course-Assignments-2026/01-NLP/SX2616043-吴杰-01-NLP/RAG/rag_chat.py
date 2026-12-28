# -*- coding: utf-8 -*-
"""RAG 问答核心：检索 + DeepSeek 生成 + 引用校验 + 多轮历史截断。

对外可复用接口：
    chat = ECGRAGChat(group="main", top_k=4)
    result = chat.answer(question="...", history=[...], use_rag=True, group="main")

返回结构：
    {
      "answer": str,            # 模型回答（可能含固定拒答文本）
      "sources": [...],         # 本次真实检索到的英文 chunk（含编号/来源/原文）
      "cited": [1, 2],          # 合法引用编号
      "warnings": [...],        # 引用缺失/越界等警告
      "refused": bool,          # 是否命中固定拒答文本
      "prompt_tokens_est": int, # 本地 tokenizer 估算
      "usage": {...},           # API 真实 token 用量（若可用）
      "model_id": str, "group": str, "use_rag": bool, "retrieval_mode": str
    }

"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

from config import (
    ANTHROPIC_BASE_URL,
    API_BASE_URL,
    CACHE_DIR,
    CHROMA_DIR,
    DEFAULT_MODEL_ID,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K,
    EMBED_CONFIG,
    HISTORY_QUERY,
    LLM_PROVIDER,
    MAX_NEW_TOKENS,
    PROMPT_TOKEN_BUDGET,
    QUERY_EXPANSION,
    REASONING_EFFORT,
    REFUSAL_SENTENCE,
    REFUSAL_TEXT,
    STRICT_CITATIONS,
    TEMPERATURE,
    model_path,
)
from query_expand import expand_query

# --------------------------------------------------------------------------- 固定 Prompt
RAG_PROMPT_TEMPLATE = """你是心电专科问答助手。
你只能根据下面给出的参考资料回答用户问题，参考资料是英文临床心电病历文本。
要求：
1. 使用中文回答用户；
2. 如果参考资料没有相关信息，直接回复【我无法回答该问题，现有资料没有相关内容】，禁止编造；
3. 回答末尾附上引用的来源片段编号，格式：【引用：#1 / #2】；
4. 不要输出和问题无关的内容。

参考资料：
{context}

对话历史：
{chat_history}

用户问题：
{question}"""

# 引用约束版 RAG Prompt：只允许引用回答中实际用到的片段，避免把 4 条资料全部列上
RAG_PROMPT_TEMPLATE_CITATION = """你是心电专科问答助手。
你只能根据下面给出的参考资料回答用户问题，参考资料是英文临床心电病历文本。
要求：
1. 使用中文回答用户；
2. 如果参考资料没有相关信息，直接回复【我无法回答该问题，现有资料没有相关内容】，禁止编造；
3. 回答末尾只列出直接支持你回答中具体结论的来源片段编号，格式：【引用：#1 / #2】；没有被回答实际使用的片段不要列入，不要为了凑数引用全部资料；
4. 不要输出和问题无关的内容。

参考资料：
{context}

对话历史：
{chat_history}

用户问题：
{question}"""

# 基线组专用 Prompt（与 RAG 模板完全独立，不共享检索内容）
BASELINE_PROMPT_TEMPLATE = """你是心电专科问答助手，请直接用中文回答用户的问题。
要求：
1. 回答准确、简洁，符合临床常识；
2. 如果不确定，请明确说明“不确定”，不要编造具体检查数值或文献；
3. 不要输出和问题无关的内容。

对话历史：
{chat_history}

用户问题：
{question}"""

CITATION_RE = re.compile(r"【\s*引用\s*[:：]\s*([^】]*)】")
CITATION_NUM_RE = re.compile(r"[#＃]\s*(\d+)")

SYSTEM_ROLE = "你是一名严谨的心电专科问答助手。"


class IndexMissingError(RuntimeError):
    pass


# --------------------------------------------------------------------------- 模型客户端
class DeepSeekClient:
    """DeepSeek 官方 API 客户端（OpenAI 兼容协议）。"""

    def __init__(self, model_id: str | None = None, verbose: bool = True):
        try:
            from openai import OpenAI
        except ImportError as exc:  # noqa: F841
            raise RuntimeError("缺少 openai 依赖，请执行：pip install openai") from exc

        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "未检测到环境变量 DEEPSEEK_API_KEY。\n"
                "请先设置密钥后重试（PowerShell）：\n"
                "  $env:DEEPSEEK_API_KEY = \"你的密钥\""
            )

        base_url = os.environ.get("DEEPSEEK_BASE_URL", API_BASE_URL).strip()
        self.model_id = model_id or os.environ.get("DEEPSEEK_MODEL_ID", DEFAULT_MODEL_ID).strip()
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.base_url = base_url
        self.api_key = api_key
        self.reasoning_effort = os.environ.get("RAG_REASONING_EFFORT", REASONING_EFFORT).strip()
        self.context_window = 32768   # 探测失败时的保守缺省
        self.max_output_tokens = 8192
        self._probe_model(verbose)

        # 设备与量化信息（本项目为 API 推理，无本地权重）
        self.device = "remote-api"
        self.quantization = "none (API 推理，本地不加载权重)"

    def _probe_model(self, verbose: bool) -> None:
        """读取模型真实上下文长度：先试 SDK，再用原始 HTTP 兜底。"""
        try:
            models = self.client.models.list()
            for m in models.data:
                if m.id == self.model_id:
                    cw = getattr(m, "context_window", None)
                    if cw:
                        self.context_window = int(cw)
                    mo = getattr(m, "max_output_tokens", None)
                    if mo:
                        self.max_output_tokens = int(mo)
                    if verbose:
                        print(f"[LLM] model_id={self.model_id} context_window={self.context_window} "
                              f"max_output_tokens={self.max_output_tokens} base_url={self.base_url}")
                    return
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[警告] SDK 读取模型信息失败：{exc}")

        # 兜底：直接请求 /models 原始 JSON（SDK 可能丢弃非标准字段）
        try:
            import json as _json
            import urllib.request

            req = urllib.request.Request(
                self.base_url.rstrip("/") + "/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = _json.loads(resp.read().decode("utf-8"))
            for item in payload.get("data", []):
                if item.get("id") == self.model_id:
                    self.context_window = int(item.get("context_window") or self.context_window)
                    self.max_output_tokens = int(item.get("max_output_tokens") or self.max_output_tokens)
                    break
            if verbose:
                print(f"[LLM] model_id={self.model_id} context_window={self.context_window} "
                      f"max_output_tokens={self.max_output_tokens} base_url={self.base_url}")
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[警告] 无法读取模型信息（{exc}），使用保守上下文 {self.context_window}")

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS,
                 temperature: float = TEMPERATURE, retries: int = 3) -> tuple[str, dict]:
        last_err = None
        for attempt in range(retries):
            try:
                t0 = time.time()
                resp = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": SYSTEM_ROLE},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_new_tokens,
                    reasoning_effort=self.reasoning_effort,
                    stream=False,
                )
                text = (resp.choices[0].message.content or "").strip()
                usage = {
                    "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
                    "completion_tokens": getattr(resp.usage, "completion_tokens", None),
                    "finish_reason": getattr(resp.choices[0], "finish_reason", None),
                    "latency_s": round(time.time() - t0, 2),
                }
                if usage["finish_reason"] == "length":
                    usage["warning"] = "输出被 max_tokens 截断（推理模型推理 token 可能占满预算）"
                return text, usage
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(2 + attempt * 3)
        raise RuntimeError(f"调用 DeepSeek API 失败：{last_err}")


class AnthropicClient:
    """Anthropic Messages 协议客户端（DeepSeek 的 /anthropic 兼容端点）。

    与 DeepSeekClient 暴露相同的 generate / model_id / context_window 属性，
    上层检索与评估代码无需区分后端。
    """

    def __init__(self, model_id: str | None = None, verbose: bool = True):
        api_key = (os.environ.get("ANTHROPIC_AUTH_TOKEN")
                   or os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError(
                "未检测到 ANTHROPIC_AUTH_TOKEN / ANTHROPIC_API_KEY。\n"
                "请先设置密钥，或改用 DeepSeek OpenAI 兼容接口（DEEPSEEK_API_KEY）。"
            )
        self.api_key = api_key
        self.base_url = ANTHROPIC_BASE_URL.rstrip("/")
        self.model_id = (model_id or os.environ.get("DEEPSEEK_MODEL_ID")
                         or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODEL_ID).strip()
        self.context_window = int(os.environ.get("RAG_CONTEXT_WINDOW", "1048576"))
        self.max_output_tokens = int(os.environ.get("RAG_MAX_OUTPUT_TOKENS", "8192"))
        self.device = "remote-api"
        self.quantization = "none (API 推理，本地不加载权重)"
        # QA 场景关闭思维链：减少延迟，避免推理 token 挤占输出预算
        self.thinking = os.environ.get("RAG_THINKING", "disabled").strip().lower()
        if verbose:
            print(f"[LLM] protocol=anthropic model_id={self.model_id} "
                  f"context_window={self.context_window} max_output_tokens={self.max_output_tokens} "
                  f"thinking={self.thinking} base_url={self.base_url}")

    def _post(self, payload: dict, timeout: int = 180) -> dict:
        import json as _json
        import urllib.error
        import urllib.request

        body = _json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/messages", data=body, method="POST",
            headers={
                "content-type": "application/json",
                "x-api-key": self.api_key,
                "authorization": f"Bearer {self.api_key}",
                "anthropic-version": "2023-06-01",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return _json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS,
                 temperature: float = TEMPERATURE, retries: int = 3) -> tuple[str, dict]:
        last_err = None
        payload = {
            "model": self.model_id,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "system": SYSTEM_ROLE,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.thinking == "disabled":
            payload["thinking"] = {"type": "disabled"}
        for attempt in range(retries):
            try:
                t0 = time.time()
                resp = self._post(payload)
                blocks = resp.get("content", []) or []
                text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
                usage = resp.get("usage", {}) or {}
                out = {
                    "prompt_tokens": usage.get("input_tokens"),
                    "completion_tokens": usage.get("output_tokens"),
                    "finish_reason": resp.get("stop_reason"),
                    "latency_s": round(time.time() - t0, 2),
                }
                if resp.get("stop_reason") == "max_tokens":
                    out["warning"] = "输出被 max_tokens 截断"
                return text, out
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(2 + attempt * 3)
        raise RuntimeError(f"调用 Anthropic 兼容 API 失败：{last_err}")


def create_llm_client(verbose: bool = True):
    """按环境变量选择生成后端：deepseek（OpenAI 兼容）/ anthropic / auto。"""
    provider = LLM_PROVIDER
    has_ds = bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())
    has_an = bool((os.environ.get("ANTHROPIC_AUTH_TOKEN")
                   or os.environ.get("ANTHROPIC_API_KEY") or "").strip())
    if provider == "anthropic" or (provider == "auto" and has_an and not has_ds):
        return AnthropicClient(verbose=verbose)
    return DeepSeekClient(verbose=verbose)


# --------------------------------------------------------------------------- 检索器
def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    """独立分组的向量检索器（每组独立 Chroma 目录与集合，禁止混用）。"""

    def __init__(self, group: str = "main", verbose: bool = True):
        if group not in EMBED_CONFIG:
            raise ValueError(f"未知检索组：{group}（可选 main / ablation）")
        self.group = group
        self.cfg = EMBED_CONFIG[group]
        self.persist_dir = CHROMA_DIR / self.cfg["chroma_subdir"]
        manifest = self.persist_dir / "manifest.json"
        if not manifest.exists():
            raise IndexMissingError(
                f"未找到索引：{manifest}\n"
                f"修复：python data_preprocess.py --group {group if group != 'main' else 'main'}\n"
                f"（两个索引都要时用：python data_preprocess.py --group both）"
            )

        import chromadb

        # Chroma 为主索引；若当前 chromadb 版本无法打开已持久化的 HNSW 段
        # （例如换机器后索引文件与运行时版本不匹配），自动回退到分片向量矩阵。
        self.backend = "chroma"
        self.client = None
        self.collection = None
        try:
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))
            self.collection = self.client.get_collection(self.cfg["collection"])
            self.collection_count = self.collection.count()
        except Exception as exc:  # noqa: BLE001
            self.backend = "shards"
            self._shard_error = str(exc)
            try:
                if self.client is not None:
                    self.client.close()
            except Exception:  # noqa: BLE001
                pass

        from sentence_transformers import SentenceTransformer

        self.embed_model_name = self.cfg["model"]
        self.model = SentenceTransformer(model_path(self.embed_model_name), device="cpu")
        self.model.max_seq_length = 512
        self.device = "cpu"
        self._bm25 = None
        self._bm25_meta = None
        self._shard_emb = None
        self._shard_chunks = None
        if self.backend == "shards":
            self._load_shards()
        if verbose:
            print(f"[检索] group={group} model={self.embed_model_name} device=cpu "
                  f"backend={self.backend} chunks={self.collection_count} path={self.persist_dir}")
            if self.backend == "shards":
                print(f"[检索] Chroma 索引不可用，已回退到分片向量（精确余弦）：{self._shard_error[:160]}")

    # ---------- 回退后端：从 emb_shards + chunks.pkl 加载
    def _load_shards(self) -> None:
        import pickle

        import numpy as np

        chunks_file = self.persist_dir / "chunks.pkl"
        shard_dir = self.persist_dir / "emb_shards"
        shards = sorted(shard_dir.glob("shard_*.npy"))
        full_emb = self.persist_dir / "embeddings.npy"
        if not chunks_file.exists() or (not shards and not full_emb.exists()):
            raise IndexMissingError(
                f"Chroma 索引无法打开，且缺少回退数据：{chunks_file} / {shard_dir} / {full_emb}\n"
                f"修复：python data_preprocess.py --group {self.group} --rebuild"
            )
        with chunks_file.open("rb") as f:
            chunks = pickle.load(f)
        dim = int(self.model.get_embedding_dimension()) if hasattr(self.model, "get_embedding_dimension") \
            else int(self.model.get_sentence_embedding_dimension())
        if shards:
            emb = np.zeros((len(chunks), dim), dtype=np.float32)
            for i, p in enumerate(shards):
                arr = np.load(p)
                idx = np.arange(i, len(chunks), len(shards))
                if arr.shape[0] != len(idx):
                    raise IndexMissingError(f"分片 {p.name} 行数 {arr.shape[0]} 与 chunk 数 {len(idx)} 不一致")
                emb[idx] = arr
        else:
            emb = np.load(full_emb)
        if emb.shape[0] != len(chunks):
            raise IndexMissingError(
                f"回退向量行数 {emb.shape[0]} 与 chunk 数 {len(chunks)} 不一致，请重建索引")
        self._shard_emb = emb
        self._shard_chunks = chunks
        self.collection_count = len(chunks)

    @staticmethod
    def _chunk_row(c: dict) -> dict:
        return {
            "chunk_id": c.get("chunk_id", ""),
            "text": c.get("text", ""),
            "metadata": {
                "source_file": c.get("source_file", ""),
                "source_index": c.get("source_index"),
                "chunk_index": c.get("chunk_index"),
                "field_type": c.get("field_type", ""),
                "start_char": c.get("start_char"),
                "end_char": c.get("end_char"),
                "token_count": c.get("token_count"),
            },
        }

    # ---------- 稠密检索
    def _encode(self, question: str):
        prefix = self.cfg.get("query_instruction", "") or ""
        return self.model.encode([prefix + question], normalize_embeddings=True,
                                 convert_to_numpy=True)[0]

    def dense_search(self, question: str, top_k: int, expand: bool = False) -> list[dict]:
        if expand:
            question = expand_query(question)[0]
        if self.backend == "shards":
            import numpy as np

            q = self._encode(question)
            scores = self._shard_emb @ q
            k = min(max(int(top_k), 1), len(scores))
            idx = np.argpartition(-scores, k - 1)[:k]
            idx = idx[np.argsort(-scores[idx])]
            return [{**self._chunk_row(self._shard_chunks[i]), "dense_score": float(scores[i])}
                    for i in idx]
        emb = self._encode(question)
        res = self.collection.query(
            query_embeddings=[emb.tolist()],
            n_results=max(top_k, 1),
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for i in range(len(res["ids"][0])):
            out.append({
                "chunk_id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "metadata": dict(res["metadatas"][0][i]),
                "dense_score": float(1.0 - res["distances"][0][i]),
            })
        return out

    # ---------- BM25（英文 chunk 词汇级稀疏检索）
    def _load_bm25(self):
        if self._bm25 is not None:
            return self._bm25, self._bm25_meta
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError("混合检索需要 rank_bm25，请执行：pip install rank_bm25") from exc

        cache_file = CACHE_DIR / f"bm25_{self.group}.pkl"
        manifest_mtime = (self.persist_dir / "manifest.json").stat().st_mtime
        if cache_file.exists():
            try:
                with cache_file.open("rb") as f:
                    payload = pickle.load(f)
                if payload.get("mtime") == manifest_mtime:
                    self._bm25 = payload["bm25"]
                    self._bm25_meta = payload["meta"]
                    return self._bm25, self._bm25_meta
            except Exception:  # noqa: BLE001
                pass

        if self.backend == "shards":
            meta = [{"chunk_id": c.get("chunk_id", ""), "text": c.get("text", ""),
                     "metadata": self._chunk_row(c)["metadata"]}
                    for c in self._shard_chunks]
            docs = [m["text"] for m in meta]
        else:
            total = self.collection.count()
            # 分页取回：一次 get(limit=33762) 会超过 SQLite 变量上限，按 5000 分页
            ids, docs, metas = [], [], []
            page = 5000
            for offset in range(0, total, page):
                part = self.collection.get(include=["documents", "metadatas"],
                                           limit=min(page, total - offset), offset=offset)
                ids.extend(part["ids"])
                docs.extend(part["documents"])
                metas.extend(part["metadatas"])
            meta = [{"chunk_id": i, "text": d, "metadata": dict(m)}
                    for i, d, m in zip(ids, docs, metas)]
        bm25 = BM25Okapi([_tokenize(d) for d in docs])
        self._bm25, self._bm25_meta = bm25, meta
        try:
            with cache_file.open("wb") as f:
                pickle.dump({"mtime": manifest_mtime, "bm25": bm25, "meta": meta}, f)
        except Exception:  # noqa: BLE001
            pass
        return bm25, meta

    def bm25_search(self, question: str, top_k: int, expand: bool = False) -> list[dict]:
        bm25, meta = self._load_bm25()
        # 中文 query 与英文语料没有词汇重叠；扩展后的英文术语才能产生 BM25 词项命中
        if expand:
            question = expand_query(question)[0]
        tokens = _tokenize(question)
        if not tokens:  # 纯中文查询与英文语料没有词汇重叠，稀疏通道不参与
            return []
        scores = bm25.get_scores(tokens)
        best = max(scores) if len(scores) else 0.0
        if best <= 0:  # 没有任何词项命中，避免返回索引中最前面的任意文档
            return []
        idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [{**dict(meta[i]), "bm25_score": float(scores[i])}
                for i in idx if scores[i] > 0]

    # ---------- 混合检索（RRF 融合）
    def hybrid_search(self, question: str, top_k: int, pool: int = 20,
                      expand: bool = False) -> list[dict]:
        if expand:
            question = expand_query(question)[0]
        dense = self.dense_search(question, pool)
        sparse = self.bm25_search(question, pool)
        k = 60
        fused: dict[str, dict] = {}
        for rank, item in enumerate(dense):
            rec = fused.setdefault(item["chunk_id"], {**item, "rrf": 0.0})
            rec["rrf"] += 1.0 / (k + rank + 1)
        for rank, item in enumerate(sparse):
            rec = fused.setdefault(item["chunk_id"], {**item, "rrf": 0.0})
            rec["rrf"] += 1.0 / (k + rank + 1)
        ordered = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)[:top_k]
        for o in ordered:
            o.setdefault("dense_score", 0.0)
        return ordered

    # ---------- MMR 去冗余
    def mmr_search(self, question: str, top_k: int, pool: int = 20, lam: float = 0.7,
                   expand: bool = False) -> list[dict]:
        if expand:
            question = expand_query(question)[0]
        cand = self.dense_search(question, pool)
        embs = [self.model.encode([c["text"]], normalize_embeddings=True)[0] for c in cand]
        import numpy as np
        q = self._encode(question)
        sims = [float(np.dot(q, e)) for e in embs]
        selected: list[int] = []
        while len(selected) < min(top_k, len(cand)):
            best, best_score = None, -1e9
            for i in range(len(cand)):
                if i in selected:
                    continue
                redundancy = max((float(np.dot(embs[i], embs[j])) for j in selected), default=0.0)
                score = lam * sims[i] - (1 - lam) * redundancy
                if score > best_score:
                    best, best_score = i, score
            selected.append(best)
            cand[best]["mmr_score"] = best_score
        return [cand[i] for i in selected]

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K, mode: str = "dense",
                 expand: bool = False) -> list[dict]:
        if mode == "dense":
            return self.dense_search(question, top_k, expand=expand)
        if mode == "hybrid":
            return self.hybrid_search(question, top_k, expand=expand)
        if mode == "mmr":
            return self.mmr_search(question, top_k, expand=expand)
        raise ValueError(f"未知检索模式：{mode}（可选 dense / hybrid / mmr）")


# --------------------------------------------------------------------------- 对话主体
def _last_user_message(history) -> str:
    """取历史中最后一条用户消息；没有则返回空串。"""
    last = ""
    for item in history or []:
        if isinstance(item, dict):
            role, content = item.get("role", "user"), item.get("content", "")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            role, content = item[0], item[1]
        else:
            continue
        if str(role) in ("user", "human", "用户") and str(content).strip():
            last = str(content).strip()
    return last


def _history_to_text(history) -> str:
    if not history:
        return "（无）"
    lines = []
    for item in history:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            role, content = ("assistant" if item[0] in ("assistant", "bot") else "user"), item[1]
        else:
            continue
        who = "用户" if role in ("user", "human", "用户") else "助手"
        lines.append(f"{who}：{content}")
    return "\n".join(lines) if lines else "（无）"


class ECGRAGChat:
    """检索增强问答会话。Embedding 与 LLM 分别初始化、分别记录设备。"""

    def __init__(self, group: str = "main", top_k: int = DEFAULT_TOP_K,
                 retrieval_mode: str = DEFAULT_RETRIEVAL_MODE, load_llm: bool = True,
                 verbose: bool = True, use_query_expansion: bool | None = None,
                 strict_citations: bool | None = None,
                 use_history_query: bool | None = None):
        from transformers import AutoTokenizer

        self.top_k = top_k
        self.retrieval_mode = retrieval_mode
        self.group = group
        self.verbose = verbose
        self.use_query_expansion = (QUERY_EXPANSION if use_query_expansion is None
                                    else bool(use_query_expansion))
        self.strict_citations = (STRICT_CITATIONS if strict_citations is None
                                 else bool(strict_citations))
        self.use_history_query = (HISTORY_QUERY if use_history_query is None
                                  else bool(use_history_query))
        self._retrievers: dict[str, Retriever] = {}
        self._llm: DeepSeekClient | AnthropicClient | None = None
        # 评测并发时保护 CPU 编码与 Chroma 查询（LLM 调用本身可并发）
        import threading
        self._retrieval_lock = threading.RLock()

        # tokenizer 用于历史截断计数（bge-m3 与目标模型分词粒度不同，故留安全系数）
        self.tokenizer = AutoTokenizer.from_pretrained(model_path(EMBED_CONFIG["main"]["model"]))
        self.safety_factor = 1.15

        # 记录设备
        self.embed_device = "cpu"
        self.llm_device = "remote-api"
        retriever = self.get_retriever(group)
        if verbose:
            print(f"[初始化] embedding 设备=cpu；LLM 设备={self.llm_device}（API 推理，本地无权重）")

        if load_llm:
            self._llm = create_llm_client(verbose=verbose)

    # ---------- 懒加载不同分组的检索器（两组模型维度不同，绝不能混用）
    def get_retriever(self, group: str) -> Retriever:
        with self._retrieval_lock:
            if group not in self._retrievers:
                self._retrievers[group] = Retriever(group, verbose=self.verbose)
            return self._retrievers[group]

    @property
    def llm(self) -> DeepSeekClient | AnthropicClient:
        if self._llm is None:
            self._llm = create_llm_client(verbose=self.verbose)
        return self._llm

    # ---------- token 计数与历史裁剪
    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return int(len(ids) * self.safety_factor)

    def build_context(self, sources: list[dict]) -> str:
        blocks = []
        for i, s in enumerate(sources, start=1):
            blocks.append(f"# {i}\n{s['text']}")
        return "\n\n".join(blocks) if blocks else "（无参考资料）"

    def _truncate_history(self, history, budget_tokens: int) -> tuple[list, str]:
        """从最旧历史开始裁剪，保证不超出预算；保留最近对话与最新问题。"""
        items = list(history or [])
        # 归一化为 (role, content) 列表
        norm = []
        for it in items:
            if isinstance(it, dict):
                role = it.get("role", "user")
                content = it.get("content", "")
            elif isinstance(it, (list, tuple)) and len(it) == 2:
                role, content = it[0], it[1]
            else:
                continue
            norm.append({"role": "user" if str(role) in ("user", "human", "用户") else "assistant",
                         "content": str(content)})

        while norm and self.count_tokens(_history_to_text(norm)) > budget_tokens:
            dropped = norm.pop(0)
            if self.verbose:
                print(f"[截断] 丢弃最旧历史（{dropped['role']}，"
                      f"{len(dropped['content'])} 字）以满足 token 预算")
        return norm, _history_to_text(norm)

    # ---------- 主接口
    def answer(self, question: str, history=None, use_rag: bool = True,
               group: str | None = None, top_k: int | None = None,
               retrieval_mode: str | None = None,
               max_new_tokens: int = MAX_NEW_TOKENS,
               generate_fn=None, use_query_expansion: bool | None = None,
               strict_citations: bool | None = None,
               use_history_query: bool | None = None) -> dict:
        question = (question or "").strip()
        expand = (self.use_query_expansion if use_query_expansion is None
                  else bool(use_query_expansion))
        strict_cite = (self.strict_citations if strict_citations is None
                       else bool(strict_citations))
        hist_query = (self.use_history_query if use_history_query is None
                      else bool(use_history_query))
        if not question:
            return {"answer": "请输入有效问题后再发送。", "sources": [], "cited": [],
                    "warnings": ["空输入，未触发检索"], "refused": False,
                    "prompt_tokens_est": 0, "usage": {}, "model_id": self.llm.model_id if self._llm else "",
                    "group": group or self.group, "use_rag": use_rag,
                    "retrieval_mode": retrieval_mode or self.retrieval_mode,
                    "strict_citations": bool(use_rag and strict_cite),
                    "history_query": False,
                    "query_expansion": {"enabled": bool(use_rag and expand), "matched": [],
                                        "query": question}}

        group = group or self.group
        top_k = int(top_k or self.top_k)
        mode = retrieval_mode or self.retrieval_mode
        warnings: list[str] = []
        sources: list[dict] = []

        expanded_query, expansion_hits = question, []
        if use_rag and expand:
            expanded_query, expansion_hits = expand_query(question)
        history_used = False
        if use_rag and hist_query:
            prev_user = _last_user_message(history)
            if prev_user and prev_user != question:
                expanded_query = f"{prev_user}\n{expanded_query}"
                history_used = True

        if use_rag:
            retriever = self.get_retriever(group)
            with self._retrieval_lock:
                rows = retriever.retrieve(expanded_query, top_k=top_k, mode=mode)
            for i, r in enumerate(rows, start=1):
                meta = r.get("metadata", {})
                sources.append({
                    "index": i,
                    "chunk_id": r.get("chunk_id", ""),
                    "text": r.get("text", ""),
                    "source_file": meta.get("source_file", ""),
                    "source_index": meta.get("source_index"),
                    "chunk_index": meta.get("chunk_index"),
                    "field_type": meta.get("field_type", ""),
                    "score": round(float(r.get("rrf", r.get("dense_score", r.get("mmr_score", 0.0)))), 4),
                })
            if not sources:
                warnings.append("未检索到任何 chunk")

        context = self.build_context(sources)

        # 预算：min(主动限制, 模型真实上下文 - 输出预留)
        budget_total = min(PROMPT_TOKEN_BUDGET, self.llm.context_window - max_new_tokens - 128)
        budget_total = max(512, budget_total)
        fixed_tokens = self.count_tokens(question) + self.count_tokens(context) + 260  # 模板开销
        history_budget = max(0, budget_total - fixed_tokens)
        trimmed_history, history_text = self._truncate_history(history, history_budget)
        if len(trimmed_history) < len(list(history or [])):
            warnings.append(f"历史已截断：{len(list(history or []))} → {len(trimmed_history)} 条")

        if use_rag:
            template = RAG_PROMPT_TEMPLATE_CITATION if strict_cite else RAG_PROMPT_TEMPLATE
        else:
            template = BASELINE_PROMPT_TEMPLATE
        prompt = template.format(
            context=context,
            chat_history=history_text,
            question=question,
        )
        prompt_tokens_est = self.count_tokens(prompt)
        if prompt_tokens_est > self.llm.context_window - max_new_tokens:
            warnings.append(f"Prompt 估算 {prompt_tokens_est} 超过上下文预算，已触发保护")

        # generate_fn 允许调用方注入带磁盘缓存的生成函数（评估流程使用）
        if generate_fn is not None:
            text, usage = generate_fn(prompt, max_new_tokens=max_new_tokens)
        else:
            text, usage = self.llm.generate(prompt, max_new_tokens=max_new_tokens)
        refused = REFUSAL_TEXT in text
        cited, bad = self._parse_citations(text, len(sources))
        if bad:
            warnings.append(f"引用编号越界或无效：{bad}（已忽略，不伪造来源）")
        if use_rag and not refused and sources and not cited:
            warnings.append("回答未包含任何有效引用编号")

        return {
            "answer": text,
            "sources": sources,
            "cited": cited,
            "warnings": warnings,
            "refused": refused,
            "prompt_tokens_est": prompt_tokens_est,
            "usage": usage,
            "model_id": self.llm.model_id,
            "group": group,
            "use_rag": use_rag,
            "retrieval_mode": mode,
            "strict_citations": bool(use_rag and strict_cite),
            "history_query": bool(use_rag and hist_query and history_used),
            "query_expansion": {
                "enabled": bool(use_rag and expand),
                "matched": [{"zh": h["zh"], "en": h["en"]} for h in expansion_hits],
                "query": expanded_query,
            },
        }

    @staticmethod
    def _parse_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
        cited: list[int] = []
        invalid: list[int] = []
        for block in CITATION_RE.findall(text or ""):
            for num in CITATION_NUM_RE.findall(block):
                n = int(num)
                if 1 <= n <= n_sources:
                    if n not in cited:
                        cited.append(n)
                elif n not in invalid:
                    invalid.append(n)
        return cited, invalid


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="ECG 心电专科 RAG 问答（检索 + DeepSeek 生成 + 引用校验）",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--question", type=str, default=None, help="单次提问（不填则进入交互模式）")
    parser.add_argument("--group", choices=["main", "ablation"], default="main",
                        help="main=bge-m3 主索引；ablation=bge-small-zh 消融索引")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="检索条数，默认 4")
    parser.add_argument("--mode", choices=["dense", "hybrid", "mmr"],
                        default=DEFAULT_RETRIEVAL_MODE,
                        help="检索模式：hybrid(默认, RRF+BM25) / dense / mmr")
    parser.add_argument("--no-rag", action="store_true", help="基线模式：不检索直接回答")
    parser.add_argument("--no-expand", action="store_true",
                        help="关闭中英术语扩展（只用原始中文 query 检索，供对照）")
    parser.add_argument("--no-strict-citations", action="store_true",
                        help="使用旧版引用要求（不限制只引用实际用到的片段）")
    parser.add_argument("--no-history-query", action="store_true",
                        help="关闭多轮检索上下文（多轮问询只检索最新问题）")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS, help="生成最大 token")
    parser.add_argument("--retrieval-only", action="store_true", help="只检索并打印 chunk，不调用 LLM")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    args = parser.parse_args(argv)

    try:
        chat = ECGRAGChat(group=args.group, top_k=args.top_k, retrieval_mode=args.mode,
                          load_llm=not args.retrieval_only,
                          use_query_expansion=not args.no_expand,
                          strict_citations=not args.no_strict_citations,
                          use_history_query=(HISTORY_QUERY
                                             and not args.no_history_query))
    except IndexMissingError as exc:
        print(f"[错误] {exc}")
        return 2

    def run(question: str, history=None):
        if args.retrieval_only:
            rows = chat.get_retriever(args.group).retrieve(
                question, args.top_k, args.mode, expand=not args.no_expand)
            for i, r in enumerate(rows, start=1):
                print(f"\n#{i} chunk_id={r['chunk_id']}")
                print("  metadata:", json.dumps(r["metadata"], ensure_ascii=False))
                print("  text:", r["text"][:1200])
            return {"sources": rows}
        result = chat.answer(question, history=history, use_rag=not args.no_rag,
                             group=args.group, top_k=args.top_k,
                             retrieval_mode=args.mode, max_new_tokens=args.max_new_tokens)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return result
        print("\n助手：", result["answer"])
        print(f"\n[token] 估算 prompt={result['prompt_tokens_est']} usage={result['usage']}")
        if result["warnings"]:
            print("[警告]", "；".join(result["warnings"]))
        if result["sources"]:
            print(f"\n[引用来源] 共 {len(result['sources'])} 条，合法引用编号：{result['cited']}")
            for s in result["sources"]:
                print(f"  #{s['index']} {s['chunk_id']} | {s['source_file']} "
                      f"record={s['source_index']} chunk={s['chunk_index']} score={s['score']}")
                print("     " + s["text"][:500].replace("\n", " "))
        return result

    if args.question:
        run(args.question)
        return 0

    print("交互模式：输入问题回车；输入 :q 退出；:reset 清空历史。")
    history = []
    while True:
        try:
            q = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            print("请输入有效问题。")
            continue
        if q == ":q":
            break
        if q == ":reset":
            history = []
            print("（历史已清空）")
            continue
        try:
            result = run(q, history=history)
        except Exception as exc:  # noqa: BLE001
            print(f"[错误] {exc}")
            continue
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": result["answer"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
