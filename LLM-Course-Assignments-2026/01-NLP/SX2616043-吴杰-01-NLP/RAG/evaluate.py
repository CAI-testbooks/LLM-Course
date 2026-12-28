# -*- coding: utf-8 -*-
"""评估脚本：Baseline / RAG-v1 / RAG-v2 / Ablation 对比。

流程：
  1. 只读加载四份评测集，构建测试单元（多轮数据按轮次展开，只用此前历史）
  2. 英文问题用固定 Prompt 翻译为中文（缓存到 cache/translate/，翻译阶段看不到答案）
  3. 按固定 seed 分层抽样，划分验证集 / 测试集
  4. 验证集上选择 RAG-v2 的检索配置（top_k / 检索模式），测试集只报告最终结果
  5. 生成 + 固定 LLM judge 打分（准确率 / 幻觉 / silver 引用 F1）
  6. 输出 CSV、JSONL、Markdown 对比表与真实曲线图

用法：
  python evaluate.py --help
  python evaluate.py --limit 5 --groups baseline,rag_v1,ablation     # 小样本 smoke
  python evaluate.py --test-per-source 30 --val-per-source 8         # 正式抽样评估
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CACHE_DIR,
    DATA_DIR,
    EVAL_FILES,
    FIG_DIR,
    MAX_NEW_TOKENS,
    RESULTS_DIR,
    SEED,
    TEMPERATURE,
)
from rag_chat import ECGRAGChat, IndexMissingError

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TRANS_CACHE = CACHE_DIR / "translate"
JUDGE_CACHE = CACHE_DIR / "judge"
GEN_CACHE = CACHE_DIR / "generate"
for _d in (TRANS_CACHE, JUDGE_CACHE, GEN_CACHE):
    _d.mkdir(parents=True, exist_ok=True)

# 测试/验证抽样量（按数据源分层）
DEFAULT_TEST_UNITS = {"cardiology": 30, "ecg_knowledge": 30, "complex": 30, "medical_inquiry": 8}
DEFAULT_VAL_UNITS = {"cardiology": 8, "ecg_knowledge": 8, "complex": 8, "medical_inquiry": 3}
MAX_TURNS_PER_CONV = 4

# RAG-v2 在验证集上尝试的候选配置
V2_CANDIDATES = [
    {"top_k": 3, "mode": "dense", "label": "k=3 dense"},
    {"top_k": 4, "mode": "dense", "label": "k=4 dense"},
    {"top_k": 6, "mode": "hybrid", "label": "k=6 hybrid"},
    {"top_k": 8, "mode": "hybrid", "label": "k=8 hybrid"},
    {"top_k": 4, "mode": "mmr", "label": "k=4 mmr"},
]

GROUP_LABELS = {
    "baseline": "Baseline（直接回答）",
    "rag_v1": "RAG-v1（bge-m3 + dense k=4）",
    "rag_v2": "RAG-v2（验证集调参后）",
    "rag_qe": "RAG-QE（dense k=4 + 中英术语扩展）",
    "rag_hybrid": "RAG-H（dense+BM25 RRF k=4 + 中英术语扩展）",
    "rag_hc": "RAG-HC（hybrid k=4 + 术语扩展 + 引用约束）",
    "rag_hm": "RAG-HM（hybrid k=4 + 术语扩展 + 引用约束 + 多轮检索上下文）",
    "ablation": "Ablation（bge-small-zh-v1.5）",
}

# --------------------------------------------------------------------------- Prompt
TRANS_PROMPT = """把下面的英文心电/心血管临床问题翻译成简洁、自然、准确的中文疑问句。
只输出译文，不要解释，不要回答问题。
英文问题：{q}"""

JUDGE_PROMPT = """You are a strict medical evaluation judge. Compare the system answer with the reference answer.

Question (Chinese): {q}
Reference answer (original English): {gold}
System answer (Chinese): {ans}
Retrieved evidence (English, may be empty): {evidence}

Return STRICT JSON only:
{{"correct": 0 or 1, "reason": "<=40 words", "hallucinated": 0 or 1, "hallucination_reason": "<=40 words"}}

Rules:
- correct=1 only if the system answer's key medical conclusions agree with the reference answer; cross-lingual semantic comparison is allowed.
- If the system answer is a refusal / says it cannot answer, correct=0.
- hallucinated=1 if the non-refusal system answer contains at least one key medical claim that is unsupported by the evidence AND/OR conflicts with the reference answer; otherwise 0.
- If evidence is empty (baseline), judge hallucination against the reference answer only.
"""

SUPPORT_PROMPT = """You evaluate retrieval quality for a medical RAG system.
Question: {q}
Reference answer: {gold}

Candidate passages:
{passages}

Decide which passages contain information that directly supports (fully or partially) the reference answer.
Return STRICT JSON only: {{"support": [1, 3]}}  (1-based passage numbers; empty list if none)"""


# --------------------------------------------------------------------------- 工具
def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def is_chinese(text: str) -> bool:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text or ""))
    return cjk / max(1, len(text or "")) >= 0.2


def parse_json_obj(text: str) -> dict:
    """从模型输出中稳健地抽取 JSON 对象。"""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    try:
        return json.loads(t)
    except Exception:  # noqa: BLE001
        pass
    m = re.search(r"\{[\s\S]*\}", t)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            pass
    return {}


class JsonCache:
    """磁盘缓存：保证复现，避免重复付费调用。"""

    def __init__(self, directory: Path, namespace: str, model_id: str):
        self.dir = directory
        self.namespace = namespace
        self.model_id = model_id
        self.lock = threading.Lock()

    def _path(self, key: str) -> Path:
        h = sha1(f"{self.namespace}|{self.model_id}|{key}")
        return self.dir / h[:2] / f"{h}.json"

    def get(self, key: str):
        p = self._path(key)
        if p.exists():
            try:
                with p.open("r", encoding="utf-8") as f:
                    return json.load(f).get("value")
            except Exception:  # noqa: BLE001
                return None
        return None

    def put(self, key: str, value) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            with p.open("w", encoding="utf-8") as f:
                json.dump({"value": value}, f, ensure_ascii=False)


class Caller:
    """带缓存的统一调用封装（生成 / 翻译 / judge 共用一个 DeepSeek 客户端）。"""

    def __init__(self, llm):
        self.llm = llm
        self.gen_cache = JsonCache(GEN_CACHE, "gen", llm.model_id)
        self.trans_cache = JsonCache(TRANS_CACHE, "translate", llm.model_id)
        self.judge_cache = JsonCache(JUDGE_CACHE, "judge", llm.model_id)

    def generate(self, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, dict]:
        key = f"{max_new_tokens}|{prompt}"
        cached = self.gen_cache.get(key)
        if cached:
            return cached["text"], cached.get("usage", {})
        text, usage = self.llm.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0)
        self.gen_cache.put(key, {"text": text, "usage": usage})
        return text, usage

    def judge(self, prompt: str, max_new_tokens: int = 256, retries: int = 2) -> dict:
        cached = self.judge_cache.get(prompt)
        if cached:
            return cached
        obj: dict = {}
        budget = max_new_tokens
        for _ in range(retries + 1):
            text, _ = self.llm.generate(prompt, max_new_tokens=budget, temperature=0.0)
            obj = parse_json_obj(text)
            if obj:
                break
            budget *= 2  # 推理 token 可能吃光预算，导致正文为空；加倍重试
        if obj:
            self.judge_cache.put(prompt, obj)
        return obj

    def translate(self, question: str) -> str:
        if is_chinese(question):
            return question
        cached = self.trans_cache.get(question)
        if cached:
            return cached
        text, _ = self.llm.generate(TRANS_PROMPT.format(q=question), max_new_tokens=200, temperature=0.0)
        zh = re.sub(r"^译文[:：]", "", text.strip()).strip()
        zh = zh.split("\n")[0].strip() or question
        self.trans_cache.put(question, zh)
        return zh


# --------------------------------------------------------------------------- 样本构建
def build_units(source_key: str, file_name: str, max_turns: int) -> list[dict]:
    """把评测文件切成测试单元：单轮 QA = 1 单元 1 样本；多轮对话 = 1 单元多轮样本。"""
    path = DATA_DIR / file_name
    data = read_json(path)
    units: list[dict] = []

    for idx, rec in enumerate(data):
        if not isinstance(rec, dict):
            continue

        qa = rec.get("QA")
        if isinstance(qa, list):  # 多轮医生-患者对话
            turns = [t for t in qa if isinstance(t, dict) and t.get("Q") and t.get("A")]
            if not turns:
                continue
            hist: list[dict] = []
            samples = []
            for t_i, turn in enumerate(turns[:max_turns]):
                samples.append({
                    "sid": f"{source_key}:{idx}:t{t_i}",
                    "source": source_key,
                    "conv_id": f"{source_key}:{idx}",
                    "turn": t_i,
                    "question_en": str(turn["Q"]).strip(),
                    "gold": str(turn["A"]).strip(),
                    "history": hist,
                    "disease": "",
                })
                # 后续轮次可用此前历史；同组同策略：问题用中文译文，回答用金标英文
                hist = hist + [
                    {"role": "user", "content": str(turn["Q"]).strip()},
                    {"role": "assistant", "content": str(turn["A"]).strip()},
                ]
            units.append({"unit_id": f"{source_key}:{idx}", "samples": samples})
            continue

        q, a = rec.get("Q"), rec.get("A")
        if not q or not a:
            continue
        units.append({
            "unit_id": f"{source_key}:{idx}",
            "samples": [{
                "sid": f"{source_key}:{idx}",
                "source": source_key,
                "conv_id": f"{source_key}:{idx}",
                "turn": 0,
                "question_en": str(q).strip(),
                "gold": str(a).strip(),
                "history": [],
                "disease": str(rec.get("Disease", "") or ""),
            }],
        })
    return units


def make_splits(test_units: dict, val_units: dict, seed: int) -> tuple[list[dict], list[dict], dict]:
    val_samples, test_samples = [], []
    split_meta = {}
    for key, units in test_units.items():
        # 稳定哈希：跨进程/跨机器可复现（不使用 Python 内置 hash）
        stable = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed + stable % 1000)
        order = list(range(len(units)))
        rng.shuffle(order)
        n_val = min(DEFAULT_VAL_UNITS.get(key, 0), len(order))
        n_test = min(DEFAULT_TEST_UNITS.get(key, 0), len(order) - n_val)
        val_ids = [units[i]["unit_id"] for i in order[:n_val]]
        test_ids = [units[i]["unit_id"] for i in order[n_val:n_val + n_test]]
        for i in order[:n_val]:
            val_samples.extend(units[i]["samples"])
        for i in order[n_val:n_val + n_test]:
            test_samples.extend(units[i]["samples"])
        split_meta[key] = {
            "total_units": len(units),
            "val_units": val_ids,
            "test_units": test_ids,
            "val_samples": sum(len(units[i]["samples"]) for i in order[:n_val]),
            "test_samples": sum(len(units[i]["samples"]) for i in order[n_val:n_val + n_test]),
        }
    return val_samples, test_samples, split_meta


def limit_samples(samples: list[dict], limit: int, seed: int) -> list[dict]:
    if not limit or limit >= len(samples):
        return samples
    rng = random.Random(seed + 7)
    order = list(range(len(samples)))
    rng.shuffle(order)
    return [samples[i] for i in sorted(order[:limit])]


# --------------------------------------------------------------------------- 评测核心
def build_evidence(sources: list[dict]) -> str:
    if not sources:
        return "（无）"
    return "\n".join(f"#{s['index']} {s['text'][:1200]}" for s in sources)


def run_one(caller: Caller, engine: ECGRAGChat, sample: dict, group: str,            group_cfg: dict) -> dict:
    """跑一个样本：检索 + 生成 + judge（准确率 / 幻觉）。"""
    q_zh = caller.translate(sample["question_en"])
    history = list(sample["history"])
    if history:
        # 历史中的问题也换成中文译文，避免跨语言上下文造成组间差异
        history = [
            {"role": h["role"], "content": caller.translate(h["content"]) if h["role"] == "user" else h["content"]}
            for h in history
        ]

    use_rag = group_cfg["use_rag"]
    result = engine.answer(
        q_zh, history=history, use_rag=use_rag,
        group=group_cfg.get("group", "main"),
        top_k=group_cfg["top_k"], retrieval_mode=group_cfg.get("mode", "dense"),
        max_new_tokens=MAX_NEW_TOKENS, generate_fn=caller.generate,
        use_query_expansion=group_cfg.get("expand", False),
        strict_citations=group_cfg.get("strict_citations", False),
        use_history_query=group_cfg.get("history_query", False),
    )

    sources = result["sources"]
    judge = caller.judge(JUDGE_PROMPT.format(
        q=q_zh,
        gold=sample["gold"][:1500],
        ans=result["answer"][:1500],
        evidence=build_evidence(sources) if use_rag else "（无）",
    ))

    return {
        "sid": sample["sid"],
        "source": sample["source"],
        "disease": sample.get("disease", ""),
        "turn": sample.get("turn", 0),
        "group": group,
        "question_en": sample["question_en"],
        "question_zh": q_zh,
        "gold": sample["gold"],
        "answer": result["answer"],
        "refused": bool(result["refused"]),
        "cited": result["cited"],
        "warnings": result["warnings"],
        "sources": [{
            "index": s["index"], "chunk_id": s["chunk_id"],
            "source_file": s["source_file"], "source_index": s["source_index"],
            "chunk_index": s["chunk_index"], "field_type": s["field_type"],
            "score": s["score"], "text": s["text"],
        } for s in sources],
        "usage": result.get("usage", {}),
        "prompt_tokens_est": result.get("prompt_tokens_est"),
        "query_expansion": result.get("query_expansion", {}),
        "strict_citations": result.get("strict_citations", False),
        "history_query": result.get("history_query", False),
        "judge": {
            "correct": int(judge.get("correct", 0)) if str(judge.get("correct", "0")).strip() in ("0", "1") else 0,
            "reason": str(judge.get("reason", ""))[:200],
            "hallucinated": int(judge.get("hallucinated", 0)) if str(judge.get("hallucinated", "0")).strip() in ("0", "1") else 0,
            "hallucination_reason": str(judge.get("hallucination_reason", ""))[:200],
            "raw_ok": bool(judge),
        },
    }


def judge_support(caller: Caller, record: dict) -> list[int]:
    """每个问题检索到的 chunk 由固定 judge 判断是否支持金标答案，得到 silver support set。"""
    sources = record["sources"]
    if not sources:
        return []
    passages = "\n".join(f"#{s['index']} {s['text'][:900]}" for s in sources)
    obj = caller.judge(SUPPORT_PROMPT.format(
        q=record["question_zh"],
        gold=record["gold"][:1200],
        passages=passages,
    ), max_new_tokens=320)
    out = []
    for v in obj.get("support", []) or []:
        try:
            n = int(v)
        except (TypeError, ValueError):
            continue
        if 1 <= n <= len(sources):
            out.append(n)
    return sorted(set(out))


# --------------------------------------------------------------------------- 指标
def ratio(num: int, den: int):
    return None if den == 0 else round(num / den, 4)


def compute_metrics(records: list[dict], silver: dict[str, list[int]], group: str,
                    has_silver: bool = True) -> dict:
    n = len(records)
    judged = [r for r in records if r["judge"].get("raw_ok")]
    n_judged = len(judged)
    correct = sum(r["judge"]["correct"] for r in judged)
    refused = sum(1 for r in records if r["refused"])
    non_refusal = [r for r in records if not r["refused"]]

    # 幻觉率：仅非拒答回答
    hall = sum(r["judge"]["hallucinated"] for r in non_refusal if r["judge"].get("raw_ok"))

    precision = recall = f1 = None
    cite_eval_n = tp = pred_n = silver_n = 0
    violation = 0
    no_cite = None

    if has_silver:
        no_cite = sum(1 for r in non_refusal if not r["cited"])
        for r in non_refusal:
            s_set = set(silver.get(r["sid"], []))
            p_set = set(r["cited"])
            if not s_set:
                violation += 1   # 代理口径：检索资料无法支持金标，却未拒答
                continue
            if not p_set:
                continue
            cite_eval_n += 1
            tp += len(p_set & s_set)
            pred_n += len(p_set)
            silver_n += len(s_set)

        precision = ratio(tp, pred_n)
        recall = ratio(tp, silver_n)
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1 = round(2 * precision * recall / (precision + recall), 4)

    prompt_tokens = [r.get("usage", {}).get("prompt_tokens") for r in records
                     if r.get("usage", {}).get("prompt_tokens")]

    return {
        "group": group,
        "group_label": GROUP_LABELS.get(group, group),
        "n_samples": n,
        "n_judged": n_judged,
        "accuracy": ratio(correct, n_judged),
        "refusal_rate": ratio(refused, n),
        "violation_rate": ratio(violation, n) if has_silver else None,
        "no_citation_rate": ratio(no_cite, len(non_refusal)) if has_silver else None,
        "hallucination_rate": ratio(hall, len(non_refusal)),
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_f1": f1,
        "citation_eval_samples": cite_eval_n,
        "tp": tp, "pred_citations": pred_n, "silver_supports": silver_n,
        "avg_prompt_tokens": round(statistics.mean(prompt_tokens), 1) if prompt_tokens else None,
        "judge_failures": n - n_judged,
    }


# --------------------------------------------------------------------------- 图表
def plot_validation(val_results: dict, path: Path) -> None:
    labels = list(val_results.keys())
    accs = [val_results[k]["accuracy"] or 0 for k in labels]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    x = range(len(labels))
    ax.bar(x, accs, color="#4C72B0")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("验证集准确率（LLM judge）")
    ax.set_ylim(0, 1)
    for i, v in enumerate(accs):
        ax.text(i, v + 0.02, f"{v:.2%}", ha="center", fontsize=9)
    ax.set_title("验证集上不同检索配置的准确率")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_groups(metrics: list[dict], path: Path) -> None:
    labels = [m["group"] for m in metrics]
    acc = [m["accuracy"] or 0 for m in metrics]
    f1 = [m["citation_f1"] if m["citation_f1"] is not None else 0 for m in metrics]
    hall = [m["hallucination_rate"] or 0 for m in metrics]
    palette = ["#8c8c8c", "#4C72B0", "#55A868", "#8172B2", "#16a085", "#C44E52", "#CCB974", "#d35400"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=150)
    for ax, values, title in zip(
        axes, [acc, f1, hall],
        ["准确率", "引用 F1（Baseline 为 N/A，绘为 0）", "幻觉率（非拒答样本）"]
    ):
        ax.bar(labels, values, color=colors)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)
        for i, v in enumerate(values):
            ax.text(i, v + 0.02, f"{v:.2%}" if title != "引用 F1（Baseline 为 N/A，绘为 0）" else f"{v:.3f}",
                    ha="center", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"测试集分组结果（每组 {metrics[0]['n_samples']} 条）")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_refusal(metrics: list[dict], path: Path) -> None:
    labels = [m["group"] for m in metrics]
    refused = [m["refusal_rate"] or 0 for m in metrics]
    nocite = [m["no_citation_rate"] or 0 for m in metrics]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    x = range(len(labels))
    w = 0.36
    ax.bar([i - w / 2 for i in x], refused, width=w, label="拒答率")
    ax.bar([i + w / 2 for i in x], nocite, width=w, label="非拒答却无引用率")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("拒答与引用缺失情况")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="心电 RAG 问答系统评估（Baseline / RAG-v1 / RAG-v2 / Ablation）",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--limit", type=int, default=0,
                        help="测试集最多取 N 条做 smoke test（0=不限制，按分层抽样）")
    parser.add_argument("--val-limit", type=int, default=0, help="验证集最多取 N 条")
    parser.add_argument("--groups", type=str,
                        default="baseline,rag_v1,rag_v2,rag_qe,rag_hybrid,rag_hc,rag_hm,ablation",
                        help="逗号分隔：baseline,rag_v1,rag_v2,rag_qe,rag_hybrid,rag_hc,rag_hm,ablation")
    parser.add_argument("--concurrency", type=int, default=6, help="API 并发数")
    parser.add_argument("--seed", type=int, default=SEED, help=f"随机种子，默认 {SEED}")
    parser.add_argument("--test-per-source", type=int, default=0,
                        help="每个数据源测试单元数覆盖值（0=默认 30/30/30/8）")
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS_PER_CONV,
                        help="多轮对话最多评估前 N 轮")
    parser.add_argument("--skip-val", action="store_true", help="跳过验证集调参（RAG-v2 固定 k=6 hybrid）")
    parser.add_argument("--reuse-val", action="store_true",
                        help="复用 results/validation_tuning.json 中已有的调参结论（不重跑验证集）")
    parser.add_argument("--limit-per-source", action="store_true", help="--limit 按每个数据源分别限制")
    args = parser.parse_args(argv)

    global DEFAULT_TEST_UNITS
    if args.test_per_source > 0:
        DEFAULT_TEST_UNITS = {k: args.test_per_source for k in DEFAULT_TEST_UNITS}

    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. 构建样本
    test_units, val_units = {}, {}
    unit_counts = {}
    for key, name in EVAL_FILES.items():
        units = build_units(key, name, args.max_turns)
        test_units[key] = units
        val_units[key] = units
        unit_counts[key] = {
            "units": len(units),
            "samples": sum(len(u["samples"]) for u in units),
        }
    print("[数据] 评测单元：", json.dumps(unit_counts, ensure_ascii=False))

    val_samples, test_samples, split_meta = make_splits(test_units, val_units, args.seed)
    if args.val_limit:
        val_samples = limit_samples(val_samples, args.val_limit, args.seed)
    if args.limit:
        if args.limit_per_source:
            test_samples = limit_samples(test_samples, args.limit * len(EVAL_FILES), args.seed)
        else:
            test_samples = limit_samples(test_samples, args.limit, args.seed)

    print(f"[数据] 验证样本={len(val_samples)} 测试样本={len(test_samples)}")
    with (RESULTS_DIR / "split.json").open("w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed,
            "test_per_source": DEFAULT_TEST_UNITS,
            "max_turns": args.max_turns,
            "split": split_meta,
            "val_samples": len(val_samples),
            "test_samples": len(test_samples),
            "test_sids": [s["sid"] for s in test_samples],
            "val_sids": [s["sid"] for s in val_samples],
        }, f, ensure_ascii=False, indent=2)

    # ---- 2. 初始化引擎与调用器
    try:
        engine = ECGRAGChat(group="main", top_k=4, retrieval_mode="dense", load_llm=True)
    except IndexMissingError as exc:
        print(f"[错误] {exc}")
        return 2
    caller = Caller(engine.llm)
    llm_info = {
        "model_id": engine.llm.model_id,
        "context_window": engine.llm.context_window,
        "max_output_tokens": engine.llm.max_output_tokens,
        "device": engine.llm.device,
        "quantization": engine.llm.quantization,
        "embed_device": engine.embed_device,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "seed": args.seed,
        "judge_model": engine.llm.model_id,
        "judge_temperature": 0.0,
    }
    print(f"[模型] {json.dumps(llm_info, ensure_ascii=False)}")

    # ---- 3. 翻译所有问题（缓存）
    print("[翻译] 英文问题 → 中文 query（带缓存）")
    all_q = sorted({s["question_en"] for s in val_samples + test_samples})
    if all_q:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(caller.translate, all_q))
        print(f"  已处理 {len(all_q)} 个唯一英文问题")

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    group_cfgs = {
        "baseline": {"use_rag": False, "top_k": 0, "mode": "dense", "group": "main", "expand": False},
        "rag_v1": {"use_rag": True, "top_k": 4, "mode": "dense", "group": "main", "expand": False},
        "rag_v2": {"use_rag": True, "top_k": 6, "mode": "hybrid", "group": "main", "expand": False},
        "rag_qe": {"use_rag": True, "top_k": 4, "mode": "dense", "group": "main", "expand": True},
        "rag_hybrid": {"use_rag": True, "top_k": 4, "mode": "hybrid", "group": "main", "expand": True},
        "rag_hc": {"use_rag": True, "top_k": 4, "mode": "hybrid", "group": "main",
                   "expand": True, "strict_citations": True},
        "rag_hm": {"use_rag": True, "top_k": 4, "mode": "hybrid", "group": "main",
                   "expand": True, "strict_citations": True, "history_query": True},
        "ablation": {"use_rag": True, "top_k": 4, "mode": "dense", "group": "ablation", "expand": False},
    }

    # ---- 4. 验证集调参（只使用验证集）
    val_results = {}
    chosen_v2 = {"top_k": 6, "mode": "hybrid", "label": "k=6 hybrid"}
    tuning_file = RESULTS_DIR / "validation_tuning.json"
    if args.reuse_val and tuning_file.exists():
        with tuning_file.open(encoding="utf-8") as f:
            saved = json.load(f)
        chosen_v2 = saved["chosen"]
        val_results = saved.get("results", {})
        group_cfgs["rag_v2"] = {"use_rag": True, "top_k": chosen_v2["top_k"],
                                "mode": chosen_v2["mode"], "group": "main"}
        print(f"[验证] 复用已有调参结论：{chosen_v2['label']}")
    if val_samples and "rag_v2" in groups and not args.skip_val and not args.reuse_val:
        print("[验证] RAG-v2 候选配置：", [c["label"] for c in V2_CANDIDATES])
        best = None
        for cand in V2_CANDIDATES:
            cfg = {"use_rag": True, "top_k": cand["top_k"], "mode": cand["mode"], "group": "main"}
            recs = []
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futs = [pool.submit(run_one, caller, engine, s, "rag_v2_val", cfg) for s in val_samples]
                for f in as_completed(futs):
                    recs.append(f.result())
            acc = ratio(sum(r["judge"]["correct"] for r in recs if r["judge"].get("raw_ok")),
                        sum(1 for r in recs if r["judge"].get("raw_ok")))
            cfg["accuracy"] = acc
            cfg["n"] = len(recs)
            val_results[cand["label"]] = cfg
            print(f"  {cand['label']}: accuracy={acc} (n={len(recs)})")
            if best is None or (acc or 0) > (best[1].get("accuracy") or 0):
                best = (cand, cfg)
        if best:
            chosen_v2 = best[0]
            print(f"[验证] 选定 RAG-v2：{chosen_v2['label']}")
        group_cfgs["rag_v2"] = {"use_rag": True, "top_k": chosen_v2["top_k"],
                                "mode": chosen_v2["mode"], "group": "main"}
        with (RESULTS_DIR / "validation_tuning.json").open("w", encoding="utf-8") as f:
            json.dump({"candidates": V2_CANDIDATES, "results": val_results,
                       "chosen": chosen_v2}, f, ensure_ascii=False, indent=2)
        if len(val_results) >= 2:
            plot_validation(val_results, FIG_DIR / "validation_accuracy.png")

    # ---- 5. 测试集逐组执行
    records_by_group: dict[str, list[dict]] = {}
    for group in groups:
        print(f"\n[测试] {GROUP_LABELS.get(group, group)} n={len(test_samples)}")
        recs = []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(run_one, caller, engine, s, group, group_cfgs[group]) for s in test_samples]
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    recs.append(f.result())
                except Exception as exc:  # noqa: BLE001
                    print(f"  [样本失败] {exc}")
                if i % 20 == 0:
                    print(f"  进度 {i}/{len(test_samples)}")
        records_by_group[group] = sorted(recs, key=lambda r: r["sid"])
        print(f"  完成 {len(recs)} 条，耗时 {round(time.time()-t0,1)}s")

    # ---- 6. silver 引用标准（每组独立检索结果分别判断）
    silver: dict[str, dict[str, list[int]]] = {}
    for group in groups:
        cfg = group_cfgs[group]
        if not cfg["use_rag"]:
            silver[group] = {}
            continue
        print(f"[引用] 计算 silver support set：{group}")
        recs = records_by_group[group]
        out = {}
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = {pool.submit(judge_support, caller, r): r["sid"] for r in recs}
            for i, f in enumerate(as_completed(futs), 1):
                sid = futs[f]
                try:
                    out[sid] = f.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"  [support 失败] {sid}: {exc}")
                    out[sid] = []
                if i % 20 == 0:
                    print(f"  进度 {i}/{len(recs)}")
        silver[group] = out

    # ---- 7. 指标
    metrics = [compute_metrics(records_by_group[g], silver.get(g, {}), g,
                               has_silver=bool(silver.get(g)))
               for g in groups]
    metrics_table = [{k: v for k, v in m.items()} for m in metrics]

    # ---- 8. 输出
    csv_path = RESULTS_DIR / "evaluation_results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_table[0].keys()))
        writer.writeheader()
        writer.writerows(metrics_table)

    jsonl_path = RESULTS_DIR / "evaluation_details.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for group in groups:
            for r in records_by_group[group]:
                f.write(json.dumps({**r, "silver_support": silver.get(group, {}).get(r["sid"], [])},
                                   ensure_ascii=False) + "\n")

    cfg_path = RESULTS_DIR / "experiment_config.json"
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump({
            **llm_info,
            "groups": {g: group_cfgs[g] for g in groups},
            "chosen_v2": chosen_v2,
            "val_results": val_results,
            "samples": {"val": len(val_samples), "test": len(test_samples)},
            "unit_counts": unit_counts,
            "judge_prompt": JUDGE_PROMPT,
            "support_prompt": SUPPORT_PROMPT,
            "translation_prompt": TRANS_PROMPT,
            "metrics_definition": {
                "accuracy": "固定 LLM judge（temperature=0）判断回答关键结论与金标是否一致",
                "citation_f1": "silver/proxy 自动代理指标：judge 判定检索 chunk 是否支持金标，micro P/R/F1；仅非拒答且 silver 非空样本",
                "hallucination_rate": "非拒答回答中含无依据/与金标冲突关键结论的比例",
                "violation_rate": "silver 为空（资料不足）却未拒答的比例（代理口径）",
            },
            "runtime_seconds": None,
        }, f, ensure_ascii=False, indent=2)

    if len(metrics) >= 2:
        plot_groups(metrics, FIG_DIR / "test_group_comparison.png")
        plot_refusal(metrics, FIG_DIR / "refusal_and_citation.png")

    # ---- 9. 控制台表 + Markdown
    def fmt(v, pct=True):
        if v is None:
            return "N/A"
        return f"{v:.2%}" if pct else f"{v:.4f}"

    header = ["组别", "n", "准确率", "引用F1", "幻觉率", "拒答率", "应拒答未拒答", "无引用率"]
    rows = []
    for m in metrics:
        rows.append([
            m["group_label"], m["n_samples"], fmt(m["accuracy"]),
            fmt(m["citation_f1"], pct=False), fmt(m["hallucination_rate"]),
            fmt(m["refusal_rate"]), fmt(m["violation_rate"]), fmt(m["no_citation_rate"]),
        ])
    md_lines = ["| " + " | ".join(header) + " |",
                "|" + "|".join(["---"] * len(header)) + "|"]
    md_lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    md_table = "\n".join(md_lines)

    print("\n" + md_table + "\n")
    with (RESULTS_DIR / "summary.md").open("w", encoding="utf-8") as f:
        f.write("# 评估结果（真实运行）\n\n")
        f.write(f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"- 模型：{llm_info['model_id']}（context={llm_info['context_window']}，"
                f"device={llm_info['device']}，quantization={llm_info['quantization']}）\n")
        f.write(f"- 检索：RAG-v1=4 dense；RAG-v2={chosen_v2['label']}；"
                f"RAG-QE=4 dense + 中英术语扩展；RAG-H=4 hybrid + 中英术语扩展；"
                f"RAG-HC=4 hybrid + 中英术语扩展 + 引用约束；"
                f"RAG-HM=4 hybrid + 中英术语扩展 + 引用约束 + 多轮检索上下文；Ablation=4 dense\n")
        f.write(f"- max_new_tokens={MAX_NEW_TOKENS}，temperature={TEMPERATURE}，seed={args.seed}\n")
        f.write(f"- 测试样本={len(test_samples)}，验证样本={len(val_samples)}（按数据源分层抽样）\n")
        f.write(f"- judge：{llm_info['judge_model']}，temperature=0（同一模型自评，存在偏差可能）\n\n")
        f.write(md_table + "\n\n")
        f.write("说明：Baseline 无检索，引用 F1 记为 N/A；引用 F1 为 silver/proxy 自动代理指标。\n")

    elapsed = round(time.time() - t_start, 1)
    cfg = read_json(cfg_path)
    cfg["runtime_seconds"] = elapsed
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"[输出] {csv_path}")
    print(f"[输出] {jsonl_path}")
    print(f"[输出] {RESULTS_DIR / 'summary.md'}")
    print(f"[输出] {cfg_path}")
    print(f"[输出] 图表目录 {FIG_DIR}")
    print(f"[完成] 总耗时 {elapsed}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
