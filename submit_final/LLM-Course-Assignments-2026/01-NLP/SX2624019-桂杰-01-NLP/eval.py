"""评估集：跑一批固定用例，量化检索与回答质量。

用法：
    python eval.py                          # 只测检索（快，不调生成模型）
    python eval.py --mode full              # 检索 + 生成 + 引用校验
    python eval.py --id sla-warp-ellipsis   # 只跑指定用例
    python eval.py --no-hybrid --no-mmr     # 关掉混合检索与去冗余做对比

指标说明：
    Hit@k    正确文档是否出现在前 k 条（accept_docs 任一命中即算对）
    MRR      第一个正确文档的排名倒数，衡量"排得够不够前"
    Leak     不该出现的文档出现在结果里（跨工艺污染）
    Reject   领域外问题是否正确拒答
    Cite     答案引用的编号是否都真实存在
    Cover    答案覆盖了多少必答要点
    Violate  答案里出现了多少禁止表述
    Evidence 检索结果覆盖了 evidence 原文多少比例（用于 LoRA 样本转成的用例）
    Sim      答案与参考答案的语义相似度（reference 字段，仅 full 模式）
"""

import argparse
import json
import os
import re
import sys
import time

from amrag import session as chat_session
from amrag.citations import parse_citation_ids
from amrag.rag import FORMAT_EXAMPLE, answer_question
from amrag.store import _doc_key

DEFAULT_CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_cases.json")


def load_cases(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _doc_of(hit):
    return _doc_key(hit.get("metadata", {}).get("source"))


def _doc_matches(doc, prefix):
    """文档前缀是否出现在 doc 的边界处（开头或路径/冒号分隔符之后）。

    早先用 `prefix in doc` 做子串匹配，reject_docs 里的 "M5 ·" 会命中
    "COM5 ·"（M5 是 COM5 的后缀），把复合材料的 COM5 综述误判成跨工艺泄漏。
    """
    if not doc or not prefix:
        return False
    start = 0
    while True:
        i = doc.find(prefix, start)
        if i < 0:
            return False
        if i == 0 or doc[i - 1] in "\\/:：":
            return True
        start = i + 1


def _rank_of(hits, accept_docs):
    """第一个命中 accept_docs 的排名（从 1 开始），没命中返回 None。"""
    if not accept_docs:
        return None
    for rank, hit in enumerate(hits, 1):
        doc = _doc_of(hit)
        if any(_doc_matches(doc, a) for a in accept_docs):
            return rank
    return None


def _leaks(hits, reject_docs):
    if not reject_docs:
        return []
    found = []
    for hit in hits:
        doc = _doc_of(hit)
        for bad in reject_docs:
            if _doc_matches(doc, bad) and bad not in found:
                found.append(bad)
    return found


def _coverage(answer, must_say):
    if not must_say or not answer:
        return None
    low = answer.lower()
    hit = sum(1 for k in must_say if k.lower() in low)
    return hit / len(must_say)


def _violations(answer, must_not_say):
    if not must_not_say or not answer:
        return []
    return [k for k in must_not_say if k in answer]


def _stem(key):
    """英文词形归并：porosity / porosities 应命中同一个要点。

    不做归并会把"检索已经拿到"误判成"没拿到"，进而得出错误的瓶颈判断。
    """
    k = (key or "").lower().strip()
    if not k or not k.isascii():
        return k
    for suffix in ("ing", "ies", "es", "s"):
        if k.endswith(suffix) and len(k) - len(suffix) >= 4:
            k = k[: -len(suffix)]
            break
    if k.endswith("y") and len(k) >= 5:
        k = k[:-1]
    return k


def _key_in(text, key):
    return _stem(key) in text


def _point_report(points, hits, answer):
    """逐个要点做三层判定，用来区分瓶颈在检索、生成还是引用标注。

    in_context：要点词出现在检索到的资料里  → 检索层拿到了
    in_answer ：要点词出现在答案里            → 生成层写出来了
    grounded  ：写出来的那一行带了有效引用    → 有出处

    三者依次递减是正常的；如果 in_context 就已经是 False，
    说明再怎么微调生成模型也没用，问题在检索。
    """
    context = " ".join(h.get("text") or "" for h in hits).lower()
    lines = [ln.strip() for ln in (answer or "").splitlines() if ln.strip()]
    source_count = len(hits)

    report = []
    for point in points:
        keys = [k.lower() for k in point.get("keys") or [] if k]
        if not keys:
            continue
        matched = [ln for ln in lines if any(_key_in(ln.lower(), k) for k in keys)]
        grounded = False
        for line in matched:
            if any(1 <= i <= source_count for i in parse_citation_ids(line)):
                grounded = True
                break
        report.append({
            "label": point.get("label") or keys[0],
            "in_context": any(_key_in(context, k) for k in keys),
            "in_answer": bool(matched),
            "grounded": grounded,
        })
    return report


def _longest_common(a, b):
    """最长公共子串长度，用来发现答案把提示词里的格式示范抄了进来。"""
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


LEAK_CHARS = 16


def _example_leak(answer):
    """返回答案与格式示范的最长公共子串长度，超过阈值即视为泄漏。"""
    return _longest_common(answer or "", FORMAT_EXAMPLE)


FORMAT_LABELS = ("结论：", "机理：", "影响因素：", "局限：")


def _format_missing(answer):
    """检查四行结构缺失了哪几个标签。"""
    if not answer:
        return list(FORMAT_LABELS)
    return [label for label in FORMAT_LABELS if label not in answer]


# 证据覆盖率用：只取实义英文词，忽略虚词
_EVIDENCE_STOP = {
    "with", "that", "this", "from", "were", "have", "been", "which", "their",
    "these", "those", "using", "such", "also", "than", "then", "when", "where",
    "into", "over", "between", "under", "after", "before", "during", "because",
    "based", "more", "most", "other", "some", "only", "both", "each", "does",
    "done", "made", "make", "used", "they", "them", "there", "about", "while",
    "can", "may", "could", "should", "would", "will", "not", "but", "for",
    "and", "the", "are", "was", "has", "had", "its", "can", "how", "why",
}
_WORD_RE = re.compile(r"[a-z][a-z0-9\-]+")


def _evidence_tokens(evidence):
    tokens = []
    for tok in _WORD_RE.findall((evidence or "").lower()):
        if len(tok) < 4 or tok in _EVIDENCE_STOP:
            continue
        if tok not in tokens:
            tokens.append(tok)
    return tokens[:40]


def _evidence_hit(hits, evidence):
    """检索结果覆盖了 evidence 中多少比例的实义词。没有 evidence 字段返回 None。"""
    tokens = _evidence_tokens(evidence)
    if not tokens:
        return None
    text = " ".join((h.get("text") or "") for h in hits).lower()
    return sum(1 for t in tokens if t in text) / len(tokens)


def _answer_similarity(answer, reference):
    """答案与参考答案的向量余弦相似度。无 reference 或调用失败返回 None。"""
    if not answer or not reference:
        return None
    try:
        from amrag.ollama_client import embed_texts

        vecs = embed_texts([answer, reference])
    except Exception:
        return None
    a, b = vecs[0], vecs[1]
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if not na or not nb:
        return None
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def build_history(turns):
    """把历史用户发言还原成 [user, assistant] 交替结构；助手内容用占位符。"""
    history = []
    for turn in turns:
        history.append({"role": "user", "content": turn})
        history.append({"role": "assistant", "content": "（历史回答略）"})
    return history


def run_case(case, args):
    history = build_history(case.get("turns") or [])
    state = chat_session.from_turns(case.get("turns") or [])
    started = time.time()
    answer, hits, meta = answer_question(
        case["query"],
        process=case.get("process", "全部"),
        top_k=case.get("top_k", args.top_k),
        history=history,
        rewrite=not args.no_rewrite,
        max_distance=args.threshold,
        hybrid=not args.no_hybrid,
        mmr=not args.no_mmr,
        generate=(args.mode == "full"),
        state=None if args.no_state else state,
        expand=not args.no_expand,
        decompose=not args.no_decompose,
        small_to_big=not args.no_small_to_big,
        small_to_big_top=args.s2b_top,
        rerank=not args.no_rerank,
        long_context=args.long_context,
    )
    elapsed = time.time() - started

    accept = case.get("accept_docs") or []
    rank = _rank_of(hits, accept)
    reject_expected = bool(case.get("should_reject"))
    row = {
        "id": case["id"],
        "query": case["query"],
        "rewritten": meta["question"],
        "was_rewritten": meta["rewritten"],
        "rewrite_reason": meta["rewrite_reason"],
        "rewrite_fallback": str(meta["rewrite_reason"]).startswith("规则回退"),
        "process": meta["process"],
        "hits": len(hits),
        "docs": [_doc_of(h) for h in hits],
        "rank": rank,
        "mrr": (1.0 / rank) if rank else 0.0,
        "leaks": _leaks(hits, case.get("reject_docs")),
        "should_reject": reject_expected,
        "rejected": len(hits) == 0,
        "reject_ok": (len(hits) == 0) if reject_expected else None,
        "hit_ok": (rank is not None) if accept else None,
        "best_distance": meta["retrieval"]["best_distance"],
        "state_process": (meta.get("state") or {}).get("process"),
        "evidence_hit": _evidence_hit(hits, case.get("evidence")),
        # 要点三层判定：in_context 在检索模式也能算，in_answer/grounded 需要生成
        "points": _point_report(case.get("points") or [], hits, answer),
        "seconds": round(elapsed, 2),
    }

    if args.mode == "full" and answer is not None:
        cite = meta.get("citations") or {}
        support = meta.get("citation_support") or {}
        self_check = meta.get("self_check") or {}
        row.update({
            "answer": answer,
            "citation_ok": bool(cite.get("ok")),
            "citation_invalid": cite.get("invalid") or [],
            "support_total": support.get("total") or 0,
            "support_supported": support.get("supported") or 0,
            "support_bad": support.get("bad") or [],
            "support_repairable": support.get("repairable") or 0,
            "support_claims": support.get("claims") or [],
            "self_check": self_check,
            "llm_review": meta.get("llm_review") or {},
            "coverage": _coverage(answer, case.get("must_say")),
            "violations": _violations(answer, case.get("must_not_say")),
            "format_missing": _format_missing(answer),
            "example_leak": _example_leak(answer),
            "answer_sim": _answer_similarity(answer, case.get("reference")),
        })
    return row


def summarize(rows, mode):
    graded = [r for r in rows if r["hit_ok"] is not None]
    hits = [r for r in graded if r["hit_ok"]]
    rejects = [r for r in rows if r["should_reject"]]
    leaked = [r for r in rows if r["leaks"]]

    summary = {
        "cases": len(rows),
        "top_k": None,
        "graded": len(graded),
        "hit_at_k": (len(hits) / len(graded)) if graded else None,
        "mrr": (sum(r["mrr"] for r in graded) / len(graded)) if graded else None,
        "leak_cases": [r["id"] for r in leaked],
        "leak_rate": (len(leaked) / len(rows)) if rows else None,
        "reject_cases": len(rejects),
        "reject_ok": sum(1 for r in rejects if r["reject_ok"]),
        "multi_turn_cases": sum(1 for r in rows if r["was_rewritten"]),
        "rewrite_fallback": [r["id"] for r in rows if r["rewrite_fallback"]],
        "avg_seconds": sum(r["seconds"] for r in rows) / len(rows) if rows else 0.0,
    }

    evidence = [r["evidence_hit"] for r in rows if r.get("evidence_hit") is not None]
    if evidence:
        summary["evidence_cases"] = len(evidence)
        summary["avg_evidence_hit"] = sum(evidence) / len(evidence)
        summary["evidence_hit_rate"] = sum(1 for x in evidence if x >= 0.6) / len(evidence)

    points = [p for r in rows for p in (r.get("points") or [])]
    if points:
        summary["point_total"] = len(points)
        summary["point_context"] = sum(1 for p in points if p["in_context"])
        if mode == "full":
            summary["point_answer"] = sum(1 for p in points if p["in_answer"])
            summary["point_grounded"] = sum(1 for p in points if p["grounded"])

    if mode == "full":
        # 拒答用例没有生成答案，不参与引用与要点统计
        answered = [r for r in rows if r["hits"] > 0]
        with_answer = [r for r in answered if r.get("coverage") is not None]
        cited = [r for r in answered if r.get("citation_ok") is not None]
        summary.update({
            "cite_ok": sum(1 for r in cited if r["citation_ok"]),
            "cite_cases": len(cited),
            "avg_coverage": (
                sum(r["coverage"] for r in with_answer) / len(with_answer)
            ) if with_answer else None,
            "violate_cases": [r["id"] for r in rows if r.get("violations")],
            "format_cases": len(answered),
            "format_ok": sum(1 for r in answered if not r.get("format_missing")),
            "format_bad": [
                f"{r['id']}({len(r['format_missing'])})"
                for r in answered if r.get("format_missing")
            ],
            "leak_answer": [
                f"{r['id']}({r['example_leak']})"
                for r in answered if (r.get("example_leak") or 0) >= LEAK_CHARS
            ],
        })
        sims = [r["answer_sim"] for r in answered if r.get("answer_sim") is not None]
        if sims:
            summary["answer_sim_cases"] = len(sims)
            summary["avg_answer_sim"] = sum(sims) / len(sims)
            summary["answer_sim_high"] = sum(1 for x in sims if x >= 0.75) / len(sims)
        sup_total = sum(r.get("support_total") or 0 for r in answered)
        sup_ok = sum(r.get("support_supported") or 0 for r in answered)
        if sup_total:
            sup_rep = sum(r.get("support_repairable") or 0 for r in answered)
            summary["support_claims"] = sup_total
            summary["support_ok"] = sup_ok
            summary["citation_support_rate"] = sup_ok / sup_total
            summary["support_repairable"] = sup_rep
            summary["support_rate_after_repoint"] = (sup_ok + sup_rep) / sup_total
            summary["support_bad_cases"] = [
                r["id"] for r in answered if r.get("support_bad")
            ]
        # 引用 F1：精确率 = 论断支持率；召回率 = 要点带有效引用 / 总要点
        precision = summary.get("citation_support_rate")
        point_total = summary.get("point_total") or 0
        point_grounded = summary.get("point_grounded")
        if precision is not None and point_total and point_grounded is not None:
            recall = point_grounded / point_total
            summary["citation_precision"] = precision
            summary["citation_recall"] = recall
            summary["citation_f1"] = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0 else 0.0
            )
        # 幻觉率：被自检/LLM 复核删除的无据论断占删除前全部论断比例；及删除后的残留比例
        self_removed = sum(((r.get("self_check") or {}).get("auto_removed") or 0) for r in answered)
        self_rescued = sum(((r.get("self_check") or {}).get("rescued") or 0) for r in answered)
        llm_removed = sum(((r.get("llm_review") or {}).get("auto_removed") or 0) for r in answered)
        unsupported_before = self_removed + llm_removed
        total_before = sup_total + unsupported_before
        if total_before:
            summary["self_check_rescued"] = self_rescued
            summary["self_check_unsupported"] = self_removed
            summary["claims_total_before"] = total_before
            summary["hallucination_rate_pre"] = unsupported_before / total_before
            summary["hallucination_rate"] = (
                (sup_total - sup_ok) / sup_total if sup_total else 0.0
            )
        reviews = [r.get("llm_review") or {} for r in answered]
        checked = sum(rv.get("checked") or 0 for rv in reviews)
        if checked:
            flagged = sum(len(rv.get("flagged") or []) for rv in reviews)
            summary["llm_review_checked"] = checked
            summary["llm_review_flagged"] = flagged
            summary["llm_review_removed"] = sum(rv.get("auto_removed") or 0 for rv in reviews)
            summary["llm_review_flagged_cases"] = [
                r["id"] for r in answered
                if (r.get("llm_review") or {}).get("flagged")
            ]
    return summary


def print_rows(rows, args):
    print(f"{'用例':<26}{'命中':<6}{'MRR':<6}{'泄漏':<6}{'拒答':<6}{'距离':<8}{'耗时':<6}")
    print("-" * 66)
    for r in rows:
        if r["should_reject"]:
            hit_cell = "-"
            reject_cell = "✓" if r["reject_ok"] else "✗"
        else:
            hit_cell = "-" if r["hit_ok"] is None else ("✓" if r["hit_ok"] else "✗")
            reject_cell = "-"
        leak_cell = ",".join(r["leaks"]) if r["leaks"] else ""
        dist = r["best_distance"]
        print(
            f"{r['id']:<26}{hit_cell:<6}{r['mrr']:<6.2f}{leak_cell:<6}"
            f"{reject_cell:<6}{(dist if dist is not None else 0):<8.3f}{r['seconds']:<6.2f}"
        )
        if args.show_query and r["was_rewritten"]:
            print(f"    → 改写：{r['rewritten']}")
    print("-" * 66)


def print_summary(s, mode, top_k=8):
    print()
    if s["hit_at_k"] is not None:
        print(f"Hit@{top_k}：{s['hit_at_k'] * 100:.1f}%  （{s['graded']} 条可判定用例）")
        print(f"MRR   ：{s['mrr']:.3f}")
    print(f"跨工艺泄漏：{len(s['leak_cases'])} 条"
          + (f" → {', '.join(s['leak_cases'])}" if s["leak_cases"] else ""))
    print(f"拒答正确：{s['reject_ok']}/{s['reject_cases']}")
    if s.get("multi_turn_cases"):
        fb = s.get("rewrite_fallback") or []
        print(f"多次改写：{s['multi_turn_cases']} 条，其中规则回退 {len(fb)} 条"
              + (f" → {', '.join(fb)}" if fb else ""))
    if s.get("evidence_cases"):
        print(f"证据覆盖：{s['avg_evidence_hit'] * 100:.1f}%（平均）"
              f"  达标(≥60%) {s['evidence_hit_rate'] * 100:.1f}%")
    if s.get("avg_answer_sim") is not None:
        print(f"答案相似度：{s['avg_answer_sim']:.3f}（平均）"
              f"  高相似(≥0.75) {s['answer_sim_high'] * 100:.1f}%")
    if s.get("point_total"):
        total = s["point_total"]
        print(f"要点检索到位：{s['point_context']}/{total}")
        if s.get("point_answer") is not None:
            print(f"要点写进答案：{s['point_answer']}/{total}")
            print(f"要点带有效引用：{s['point_grounded']}/{total}")
    print(f"平均耗时：{s['avg_seconds']:.2f}s")
    if mode == "full":
        if s.get("cite_cases"):
            print(f"引用有效：{s['cite_ok']}/{s['cite_cases']}")
        if s.get("support_claims"):
            print(f"引用支持率：{s['citation_support_rate'] * 100:.1f}%"
                  f"（{s['support_ok']}/{s['support_claims']} 条带引用的论断）")
            if s.get("support_repairable"):
                print(f"  可重指向（编号配错、其他资料能支持）：{s['support_repairable']} 条"
                      f" → 重指向后 {s['support_rate_after_repoint'] * 100:.1f}%")
            bad_cases = s.get("support_bad_cases") or []
            if bad_cases:
                print(f"存在弱支撑引用的用例：{len(bad_cases)} 条 → {', '.join(bad_cases[:6])}")
        if s.get("llm_review_checked"):
            print(f"LLM 复核：checked {s['llm_review_checked']} 条，"
                  f"flagged {s.get('llm_review_flagged', 0)} 条，"
                  f"自动删除 {s.get('llm_review_removed', 0)} 条")
        if s.get("citation_f1") is not None:
            print(f"引用 F1：{s['citation_f1']:.3f}"
                  f"（精确率 {s['citation_precision'] * 100:.1f}% / "
                  f"召回率 {s['citation_recall'] * 100:.1f}%）")
        if s.get("hallucination_rate_pre") is not None:
            print(f"幻觉率：{s['hallucination_rate_pre'] * 100:.1f}%"
                  f"（自检前 {s['self_check_unsupported']}/{s['claims_total_before']} 条无据论断）"
                  f" → 残留 {s['hallucination_rate'] * 100:.1f}%"
                  f"（{s['support_claims'] - s['support_ok']}/{s['support_claims']}）")
        if s.get("avg_coverage") is not None:
            print(f"要点覆盖：{s['avg_coverage'] * 100:.1f}%")
        if s.get("format_cases"):
            print(f"四行格式：{s['format_ok']}/{s['format_cases']}"
                  + (f" → 缺 {', '.join(s['format_bad'])}" if s.get("format_bad") else ""))
        if s.get("leak_answer"):
            print(f"照抄格式示范：{len(s['leak_answer'])} 条 → {', '.join(s['leak_answer'])}")
        else:
            print("照抄格式示范：0 条")
        if s.get("violate_cases"):
            print(f"违规表述：{', '.join(s['violate_cases'])}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(description="增材制造 RAG 评估集")
    parser.add_argument("--cases", default=DEFAULT_CASES, help="用例文件路径")
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--id", action="append", help="只跑指定用例 id，可重复")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=None, help="覆盖 MAX_DISTANCE")
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--no-mmr", action="store_true")
    parser.add_argument("--no-rewrite", action="store_true")
    parser.add_argument("--no-state", action="store_true", help="不传会话状态，用于对比工艺粘性的作用")
    parser.add_argument("--no-expand", action="store_true", help="不做检索式扩展，用于对比召回效果")
    parser.add_argument("--no-decompose", action="store_true", help="不做多问句子查询拆分")
    parser.add_argument("--no-small-to-big", action="store_true", help="不做 small-to-big 相邻片段扩展")
    parser.add_argument("--s2b-top", type=int, default=None,
                        help="只对前 N 条命中做 small-to-big 扩展，其余保持 450 字片段")
    parser.add_argument("--no-rerank", action="store_true", help="关闭交叉编码器重排（需配置 RERANK_MODEL）")
    parser.add_argument("--long-context", action="store_true",
                        help="长上下文模式：整篇文献拼接（约 35k tokens，num_ctx=40960）")
    parser.add_argument("--show-query", action="store_true", help="打印改写后的问题")
    parser.add_argument("--out", default="eval_report.json")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if args.id:
        wanted = set(args.id)
        cases = [c for c in cases if c["id"] in wanted]
        if not cases:
            raise SystemExit(f"没有匹配的用例 id：{', '.join(args.id)}")
    if args.limit:
        cases = cases[: args.limit]

    rows = []
    for case in cases:
        row = run_case(case, args)
        rows.append(row)
        if args.mode == "full":
            print(f"[完成] {row['id']}  {row['seconds']:.1f}s")

    print()
    print_rows(rows, args)
    summary = summarize(rows, args.mode)
    summary["top_k"] = args.top_k
    print_summary(summary, args.mode, args.top_k)

    report = {
        "mode": args.mode,
        "config": {
            "top_k": args.top_k,
            "threshold": args.threshold,
            "hybrid": not args.no_hybrid,
            "mmr": not args.no_mmr,
            "rewrite": not args.no_rewrite,
        },
        "summary": summary,
        "cases": rows,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告已写入：{args.out}")


if __name__ == "__main__":
    main()
