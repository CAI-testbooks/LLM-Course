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
"""

import argparse
import json
import os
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


def _rank_of(hits, accept_docs):
    """第一个命中 accept_docs 的排名（从 1 开始），没命中返回 None。"""
    if not accept_docs:
        return None
    for rank, hit in enumerate(hits, 1):
        doc = _doc_of(hit)
        if any(a in doc for a in accept_docs):
            return rank
    return None


def _leaks(hits, reject_docs):
    if not reject_docs:
        return []
    found = []
    for hit in hits:
        doc = _doc_of(hit)
        for bad in reject_docs:
            if bad in doc and bad not in found:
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
        # 要点三层判定：in_context 在检索模式也能算，in_answer/grounded 需要生成
        "points": _point_report(case.get("points") or [], hits, answer),
        "seconds": round(elapsed, 2),
    }

    if args.mode == "full" and answer is not None:
        cite = meta.get("citations") or {}
        row.update({
            "answer": answer,
            "citation_ok": bool(cite.get("ok")),
            "citation_invalid": cite.get("invalid") or [],
            "coverage": _coverage(answer, case.get("must_say")),
            "violations": _violations(answer, case.get("must_not_say")),
            "format_missing": _format_missing(answer),
            "example_leak": _example_leak(answer),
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


def print_summary(s, mode, top_k=5):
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
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None, help="覆盖 MAX_DISTANCE")
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--no-mmr", action="store_true")
    parser.add_argument("--no-rewrite", action="store_true")
    parser.add_argument("--no-state", action="store_true", help="不传会话状态，用于对比工艺粘性的作用")
    parser.add_argument("--no-expand", action="store_true", help="不做检索式扩展，用于对比召回效果")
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
