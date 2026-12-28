# -*- coding: utf-8 -*-
"""交互日志回顾与失败候选回流。

用法：
    python review_logs.py                    # 打印统计 + 导出 data/logs/eval_candidates.jsonl
    python review_logs.py --out cand.jsonl

候选来自 data/logs/interactions.jsonl（由 app.py 自动写入）与 feedback.jsonl（👍/👎）。
导出的是「评估集候选」而不是直接可用用例：需要人工补 accept_docs / should_reject /
must_say 等标注后再并入 eval_cases.json。
"""

import argparse
import json
import os
from collections import Counter

from amrag.chatlog import (
    FEEDBACK_FILE,
    INTERACTION_FILE,
    failure_reasons,
    load_feedback,
    load_interactions,
)

DEFAULT_OUT = os.path.join("data", "logs", "eval_candidates.jsonl")


def _feedback_map(feedback):
    """ref -> 最新 rating；只要出现过 down 就记 down（避免重复点击冲掉负反馈）。"""
    out = {}
    for rec in feedback:
        ref = rec.get("ref")
        if not ref:
            continue
        if rec.get("rating") == "down":
            out[ref] = "down"
        elif ref not in out:
            out[ref] = rec.get("rating")
    return out


def summarize(interactions, feedback_map):
    rejected = [r for r in interactions if r.get("rejected")]
    intent_counter = Counter(r.get("intent") or "unknown" for r in rejected)
    weak = [r for r in interactions if (r.get("support_rate") is not None
                                        and r.get("support_rate") < 1.0)]
    bad_cite = [r for r in interactions if r.get("cite_ok") is False]
    errors = [r for r in interactions if r.get("error")]
    times = [r["seconds"] for r in interactions if r.get("seconds") is not None]
    ratings = Counter(feedback_map.values())
    print(f"交互记录：{len(interactions)} 条")
    if times:
        print(f"平均耗时：{sum(times) / len(times):.2f}s")
    print(f"被拒答：{len(rejected)} 条  按判定：{dict(intent_counter)}")
    print(f"弱支撑引用：{len(weak)} 条")
    print(f"引用无效：{len(bad_cite)} 条")
    print(f"运行报错：{len(errors)} 条")
    print(f"用户反馈：👍 {ratings.get('up', 0)} / 👎 {ratings.get('down', 0)}")


def build_candidates(interactions, feedback_map):
    candidates = []
    for rec in interactions:
        reasons = failure_reasons(rec, feedback_map)
        if not reasons:
            continue
        candidates.append({
            "id": f"log-{len(candidates) + 1}",
            "query": rec.get("question"),
            "process": rec.get("process") or "全部",
            "note": "日志候选：" + "；".join(reasons),
            "reasons": reasons,
            "log_id": rec.get("id"),
            "ts": rec.get("ts"),
            "intent": rec.get("intent"),
            "feedback": feedback_map.get(rec.get("id")),
            "support_rate": rec.get("support_rate"),
            "answer_excerpt": (rec.get("answer") or "")[:200],
        })
    return candidates


def main():
    ap = argparse.ArgumentParser(description="交互日志统计与失败候选导出")
    ap.add_argument("--log", default=INTERACTION_FILE, help="interactions.jsonl 路径")
    ap.add_argument("--feedback", default=FEEDBACK_FILE, help="feedback.jsonl 路径")
    ap.add_argument("--out", default=DEFAULT_OUT, help="候选输出路径（jsonl）")
    args = ap.parse_args()

    interactions = load_interactions(args.log)
    feedback_map = _feedback_map(load_feedback(args.feedback))
    if not interactions:
        print(f"没有交互记录：{args.log}（先用界面提问几次，日志会自动写入）")
        return

    summarize(interactions, feedback_map)
    candidates = build_candidates(interactions, feedback_map)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\n失败候选：{len(candidates)} 条 → {args.out}")
    for c in candidates[:5]:
        print(f"  [{c['id']}] {c['note']} | {str(c['query'])[:44]}")
    print("\n下一步：人工核对候选，补 accept_docs / should_reject / must_say 等标注后并入 eval_cases.json。")


if __name__ == "__main__":
    main()
