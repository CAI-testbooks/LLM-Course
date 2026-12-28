# -*- coding: utf-8 -*-
"""重跑 RAG-HM（hybrid + 术语扩展 + 引用约束 + 多轮检索上下文）测试组并合并结果。

只替换 evaluation_details.jsonl 中 group=rag_hm 的记录，其他组保持不变；
随后重算指标、写回 CSV/summary/图表。

用法：python tools/rerun_rag_hm.py [--concurrency 3]
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import EVAL_FILES, FIG_DIR, MAX_NEW_TOKENS, RESULTS_DIR, SEED, TEMPERATURE  # noqa: E402
from evaluate import (  # noqa: E402
    Caller,
    build_units,
    compute_metrics,
    judge_support,
    make_splits,
    plot_groups,
    plot_refusal,
    read_json,
    run_one,
)
from rag_chat import ECGRAGChat  # noqa: E402
from plot_results import plot_refusal_by_source  # noqa: E402

GROUP = "rag_hm"
ORDER = ["baseline", "rag_v1", "rag_v2", "rag_qe", "rag_hybrid", "rag_hc", "rag_hm", "ablation"]
CFG = {"use_rag": True, "top_k": 4, "mode": "hybrid", "group": "main",
       "expand": True, "strict_citations": True, "history_query": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    units = {k: build_units(k, name, max_turns=4) for k, name in EVAL_FILES.items()}
    _, test_samples, _ = make_splits(units, units, seed=SEED)
    keep = set(read_json(RESULTS_DIR / "split.json")["test_sids"])
    test_samples = [s for s in test_samples if s["sid"] in keep]
    print(f"[RAG-HM] 测试样本 {len(test_samples)} 条", flush=True)

    engine = ECGRAGChat(group="main", top_k=4, retrieval_mode="hybrid",
                        load_llm=True, use_query_expansion=True,
                        strict_citations=True, use_history_query=True)
    caller = Caller(engine.llm)

    recs = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(run_one, caller, engine, s, GROUP, CFG) for s in test_samples]
        for i, f in enumerate(as_completed(futs), 1):
            recs.append(f.result())
            if i % 10 == 0:
                print(f"  进度 {i}/{len(test_samples)}", flush=True)
    recs.sort(key=lambda r: r["sid"])

    print("[RAG-HM] 计算 silver support set", flush=True)
    silver_new = {}
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(judge_support, caller, r): r["sid"] for r in recs}
        for f in as_completed(futs):
            silver_new[futs[f]] = f.result()

    details_path = RESULTS_DIR / "evaluation_details.jsonl"
    old = [json.loads(line) for line in details_path.open(encoding="utf-8")]
    merged = [r for r in old if r["group"] != GROUP]
    for r in recs:
        merged.append({**r, "silver_support": silver_new.get(r["sid"], [])})
    merged.sort(key=lambda r: (ORDER.index(r["group"]) if r["group"] in ORDER else 99, r["sid"]))

    with details_path.open("w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    silver_by_group = {}
    for g in ORDER:
        silver_by_group[g] = {r["sid"]: r.get("silver_support", []) for r in merged if r["group"] == g}
    metrics = [
        compute_metrics([r for r in merged if r["group"] == g],
                        silver_by_group[g], g, has_silver=(g != "baseline"))
        for g in ORDER
    ]

    csv_path = RESULTS_DIR / "evaluation_results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    plot_groups(metrics, FIG_DIR / "test_group_comparison.png")
    plot_refusal(metrics, FIG_DIR / "refusal_and_citation.png")
    plot_refusal_by_source()

    header = ["组别", "n", "准确率", "引用F1", "幻觉率", "拒答率", "应拒答未拒答", "无引用率"]
    rows = []
    for m in metrics:
        fmt = lambda v, p=True: "N/A" if v is None else (f"{v:.2%}" if p else f"{v:.4f}")  # noqa: E731
        rows.append([m["group_label"], m["n_samples"], fmt(m["accuracy"]),
                     fmt(m["citation_f1"], False), fmt(m["hallucination_rate"]),
                     fmt(m["refusal_rate"]), fmt(m["violation_rate"]), fmt(m["no_citation_rate"])])
    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    md_table = "\n".join(md)

    with (RESULTS_DIR / "summary.md").open("w", encoding="utf-8") as f:
        f.write("# 评估结果\n\n")
        f.write(f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"- 模型：{engine.llm.model_id}（device={engine.llm.device}）\n")
        f.write("- 检索：RAG-v1=4 dense；RAG-v2 复用验证集选定配置；"
                "RAG-QE=4 dense + 中英术语扩展；RAG-H=4 hybrid + 中英术语扩展；"
                "RAG-HC=4 hybrid + 中英术语扩展 + 引用约束；"
                "RAG-HM=4 hybrid + 中英术语扩展 + 引用约束 + 多轮检索上下文；Ablation=4 dense\n")
        f.write(f"- max_new_tokens={MAX_NEW_TOKENS}，temperature={TEMPERATURE}，seed={SEED}\n")
        f.write(f"- 测试样本={len(test_samples)}，验证样本=36\n\n")
        f.write(md_table + "\n")

    cfg_path = RESULTS_DIR / "experiment_config.json"
    if cfg_path.exists():
        ec = read_json(cfg_path)
        groups = ec.setdefault("groups", {})
        groups[GROUP] = CFG
        with cfg_path.open("w", encoding="utf-8") as f:
            json.dump(ec, f, ensure_ascii=False, indent=2)

    print(md_table)
    print("[输出] evaluation_results.csv / evaluation_details.jsonl / summary.md / figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
