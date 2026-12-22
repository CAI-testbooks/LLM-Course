# -*- coding: utf-8 -*-
"""只重跑验证集调参，更新 results/validation_tuning.json 与验证集图。

用法：python tools/rerun_validation.py [--concurrency 3]
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import EVAL_FILES, RESULTS_DIR  # noqa: E402
from evaluate import (  # noqa: E402
    Caller,
    V2_CANDIDATES,
    build_units,
    make_splits,
    plot_validation,
    ratio,
    run_one,
)
from rag_chat import ECGRAGChat  # noqa: E402
from config import FIG_DIR  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    test_units, val_units = {}, {}
    for key, name in EVAL_FILES.items():
        units = build_units(key, name, max_turns=4)
        test_units[key] = units
        val_units[key] = units
    val_samples, _, _ = make_splits(test_units, val_units, seed=20261120)
    print(f"[验证] 样本 {len(val_samples)} 条", flush=True)

    engine = ECGRAGChat(group="main", top_k=4, retrieval_mode="dense", load_llm=True)
    caller = Caller(engine.llm)

    results = {}
    best = None
    for cand in V2_CANDIDATES:
        cfg = {"use_rag": True, "top_k": cand["top_k"], "mode": cand["mode"], "group": "main"}
        recs = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(run_one, caller, engine, s, "rag_v2_val", cfg) for s in val_samples]
            for f in as_completed(futs):
                recs.append(f.result())
        acc = ratio(
            sum(r["judge"]["correct"] for r in recs if r["judge"].get("raw_ok")),
            sum(1 for r in recs if r["judge"].get("raw_ok")),
        )
        cfg["accuracy"] = acc
        cfg["n"] = len(recs)
        results[cand["label"]] = cfg
        print(f"  {cand['label']}: accuracy={acc} (n={len(recs)})", flush=True)
        if best is None or (acc or 0) > (best[1].get("accuracy") or 0):
            best = (cand, cfg)

    chosen = best[0]
    print(f"[验证] 选定：{chosen['label']}", flush=True)
    with (RESULTS_DIR / "validation_tuning.json").open("w", encoding="utf-8") as f:
        json.dump({"candidates": V2_CANDIDATES, "results": results, "chosen": chosen},
                  f, ensure_ascii=False, indent=2)
    plot_validation(results, FIG_DIR / "validation_accuracy.png")
    print("[输出] validation_tuning.json / validation_accuracy.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
