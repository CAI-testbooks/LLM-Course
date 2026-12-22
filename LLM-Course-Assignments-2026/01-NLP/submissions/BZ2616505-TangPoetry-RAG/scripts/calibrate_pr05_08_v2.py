#!/usr/bin/env python3
"""Pre-inference source-only repair of the four failed V1 oracle cases.

No retrieval, model predictions, evaluation results or changes to accepted V1
files are used. Q31 is recalibrated as the matched contradictory-filter control.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import traceback
from pathlib import Path

import probe_pr05_03_embedding as p
import build_pr05_03b_vector_index as b
import build_pr05_04_hybrid as h
import build_pr05_08_evaluation as v

METHOD = "pr05-08-source-only-pre-inference-calibration-v2"
V1_SPEC_SHA = "a81b4bdc17fd647bd6bfeed57aa1b504aa44d2602e7e2784cc6dc57c480ce412"
V1_BUILDER_SHA = "c4549470d2d220e90de69eaab116c873399bdebe686b9bc43b23934d7f38f92e"
V1_GOLD_SHA = "8841e9a6964fec3f7996622b0e55255113955ff33df01e9523719f0e4affa7a1"
V1_REPORT_SHA = "de89f0086634b6d747df3f7b89686b216ec0006f58f981d68798697f10422096"
DOC_SHA = "289f615320cb090c8af2233329eaac5ebde78d3a36848588afee6b69e06f8e3f"
FAILED = {"Q10", "Q16", "Q18", "Q21"}
ALLOWED = FAILED | {"Q31"}
Q10_QUOTES = ("海内存知已，天涯若比邻", "海内存知己，天涯若比隣",
              "海内存知己，天涯若比邻", "天涯若比邻", "海内存知己", "海内存知已")
TITLE_RULES = {
    "Q16": (("竹里馆",), ("独坐幽篁里", "独坐幽篁", "弹琴复长啸")),
    "Q18": (("鹿柴", "鹿砦", "鹿寨"), ("空山不见人", "但闻人语响", "返景入深林", "复照青苔上")),
}
Q21_QUOTES = ("葡萄美酒夜光杯", "蒲萄美酒夜光杯", "蒲桃美酒夜光杯",
              "葡桃美酒夜光杯", "醉卧沙场君莫笑", "古来征战几人回", "美酒夜光杯")

def req(ok, msg):
    if not ok:
        raise ValueError(msg)

def accepted_v1(specpath, old):
    for path, digest in ((specpath, V1_SPEC_SHA), (Path(v.__file__), V1_BUILDER_SHA),
                         (old / "frozen_gold.json", V1_GOLD_SHA),
                         (old / "pr05_08_report.json", V1_REPORT_SHA)):
        req(path.is_file() and p.digest(path) == digest, "V1 pin mismatch: " + str(path))
    spec = b.read_json(specpath)
    cases = v.validate_spec(spec)
    gold = b.read_json(old / "frozen_gold.json")
    report = b.read_json(old / "pr05_08_report.json")
    req(report["status"] == "FAILED" and report["gold_sha256"] == V1_GOLD_SHA
        and report["input_pins"]["source_documents_sha256"] == DOC_SHA
        and "no inference was run" in report["error"]
        and not (old / "cases").exists() and "metrics" not in report,
        "V1 must be the exact pre-inference failure")
    req(gold["status"] == "FAILED" and gold["source_documents_scanned"] == h.DOC_COUNT
        and {x["case_id"] for x in gold["oracle_errors"]} == FAILED
        and len(gold["cases"]) == 36, "V1 oracle failure set differs")
    for c, row in zip(cases, gold["cases"]):
        req(all(row[k] == val for k, val in c.items()), "V1 case differs")
        req(row["oracle_consistent"] == (c["case_id"] not in FAILED), "V1 consistency mismatch")
    return spec, gold

def row_info(d):
    return {k: d[k] for k in ("document_id", "source_occurrence_id", "source_dataset_id",
                              "title_as_recorded", "author_as_recorded", "source_text_sha256")} | {
        "source_excerpt": d["source_text"][:240]}

def usable_title(t):
    return isinstance(t, str) and 2 <= len(t.strip()) <= 80 and not any(ch in t for ch in "《》\r\n")

def collect_source_candidates(path, norm, expected_count):
    """Read raw source witnesses, not the FAISS or SQLite retrieval results."""
    qs10 = [norm(q) for q in Q10_QUOTES]
    qs21 = [norm(q) for q in Q21_QUOTES]
    rules = {k: ([norm(a) for a in aliases], [norm(q) for q in quotes])
             for k, (aliases, quotes) in TITLE_RULES.items()}
    found = {"Q10": [[] for _ in qs10], "Q21": [[] for _ in qs21],
             "diagnostic_only": {"Q16": [], "Q18": [], "Q21": []}}
    for k, (_, quotes) in rules.items():
        found[k] = [[] for _ in quotes]
    target_author = norm("王维")
    target_q21 = norm("王翰")
    seen = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            did = d["document_id"]
            req(did not in seen and d["historical_approval"] is False, "Duplicate or approved source witness")
            req(p.text_hash(d["source_text"]) == d["source_text_sha256"], "Source text hash mismatch")
            seen.add(did)
            title = norm(d["title_as_recorded"] or "")
            author = norm(d["author_as_recorded"] or "")
            body = norm(d["source_text"])
            dataset = d["source_dataset_id"]
            for i, q in enumerate(qs10):
                if q in body:
                    found["Q10"][i].append(row_info(d))
            for k, (aliases, quotes) in rules.items():
                if (any(a in title for a in aliases) and author == target_author) or any(q in body for q in quotes):
                    if len(found["diagnostic_only"][k]) < 50:
                        found["diagnostic_only"][k].append(row_info(d))
                if author == target_author and usable_title(d["title_as_recorded"]) and any(a in title for a in aliases):
                    for i, q in enumerate(quotes):
                        if q in body:
                            found[k][i].append(row_info(d))
            # Preserve the originally declared data-source and author filters.
            if any(q in body for q in qs21) and len(found["diagnostic_only"]["Q21"]) < 50:
                found["diagnostic_only"]["Q21"].append(row_info(d))
            if dataset == "chinese_poetry_b2" and author == target_q21:
                for i, q in enumerate(qs21):
                    if q in body:
                        found["Q21"][i].append(row_info(d))
            if len(seen) % 50000 == 0:
                print(f"[CALIBRATION] Scanned {len(seen):,} source witnesses", flush=True)
    req(len(seen) == expected_count, "Full source witness count mismatch")
    return found

def calibrate(spec, found, norm, audit):
    """Deterministic source-only selection, no scores or retrieval API."""
    out = copy.deepcopy(spec)
    cases = {c["case_id"]: c for c in out["cases"]}
    trials = {}
    selections = {}
    audit["candidate_trials"] = trials
    audit["selections"] = selections
    # A real unfiltered hit and no contradictory-author hit are both necessary.
    trials["Q10"] = [{"quote": q, "matches": rows,
                      "eligible": any(norm(r["author_as_recorded"] or "") == norm("王勃") for r in rows)
                      and not any(norm(r["author_as_recorded"] or "") == norm("孟郊") for r in rows)}
                     for q, rows in zip(Q10_QUOTES, found["Q10"])]
    def first(key):
        for row in trials[key]:
            if row["eligible"]:
                return row
        raise ValueError("No source-attested predeclared repair for " + key + "; review candidate_trials, do not evaluate")
    pick = first("Q10")
    q = pick["quote"]
    for key in ("Q10", "Q31"):
        c = cases[key]
        c["question"] = c["question"].replace(c["gold_predicate"]["quote"], q)
        c["gold_predicate"]["quote"] = q
    selections["Q10"] = pick
    selections["Q31"] = {"paired_with": "Q10", "quote": q, "author": "孟郊",
                         "unfiltered_match_count": len(pick["matches"]), "filtered_match_count": 0}
    for key, (aliases, quotes) in TITLE_RULES.items():
        trials[key] = [{"quote": q, "matches": rows, "eligible": bool(rows)}
                       for q, rows in zip(quotes, found[key])]
        pick = first(key)
        # Prefer a recorded title beginning with the originally named poem;
        # otherwise choose the shortest recorded matching title (stable lexical tie).
        def title_key(t):
            n = norm(t)
            return (not n.startswith(norm(aliases[0])), len(n), n, t)
        title = min({r["title_as_recorded"].strip() for r in pick["matches"]}, key=title_key)
        c = cases[key]
        c["question"] = f"请给出《{title}》中含有“{pick['quote']}”的原文与出处。"
        c["gold_predicate"] = {"title_prefix": title, "quote": pick["quote"]}
        selections[key] = {"title": title, **pick}
    trials["Q21"] = [{"quote": q, "matches": rows, "eligible": bool(rows)}
                     for q, rows in zip(Q21_QUOTES, found["Q21"])]
    pick = first("Q21")
    c = cases["Q21"]
    c["question"] = c["question"].replace(c["gold_predicate"]["quote"], pick["quote"])
    c["gold_predicate"]["quote"] = pick["quote"]
    selections["Q21"] = pick
    out["benchmark_version"] = "pr05-08-fixed-source-oracle-36-v2"
    out["notes"] = spec["notes"] + " V2 calibrates four zero-match V1 items and the dependent Q31 control using only original source witnesses, before any model comparison."
    out["calibration"] = {"method": METHOD, "source_documents_sha256": DOC_SHA,
                          "original_spec_sha256": V1_SPEC_SHA, "original_failed_gold_sha256": V1_GOLD_SHA,
                          "original_failed_report_sha256": V1_REPORT_SHA,
                          "allowed_case_changes": sorted(ALLOWED), "model_outputs_used": False}
    original = {c["case_id"]: c for c in spec["cases"]}
    changes = []
    for c in v.validate_spec(out):
        old = original[c["case_id"]]
        req(c["category"] == old["category"] and c["expected_decision"] == old["expected_decision"]
            and c["filters"] == old["filters"], "Category, expectation or filter changed")
        if c != old:
            req(c["case_id"] in ALLOWED, "Unapproved case change " + c["case_id"])
            changes.append({"case_id": c["case_id"], "before": old, "after": c})
    req({x["case_id"] for x in changes} == ALLOWED, "Expected exactly five transparent case changes")
    audit["changes"] = changes
    return out

def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    audit = {"stage": "PR05-08-V2-CALIBRATION", "status": "FAILED", "method": METHOD,
             "generated_at": b.utc(), "model_inference_used": False, "retrieval_used": False}
    try:
        spec, oldgold = accepted_v1(args.spec, args.failed_run)
        for name in ("frozen_gold.json", "pr05_08_report.json"):
            shutil.copyfile(args.failed_run / name, root / ("v1_" + name))
        shutil.copyfile(args.spec, root / "v1_benchmark_spec.json")
        req(p.digest(args.documents) == DOC_SHA, "Accepted source document file mismatch")
        conv = h.load_converter()
        norm = lambda x: h.normalize(x, conv)
        found = collect_source_candidates(args.documents, norm, h.DOC_COUNT)
        # Persist candidate diagnostics even if any choice cannot be made.
        b.atomic_json(root / "source_candidate_diagnostics.json", found)
        revised = calibrate(spec, found, norm, audit)
        b.atomic_json(root / "benchmark_spec_v2.json", revised)
        # Full independent oracle scan, including all 31 unchanged cases.
        gold = v.build_gold(args.documents, v.validate_spec(revised), norm, h.DOC_COUNT)
        b.atomic_json(root / "frozen_gold_v2.json", gold)
        req(gold["status"] == "PASSED", "V2 source oracle inconsistent; no model inference")
        old_by = {c["case_id"]: c for c in oldgold["cases"]}
        for c in gold["cases"]:
            if c["case_id"] not in ALLOWED:
                req(c == old_by[c["case_id"]], "Unchanged case gold changed")
        req(p.digest(args.documents) == DOC_SHA, "Source bytes changed during calibration")
        audit.update({"status": "PASSED", "source_documents_scanned": h.DOC_COUNT,
                      "case_count": 36, "answerable_cases": 24, "refusal_cases": 12,
                      "unchanged_cases": 31, "changed_cases": 5,
                      "revised_spec_sha256": p.digest(root / "benchmark_spec_v2.json"),
                      "revised_gold_sha256": p.digest(root / "frozen_gold_v2.json"),
                      "source_inputs_unchanged": True})
        for c in gold["cases"]:
            if c["case_id"] in ALLOWED:
                print(f"[V2 GOLD] {c['case_id']} | {c['question']} | matches={c['source_match_count']}", flush=True)
    except Exception as exc:
        audit["error"] = str(exc)
        audit["traceback"] = traceback.format_exc()
        raise
    finally:
        audit["output_artifact_sha256"] = {f.name: p.digest(f) for f in sorted(root.iterdir())
                                            if f.is_file() and f.name != "calibration_report.json"}
        b.atomic_json(root / "calibration_report.json", audit)
        print("V2 CALIBRATION " + audit["status"], flush=True)
    return audit

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("spec", "failed-run", "documents", "output"):
        ap.add_argument("--" + k, type=Path, required=True)
    try:
        run(ap.parse_args())
    except (Exception, KeyboardInterrupt) as exc:
        print("CALIBRATION STOPPED: " + str(exc), file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
