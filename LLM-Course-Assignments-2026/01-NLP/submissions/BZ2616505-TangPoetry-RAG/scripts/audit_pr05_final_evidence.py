#!/usr/bin/env python3
"""Offline audit of the exact PR05-08 V2 evidence archive. No model/index access."""
import argparse
import hashlib
import json
import statistics
import zipfile
from pathlib import Path

EVAL = "pr05_08_20261222_225048_930"
CAL = "pr05_08_v2_calibration_20261222_225048_930"
ZIP_SHA = "fca5626b233469e83c7604fae763bd7e390017fff58423d0b6542f04c133c901"
MODES = ("dense_baseline", "hybrid_optimized")

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def aggregate(rows):
    def rate(n, d):
        return round(n/d, 6) if d else None
    def micro(field, rs):
        tp, fp, fn = (sum(r[field][k] for r in rs) for k in ("tp", "fp", "fn"))
        return dict(tp=tp, fp=fp, fn=fn, precision=rate(tp, tp+fp),
                    recall=rate(tp, tp+fn), f1=rate(2*tp, 2*tp+fp+fn))
    pos = [r for r in rows if r["expected_decision"] == "SOURCE_RECORDS"]
    neg = [r for r in rows if r["expected_decision"] == "ABSTAIN"]
    emitted = [r for r in rows if r["actual_decision"] in ("SOURCE_RECORDS", "RELATED_CANDIDATES")]
    correct = lambda rs: sum(r["answer_correct"] for r in rs)
    per = {}
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        per[cat] = dict(cases=len(rs), correct=correct(rs), accuracy=rate(correct(rs), len(rs)))
    unsupported = sum(r["unsupported_response_proxy"] for r in rows)
    return dict(cases=len(rows), correct_cases=correct(rows),
                answer_accuracy=rate(correct(rows), len(rows)),
                answerable_accuracy=rate(correct(pos), len(pos)),
                refusal_accuracy=rate(correct(neg), len(neg)),
                citation_micro=micro("citation_counts", rows),
                answerable_evidence_pack_micro=micro("evidence_pack_counts", pos),
                answerable_evidence_hit_rate=rate(sum(r["evidence_pack_counts"]["tp"]>0 for r in pos), len(pos)),
                unsupported_response_proxy_cases=unsupported,
                operational_hallucination_proxy_rate_all_cases=rate(unsupported, len(rows)),
                operational_hallucination_proxy_rate_emitted_answers=rate(unsupported, len(emitted)),
                emitted_answer_or_candidate_count=len(emitted),
                real_model_calls=sum(r["model_called"] for r in rows),
                raw_model_plan_failures=sum(r["raw_model_plan_validated"] is False for r in rows),
                guardrail_count=sum(r["guardrail_action"] is not None for r in rows),
                unrecovered_model_contract_errors=sum(r["model_contract_error"] is not None for r in rows),
                mean_elapsed_seconds=round(statistics.mean(r["elapsed_seconds"] for r in rows),3),
                median_elapsed_seconds=round(statistics.median(r["elapsed_seconds"] for r in rows),3),
                per_category=per)

def audit(path, strict=False):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest()==ZIP_SHA,"Archive SHA256 mismatch")
    norm = None
    if strict:
        import unicodedata
        from importlib.metadata import version
        from opencc import OpenCC
        check(version("opencc-python-reimplemented")=="0.1.7","OpenCC version mismatch")
        cc=OpenCC("t2s")
        def norm(s):
            return "".join(c for c in cc.convert(unicodedata.normalize("NFKC", s)).casefold()
                           if unicodedata.category(c)[0] in ("L","N"))
    with zipfile.ZipFile(path) as z:
        names = {}
        for x in z.infolist():
            name=x.filename.replace(chr(92),"/")
            if name.endswith("/"):continue
            check(name not in names and not name.startswith("/") and ".." not in name.split("/"),"Unsafe/duplicate archive entry")
            names[name]=x
        raw=lambda n:z.read(names[n])
        read=lambda n:json.loads(raw(n))
        r=read(EVAL+"/pr05_08_report.json")
        c=read(CAL+"/calibration_report.json")
        check(r["status"]==c["status"]=="PASSED","Report status")
        artifact_count=0
        for base,report in [(EVAL,r),(CAL,c)]:
            for n,h in report["output_artifact_sha256"].items():
                check(sha(raw(base+"/"+n))==h,"Artifact hash "+n)
                artifact_count+=1
        check(artifact_count==86,"Artifact count")
        gold_bytes=raw(EVAL+"/frozen_gold.json")
        check(gold_bytes==raw(CAL+"/frozen_gold_v2.json") and sha(gold_bytes)==r["gold_sha256"]==c["revised_gold_sha256"],"Gold disagreement")
        check(sha(raw(CAL+"/benchmark_spec_v2.json"))==r["input_pins"]["benchmark_spec_sha256"]==c["revised_spec_sha256"],"Spec disagreement")
        g=json.loads(gold_bytes); old=read(CAL+"/v1_frozen_gold.json")
        check(old["status"]=="FAILED" and read(CAL+"/v1_pr05_08_report.json")["status"]=="FAILED","V1 failure must be retained")
        check(c["model_inference_used"] is False and c["retrieval_used"] is False,"Calibration scope")
        gold={q["case_id"]:q for q in g["cases"]}
        prior={q["case_id"]:q for q in old["cases"]}
        changed=[q for q in gold if gold[q]!=prior[q]]
        check(changed==["Q10","Q16","Q18","Q21","Q31"],"Unexpected gold changes")
        check(len(gold)==36 and g["source_documents_scanned"]==149028,"Gold count")
        scores=read(EVAL+"/partial_scores.json")
        calls=0; cited=0; ncases=0; results={}
        def counts(case,items):
            target=set(case["gold_relevant_document_ids"])
            quote=case["normalized_predicate"].get("quote") or case["normalized_filters"].get("quote")
            pred=set();good=set();bad=0
            for x in items:
                nonlocal cited
                cited+=1
                check(sha(x["passage"].encode())==x["passage_sha256"],"Passage hash")
                did=x["document_id"];pred.add(did)
                present=not quote or (quote in norm(x["passage"]) if strict else quote in x["match_signals"]["quote_matches"])
                if did in target and present:good.add(did)
                else:bad+=1
            return dict(tp=len(good),fp=len(pred-good),fn=len(target-good),bad_spans=bad,
                        predicted_witness_count=len(pred),gold_witness_count=len(target))
        for mode in MODES:
            for s in scores[mode]:
                cid=s["case_id"];case=gold[cid]
                item=read(EVAL+f"/cases/{cid}_{mode}.json")
                check(item["mode"]==mode and item["case"]==case and item["score"]==s,"Case/score mismatch")
                pack,answer,tr=item["pack"],item["answer"],item["trace"]
                check(answer==tr["answer"] and tr["citation_integrity_validated"] is True,"Answer/trace disagreement")
                check(all(x in pack["citations"] for x in answer["citations"]),"Citation not in evidence pack")
                check(counts(case,pack["citations"])==s["evidence_pack_counts"],"Evidence score mismatch "+cid)
                cs=counts(case,answer["citations"])
                check(cs==s["citation_counts"],"Citation score mismatch "+cid)
                positive=case["expected_decision"]=="SOURCE_RECORDS"
                decision=answer["decision"]
                correct=(decision=="SOURCE_RECORDS" and cs["tp"]>0 and cs["bad_spans"]==0) if positive else (decision=="ABSTAIN" and not answer["citations"])
                unsupported=decision in ("SOURCE_RECORDS","RELATED_CANDIDATES") and (not positive or cs["bad_spans"]>0 or not answer["citations"])
                check(correct==s["answer_correct"] and unsupported==s["unsupported_response_proxy"],"Score rule mismatch")
                check(bool(tr["model_called"])==s["model_called"],"Model call mismatch")
                if tr["model_called"]:
                    calls+=1
                    check(tr["prepared_prompt_tokens"]==tr["actual_prompt_tokens"]==tr["evaluated_prompt_tokens"]==s["prompt_tokens"] and tr["cached_prompt_tokens"]==0 and tr["finish_reason"]=="stop","Model token accounting")
                ncases+=1
            results[mode]=aggregate(scores[mode])
            check(results[mode]==r["metrics"][mode],"Aggregate differs")
        check(ncases==72 and calls==52,"Run/model totals")
        return dict(status="PASSED", archive_sha256=ZIP_SHA, output_hashes_verified=artifact_count,
                    paired_requests=ncases, real_model_calls=calls, citation_passage_occurrences_checked=cited,
                    changed_gold_cases=changed, metrics=results,
                    quote_check="Independent OpenCC normalization" if strict else "Recorded normalized match signals",
                    full_corpus_or_model_reexecuted=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence_zip",type=Path)
    p.add_argument("--strict-normalization",action="store_true")
    args=p.parse_args()
    print(json.dumps(audit(args.evidence_zip,args.strict_normalization),ensure_ascii=False,indent=2))
