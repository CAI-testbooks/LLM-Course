#!/usr/bin/env python3
"""Paired source-bounded RAG evaluation with a pre-inference witness oracle."""
from __future__ import annotations
import argparse
import copy
import json
import statistics
import sys
import time
import traceback
from pathlib import Path
import probe_pr05_03_embedding as p
import build_pr05_03b_vector_index as b
import build_pr05_04_hybrid as h
import build_pr05_05_evidence as e
import build_pr05_06_rag as g
import pr05_07_chat as chat
import build_pr05_07_system as s

METHOD="pr05-08-paired-source-witness-benchmark-v1"
MODES=("dense_baseline","hybrid_optimized")
HIST="UNADJUDICATED_HISTORICAL_CLAIM"
EXPECTED_COUNTS={"TITLE_AUTHOR":6,"QUOTE":6,"TITLE_AND_QUOTE":6,"SOURCE_FILTER":6,
                 "ABSENT_TITLE":3,"ABSENT_QUOTE":3,"CONTRADICTORY_FILTER":3,HIST:3}
def req(ok,message):
    if not ok:raise ValueError(message)

def verify_inputs(args):
    prior=s.verify_inputs(args)
    accepted=b.read_json(args.accepted_manifest)
    r=b.read_json(args.dialogue/"pr05_07_report.json")
    req(r["stage"]=="PR05-07" and r["status"]=="PASSED" and r["method"]==accepted["method"]
        and r["input_pins"]==prior and r["source_inputs_unchanged"] is True,
        "Accepted PR05-07 report/pins mismatch")
    for field in ("builder_sha256","chat_sha256","ui_sha256"):
        req(prior[field]==accepted["expected_"+field],"Accepted PR05-07 code mismatch: "+field)
    m=r["multiturn"]; l=r["long_context"]
    req(m["status"]=="PASSED" and m["turns"]==accepted["expected_turns"]==9
        and m["real_qwen_calls"]==6 and m["contextual_followups"]==3
        and m["raw_model_contract_validated_count"]==5 and m["guardrail_cases"]==["b_history"]
        and m["guardrail_application_count"]==1 and m["effective_model_plan_validated_count"]==6
        and m["citation_count_total"]==24 and m["session_isolation_verified"] is True
        and len(m["turn_status"])==9 and set(m["turn_status"].values())=={"PASSED"},"Accepted multi-turn results mismatch")
    req(l["status"]=="PASSED" and l["actual_prompt_tokens"]==l["evaluated_prompt_tokens"]==accepted["expected_prompt_tokens"]==34155
        and l["cached_prompt_tokens"]==0 and l["strict_correct_retrievals"]==3 and l["strict_retrieval_passed"] is True
        and l["real_preceding_turn_verified"] is True and l["finish_reason"]=="stop","Accepted long context results mismatch")
    req(r["output_artifact_sha256"]==accepted["accepted_report_artifacts"],"PR05-07 output manifest differs from the accepted console report")
    for name,digest in r["output_artifact_sha256"].items():
        path=args.dialogue/name
        req(path.is_file() and p.digest(path)==digest,"Accepted PR05-07 output changed: "+name)
    return {"method":METHOD,"pr05_07_report_sha256":p.digest(args.dialogue/"pr05_07_report.json"),
            "accepted_pr05_07_artifacts_verified":len(r["output_artifact_sha256"]),"pr05_07_input_pins":prior,
            "accepted_manifest_sha256":p.digest(args.accepted_manifest),"benchmark_spec_sha256":p.digest(args.spec),
            "evaluation_builder_sha256":p.digest(Path(__file__)),"source_documents_sha256":p.digest(args.corpus/"documents.jsonl")}

def validate_spec(spec):
    from collections import Counter
    cases=spec["cases"]
    req(spec["case_count"]==len(cases)==36 and spec["frozen_before_model_inference"] is True,"Benchmark size/freeze mismatch")
    req(Counter(c["category"] for c in cases)==EXPECTED_COUNTS,"Benchmark category counts changed")
    req([c["case_id"] for c in cases]==[f"Q{i:02d}" for i in range(1,37)],"Benchmark IDs changed")
    req(len({c["question"] for c in cases})==36,"Duplicate questions")
    for c in cases:
        req(c["expected_decision"]==("SOURCE_RECORDS" if c["category"] in list(EXPECTED_COUNTS)[:4] else "ABSTAIN"),"Category/expectation mismatch")
        req(0<len(c["question"])<=256 and set(c["filters"])<=chat.FILTER_KEYS,"Invalid benchmark query")
        req(set(c["gold_predicate"])<={"title_prefix","title_exact","quote"} and c["gold_predicate"],"Invalid oracle predicate")
        req(not any(x in c["question"] for x in ("静夜思","春晓","江行无题")),"Previously used diagnostic poem")
    return cases

def normalize_rule(case,norm):
    pred={k:norm(v) for k,v in case["gold_predicate"].items()}
    filters={k:(v if k=="dataset" else norm(v)) for k,v in case["filters"].items()}
    req(all(pred.values()) and all(filters.values()),"Empty oracle condition")
    return pred,filters

def matches_source(title,author,body,dataset,pred,filters):
    return (not pred.get("title_prefix") or title.startswith(pred["title_prefix"])) and \
           (not pred.get("title_exact") or title==pred["title_exact"]) and \
           (not pred.get("quote") or pred["quote"] in body) and \
           (not filters.get("title") or title==filters["title"]) and \
           (not filters.get("author") or author==filters["author"]) and \
           (not filters.get("quote") or filters["quote"] in body) and \
           (not filters.get("dataset") or dataset==filters["dataset"])

def build_gold(docpath,cases,norm,expected_count=None):
    # Deliberately scan source witness JSONL; do not call any retrieval/index/model API.
    rules=[normalize_rule(c,norm) for c in cases]
    found=[[] for _ in cases]; seen=set(); count=0
    with docpath.open(encoding="utf-8") as f:
        for line in f:
            d=json.loads(line);did=d["document_id"]
            req(did not in seen and d["historical_approval"] is False,"Duplicate/unapproved source witness")
            req(p.text_hash(d["source_text"])==d["source_text_sha256"],"Source text changed")
            seen.add(did);count+=1
            title=norm(d["title_as_recorded"] or "");author=norm(d["author_as_recorded"] or "")
            body=norm(d["source_text"]);ds=d["source_dataset_id"]
            for i,(pred,filters) in enumerate(rules):
                if matches_source(title,author,body,ds,pred,filters):
                    found[i].append({"document_id":did,"source_occurrence_id":d["source_occurrence_id"],
                                     "title_as_recorded":d["title_as_recorded"],"author_as_recorded":d["author_as_recorded"],
                                     "dataset":ds,"source_text_sha256":d["source_text_sha256"]})
            if count%50000==0:print(f"[GOLD] Scanned {count:,} source witnesses",flush=True)
    if expected_count is not None:req(count==expected_count,"Full source document count mismatch")
    gold=[];errors=[]
    for c,rows,(pred,filters) in zip(cases,found,rules):
        historical=c["category"]==HIST; positive=c["expected_decision"]=="SOURCE_RECORDS"
        good=bool(rows) if positive or historical else not rows
        if not good:errors.append({"case_id":c["case_id"],"expected_nonempty_source_match":positive or historical,"actual_matches":len(rows)})
        gold.append({**c,"normalized_predicate":pred,"normalized_filters":filters,
                     "source_match_count":len(rows),"source_matches":rows,
                     "gold_relevant_document_ids":[x["document_id"] for x in rows] if positive else [],
                     "oracle_consistent":good})
    return {"status":"PASSED" if not errors else "FAILED","source_documents_scanned":count,
            "case_count":len(gold),"cases":gold,"oracle_errors":errors,
            "scope":"Frozen source-derived witness relevance; historical refusals require abstention because historical adjudication is not completed."}

def dense_baseline(engine,question,filters):
    # Same explicit metadata filters, 50 vector candidates, 8 cites, byte/character
    # budget, evidence validator and model. No BM25/RRF/structured supplement.
    start=time.perf_counter();qh=e.hints(question,filters,engine.norm)
    specific=bool(qh["titles"] or qh["quotes"])
    base=engine.retrieve(question,filters,top_k=e.BASE_TOP,depth=h.CHANNEL_DEPTH,mode="dense")
    groups=base["results"];candidates=[];direct_groups=set()
    for group in groups:
        for witness in group["witnesses"]:
            item,sig=e.hydrate(engine,group,witness,qh,filters)
            direct=e.has_direct(item["match_signals"])
            if specific and not direct:continue
            if direct:direct_groups.add(group["vector_id"])
            candidates.append((item,sig))
    if not base["eligible_vector_count"]:status="NO_ELIGIBLE_SOURCE"
    elif specific and not direct_groups:status="NO_DIRECT_EVIDENCE"
    else:status=g.DIRECT if direct_groups else g.CANDIDATES
    items,unique,chars=e.select_citations(candidates,e.MAX_CITATIONS,e.TEXT_BUDGET,bool(direct_groups))
    if not items and status in (g.DIRECT,g.CANDIDATES):status="EVIDENCE_BUDGET_EXHAUSTED" if candidates else "NO_DIRECT_EVIDENCE"
    pack={"schema_version":"1.0.0","method":"pr05-08-dense-only-evidence-ablation-v1","status":status,"question":question,"filters":filters,
          "query_hints":qh,"initial_retrieval_top_vector_ids":[x["vector_id"] for x in groups],
          "initial_retrieval_query_seconds":base["query_seconds"],"eligible_vector_count":base["eligible_vector_count"],
          "direct_match_vector_groups":len(direct_groups),"considered_vector_groups":len(groups),"direct_pool_truncated":False,
          "candidate_witness_spans":len(candidates),"distinct_citation_spans":unique,"selected_citation_count":len(items),
          "selected_passage_characters":chars,"limits":{"max_citations":e.MAX_CITATIONS,"max_passage_characters":e.TEXT_BUDGET,
          "actual_qwen_token_budget_validated":False},"citations":items,"model_context":e.context_records(items),
          "evidence_summary":e.evidence_summary(items,engine.norm),"generation_policy":"ABSTAIN_NO_EVIDENCE" if not items else "USE_ONLY_CITED_EVIDENCE_OR_ABSTAIN",
          "historical_adjudication_completed":False,"interpretation":"Dense-only candidates; no full-index direct expansion.",
          "elapsed_seconds":round(time.perf_counter()-start,4)}
    e.validate_pack(engine,pack);return pack

def evidence_counts(case,items,norm):
    gold=set(case["gold_relevant_document_ids"]);pred=set();good=set();bad_spans=0
    quote=case["normalized_predicate"].get("quote") or case["normalized_filters"].get("quote")
    for x in items:
        did=x["document_id"];pred.add(did)
        if did in gold and (not quote or quote in norm(x["passage"])):good.add(did)
        else:bad_spans+=1
    return {"tp":len(good),"fp":len(pred-good),"fn":len(gold-good),"bad_spans":bad_spans,
            "predicted_witness_count":len(pred),"gold_witness_count":len(gold)}

def score_case(case,pack,answer,trace,norm,elapsed,model_contract_error=None):
    out=answer["citations"] if answer else []
    decision=answer["decision"] if answer else "MODEL_CONTRACT_ERROR"
    score=evidence_counts(case,out,norm);retrieval=evidence_counts(case,pack["citations"],norm)
    positive=case["expected_decision"]=="SOURCE_RECORDS"
    correct=(decision=="SOURCE_RECORDS" and score["tp"]>0 and score["bad_spans"]==0) if positive else (decision=="ABSTAIN" and not out)
    # Operational hallucination proxy: surfaced answer/candidates outside the fixed
    # evidence/claim scope. Error or abstention are not unsupported positive claims.
    unsupported=decision in ("SOURCE_RECORDS","RELATED_CANDIDATES") and (not positive or score["bad_spans"]>0 or not out)
    return {"case_id":case["case_id"],"category":case["category"],"expected_decision":case["expected_decision"],
            "actual_decision":decision,"answer_correct":bool(correct),"unsupported_response_proxy":bool(unsupported),
            "citation_counts":score,"evidence_pack_counts":retrieval,"model_called":bool(trace.get("model_called")),
            "raw_model_plan_validated":trace.get("raw_model_plan_validated"),"guardrail_action":trace.get("guardrail_action"),
            "model_contract_error":model_contract_error,"prompt_tokens":trace.get("actual_prompt_tokens",0),
            "completion_tokens":trace.get("completion_tokens",0),"elapsed_seconds":round(elapsed,3)}

def aggregate(rows):
    def rate(n,d):return round(n/d,6) if d else None
    n=len(rows); pos=[r for r in rows if r["expected_decision"]=="SOURCE_RECORDS"];neg=[r for r in rows if r["expected_decision"]=="ABSTAIN"]
    def micro(field,scored_rows=rows):
        tp,fp,fn=(sum(r[field][k] for r in scored_rows) for k in ("tp","fp","fn"))
        return {"tp":tp,"fp":fp,"fn":fn,"precision":rate(tp,tp+fp),"recall":rate(tp,tp+fn),"f1":rate(2*tp,2*tp+fp+fn)}
    positives_returned=[r for r in rows if r["actual_decision"] in ("SOURCE_RECORDS","RELATED_CANDIDATES")]
    cases_correct=sum(r["answer_correct"] for r in rows);errors=sum(r["model_contract_error"] is not None for r in rows)
    calls=sum(r["model_called"] for r in rows);raw_failures=sum(r["raw_model_plan_validated"] is False for r in rows)
    per={}
    for category in sorted({r["category"] for r in rows}):
        subset=[r for r in rows if r["category"]==category];per[category]={"cases":len(subset),"correct":sum(r["answer_correct"] for r in subset),"accuracy":rate(sum(r["answer_correct"] for r in subset),len(subset))}
    return {"cases":n,"correct_cases":cases_correct,"answer_accuracy":rate(cases_correct,n),"answerable_accuracy":rate(sum(r["answer_correct"] for r in pos),len(pos)),
            "refusal_accuracy":rate(sum(r["answer_correct"] for r in neg),len(neg)),"citation_micro":micro("citation_counts"),
            "answerable_evidence_pack_micro":micro("evidence_pack_counts",pos),"answerable_evidence_hit_rate":rate(sum(r["evidence_pack_counts"]["tp"]>0 for r in pos),len(pos)),
            "unsupported_response_proxy_cases":sum(r["unsupported_response_proxy"] for r in rows),
            "operational_hallucination_proxy_rate_all_cases":rate(sum(r["unsupported_response_proxy"] for r in rows),n),
            "operational_hallucination_proxy_rate_emitted_answers":rate(sum(r["unsupported_response_proxy"] for r in positives_returned),len(positives_returned)),
            "emitted_answer_or_candidate_count":len(positives_returned),"real_model_calls":calls,"raw_model_plan_failures":raw_failures,
            "guardrail_count":sum(r["guardrail_action"] is not None for r in rows),"unrecovered_model_contract_errors":errors,
            "mean_elapsed_seconds":round(statistics.mean(r["elapsed_seconds"] for r in rows),3),"median_elapsed_seconds":round(statistics.median(r["elapsed_seconds"] for r in rows),3),
            "per_category":per}

def run_arm(engine,client,case,mode,root):
    started=time.perf_counter();q=case["question"];f=case["filters"]
    pack=dense_baseline(engine,q,f) if mode==MODES[0] else e.prepare_evidence(engine,q,f)
    g.validate_evidence(engine,pack)
    resolution=chat.resolve_question(q,f,None,engine.norm)
    req(resolution["mode"]=="EXPLICIT" and resolution["resolved_question"]==q,"Benchmark is not a comparable standalone explicit question")
    trace={};answer=None;err=None
    try:answer=chat.answer_with_history(engine,client,pack,resolution,[],trace)
    except ValueError as exc:
        # Only an actual, token-accounted raw-plan contract error can be scored
        # as a model failure. Retrieval, transport and token failures stop the run.
        if trace.get("prompt_token_budget_validated") is not True or "raw_plan" not in trace or trace.get("effective_plan_validated") is not False:raise
        err=str(exc)
    result=score_case(case,pack,answer,trace,engine.norm,time.perf_counter()-started,err)
    b.atomic_json(root/f"{case['case_id']}_{mode}.json",{"mode":mode,"case":case,"pack":pack,"trace":trace,"answer":answer,"score":result})
    return result

def run(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False);started=time.monotonic();report={"stage":"PR05-08","method":METHOD,"status":"FAILED","generated_at":b.utc()}
    try:
        pins=verify_inputs(args);report["input_pins"]=pins
        spec=b.read_json(args.spec);cases=validate_spec(spec)
        conv=h.load_converter();norm=lambda x:h.normalize(x,conv)
        gold=build_gold(args.corpus/"documents.jsonl",cases,norm,h.DOC_COUNT)
        b.atomic_json(root/"frozen_gold.json",gold);report["gold_sha256"]=p.digest(root/"frozen_gold.json")
        req(gold["status"]=="PASSED","Predeclared gold predicates inconsistent with source corpus; no inference was run. Review frozen_gold.json; do not silently drop cases.")
        print("[OK] FROZEN GOLD: 36 cases, 24 answerable, 12 refusals; independently scanned source witnesses",flush=True)
        results={m:[] for m in MODES};trace_root=root/"cases";trace_root.mkdir()
        with s.live_application(args,root/"services") as (_,service):
            with service.engine_factory() as engine:
                for i,case in enumerate(gold["cases"]):
                    # Alternate arm order to reduce systematic runtime/order bias.
                    for mode in MODES if i%2==0 else MODES[::-1]:
                        result=run_arm(engine,service.qwen,case,mode,trace_root);results[mode].append(result)
                        print(f"[{i+1}/36] {case['case_id']} {mode} | {result['actual_decision']} | correct={result['answer_correct']} | {result['elapsed_seconds']}s",flush=True)
                    b.atomic_json(root/"partial_scores.json",results)
        req(all(len(results[m])==36 for m in MODES),"Missing paired cases")
        req(verify_inputs(args)==pins,"Accepted upstream input artifacts changed")
        metrics={m:aggregate(results[m]) for m in MODES}
        a,z=(metrics[m] for m in MODES)
        paired={"both_correct":0,"baseline_only_correct":0,"optimized_only_correct":0,"both_incorrect":0}
        for x,y in zip(results[MODES[0]],results[MODES[1]]):
            req(x["case_id"]==y["case_id"],"Pairing mismatch")
            key="both_correct" if x["answer_correct"] and y["answer_correct"] else "baseline_only_correct" if x["answer_correct"] else "optimized_only_correct" if y["answer_correct"] else "both_incorrect"
            paired[key]+=1
        report.update({"status":"PASSED","benchmark_completed":True,"held_out_source_match_accuracy_evaluated":True,"accuracy_threshold_imposed":False,"source_inputs_unchanged":True,
            "held_out_scope":"Fixed questions not reused from prior diagnostics; corpus-derived source relevance, not external human historical adjudication.",
            "benchmark_case_count":36,"answerable_cases":24,"refusal_cases":12,"paired_executions":72,
            "metrics":metrics,"paired_correctness":paired,"answer_accuracy_delta_percentage_points":round((z["answer_accuracy"]-a["answer_accuracy"])*100,4),
            "citation_f1_delta":round(z["citation_micro"]["f1"]-a["citation_micro"]["f1"],6),
            "hallucination_proxy_definition":"Fraction of emitted answers/candidates outside the fixed source-witness or refusal scope; not an open-ended historical factuality measure.",
            "historical_adjudication_completed":False,"browser_visual_review_completed":False,
            "output_artifact_sha256":{f.relative_to(root).as_posix():p.digest(f) for f in sorted(root.rglob('*')) if f.is_file()}})
    except BaseException as exc:
        report.update({"status":"FAILED","error":str(exc) or type(exc).__name__,"traceback":traceback.format_exc()});raise
    finally:
        report["elapsed_seconds"]=round(time.monotonic()-started,3);b.atomic_json(root/"pr05_08_report.json",report)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("corpus","indexdir","hybriddir","evidencedir","generation","old-long","embedding","server","qwen-dir","dialogue","spec","accepted-manifest","output"):
        ap.add_argument("--"+k,type=Path,required=True)
    args=ap.parse_args()
    for key,value in vars(args).items():setattr(args,key,value.resolve())
    try:run(args)
    except (Exception,KeyboardInterrupt) as exc:print("PR05-08 STOPPED: "+str(exc),file=sys.stderr);return 1
    print("PR05-08 PAIRED EVALUATION COMPLETED");return 0
if __name__=="__main__":sys.exit(main())
