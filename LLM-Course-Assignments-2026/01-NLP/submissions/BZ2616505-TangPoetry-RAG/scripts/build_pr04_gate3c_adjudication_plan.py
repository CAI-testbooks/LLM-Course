#!/usr/bin/env python3
"""Gate 3C: read-only identity/attribution review policy + Gate 4 provisional plan."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import build_pr04_gate3b04_candidate_relations as prev

METHOD="pr04-gate3c-source-bounded-adjudication-v1"
BASELINE=prev.BASELINE
require=prev.require
stable_id=prev.stable_id
read_json=prev.read_json
read_jsonl=prev.read_jsonl
write_json=prev.write_json
write_jsonl=prev.write_jsonl
sha_file=prev.sha_file
index=prev.index
G3B04={
    "gate3b04_report.json":"17c729e3239c7e3768a5087ec48a9824906f659afa937bdb49393b6506d863fb",
    "review/relation_components.jsonl":"0b705c57268d4b3f886be639d21a598610316fb16587eeb0936b09c365c2f3d6",
    "review/relation_evidence_review.jsonl":"2bd259a2c0841037a7e2f407e8488bcc71795ca4f5d6230774f857f80c7d3c90",
    "v1_1/attribution_assertions.jsonl":"610c8fa851c5cc3037fc7f2599a5b63ad0f6bd902dbc8e07ad9d712d335f04c9",
    "v1_1/author_names.jsonl":"32a649a05c5e0d6bb7a7f9a9aa6a6ab9c399a2e1ff53caea9acc1a3566ac61d4",
    "v1_1/candidate_decisions.jsonl":"630812bbba95a80d2453b44c92e68dba90f43f4094b48d38b45fd87ec167d4fb",
    "v1_1/candidate_relations.jsonl":"8c8c6225124a7ca8a2b73bbe6896f56eacaf46defd27044f0e945b4783e1212a",
    "v1_1/evidence.jsonl":"c2aa808ed70a45dc59923428c30b6cbdeac4e1dc6192b413e43237c1e32f0d56",
    "v1_1/segmentation_decisions.jsonl":"434b73dbbc044251e8ca5147da9c6a6e7900e366db56642b0d26366625cad35d",
    "v1_1/text_segments.jsonl":"b608a4ed766b2be80ef808ff7902b60493993a06f1cc1a8a097b31ceb016972b",
    "v1_1/title_assertions.jsonl":"344a245a1070cdfea58d7a461c9dc6e104d5ae418548de731af0151971aa80db",
    "audit/v1_1_referential_integrity_audit_20261217_233255.json":"e31764732618568b6de3a387197ce7e0837f1fb9241e2915cff51ed73828cc63",
}
DOCUMENTARY_TYPES={"PRIMARY_SOURCE","SCHOLARLY_EDITION","BIBLIOGRAPHY","CATALOG","ARCHIVAL_RECORD"}
DIMENSIONS={
    "WORK_IDENTITY":"WORK_IDENTITY",
    "TEXT_VERSION":"TEXT_VARIANT",
    "AUTHOR_ATTRIBUTION":"AUTHOR_ATTRIBUTION",
    "AUTHOR_IDENTITY":"AUTHOR_IDENTITY",
    "COLLECTION_SEQUENCE":"SEQUENCE",
}
CASE_DIMENSIONS={
    "CANDIDATE":["WORK_IDENTITY","TEXT_VERSION","AUTHOR_ATTRIBUTION","COLLECTION_SEQUENCE"],
    "RELATION":["WORK_IDENTITY","TEXT_VERSION","COLLECTION_SEQUENCE"],
    "AUTHOR_NAME":["AUTHOR_IDENTITY"],
}

def documentary_eligible(e,dimension):
    """Structural eligibility only. Does NOT authenticate or assess a document's truth."""
    if e.get("evidence_type") not in DOCUMENTARY_TYPES or DIMENSIONS[dimension] not in e.get("evidence_scope",[]):
        return False
    bib=e.get("bibliographic_ref") or {}
    location=e.get("locator") or {}
    locator=any(isinstance(v,(str,int)) and str(v).strip() for v in location.values())
    return bool(locator and (bib.get("title") or e.get("source_record_id") or e.get("url")))

def evaluate_request(request,case,evidence):
    """Non-mutating completeness gate; never records historical approval."""
    errors=[]
    dimension=request.get("dimension")
    action=request.get("requested_action")
    if request.get("case_id")!=case["case_id"]:errors.append("CASE_ID_MISMATCH")
    if dimension not in case["dimensions"]:errors.append("INVALID_DIMENSION")
    if action not in {"DEFER","OPEN_REVIEW","REQUEST_CONFIRMATION"}:errors.append("INVALID_ACTION")
    if not isinstance(request.get("rationale"),str) or not request["rationale"].strip():errors.append("RATIONALE_REQUIRED")
    if errors:return {"status":"BLOCKED","reasons":errors,"historical_approval":False}
    if action=="DEFER":return {"status":"DEFERRED","reasons":[],"historical_approval":False}
    if action=="OPEN_REVIEW":return {"status":"UNDER_REVIEW","reasons":[],"historical_approval":False}
    reviewer=request.get("reviewer")
    if not isinstance(reviewer,str) or not reviewer.strip() or reviewer.lower().startswith(("algorithm:","auto:","system:")):
        errors.append("IDENTIFIED_HUMAN_REVIEWER_REQUIRED")
    try:
        reviewed_at=datetime.fromisoformat(request["reviewed_at"].replace("Z","+00:00"))
        if reviewed_at.utcoffset() is None:raise ValueError()
    except (KeyError,TypeError,ValueError,AttributeError):errors.append("TIMEZONE_AWARE_REVIEW_TIME_REQUIRED")
    claim=request.get("claim")
    if not isinstance(claim,str) or not claim.strip():errors.append("SPECIFIC_HISTORICAL_CLAIM_REQUIRED")
    ids=request.get("claim_supported_by_evidence_ids")
    if not isinstance(ids,list) or not ids or not all(isinstance(x,str) for x in ids) or len(set(ids))!=len(ids):
        errors.append("UNIQUE_EVIDENCE_IDS_REQUIRED")
    elif any(x not in evidence for x in ids):
        errors.append("EVIDENCE_REFERENCE_NOT_FOUND")
    elif not any(documentary_eligible(evidence[x],dimension) for x in ids):
        errors.append("SCOPE_MATCHED_LOCATABLE_DOCUMENTARY_EVIDENCE_REQUIRED")
    if request.get("documentary_source_checked") is not True:errors.append("HUMAN_DOCUMENT_CHECK_ATTESTATION_REQUIRED")
    if request.get("conflicts_addressed") is not True:errors.append("CONFLICT_REVIEW_ATTESTATION_REQUIRED")
    if case.get("component_node_count",0)>2 and request.get("component_reviewed") is not True:
        errors.append("MULTI_NODE_COMPONENT_REVIEW_REQUIRED")
    return {"status":"BLOCKED" if errors else "READY_FOR_HUMAN_APPROVAL_REVIEW",
            "reasons":errors,"historical_approval":False}

def make_case(kind,subject_id,evidence_ids,flags,component_node_count=0):
    dimensions=CASE_DIMENSIONS[kind]
    return {
        "case_id":stable_id("RVC",METHOD,kind,subject_id),
        "case_kind":kind,"subject_id":subject_id,"dimensions":dimensions,
        "present_evidence_ids":sorted(set(evidence_ids)),"review_flags":sorted(set(flags)),
        "component_node_count":component_node_count,
        "review_status":"PENDING","historical_approval":False,
    }

def build_plan(queue,decisions,relations,evidence,components,author_names,attributions,titles):
    q=index(queue,"candidate_work_id");d=index(decisions,"candidate_work_id");ev=index(evidence,"evidence_id")
    rel=index(relations,"candidate_relation_id")
    names=index(author_names,"author_name_id")
    ats=index(attributions,"attribution_assertion_id");tts=index(titles,"title_assertion_id")
    require(set(q)==set(d),"Candidate decision coverage mismatch")
    component_map={}
    for c in components:
        ids=c["candidate_work_ids"]
        require(len(ids)==c["node_count"] and len(ids)==len(set(ids)) and all(x in q for x in ids),"Invalid relation component")
        for cid in ids:
            require(cid not in component_map,"Overlapping relation components")
            component_map[cid]=c
    incident=defaultdict(list)
    for rid,r in rel.items():
        a,b=r["source_candidate_work_id"],r["target_candidate_work_id"]
        require(a<b and a in q and b in q and r["status"]=="PROPOSED" and r["relation_type"]=="TEXT_VARIANT_CANDIDATE","Ineligible relation")
        require(a in component_map and component_map[a]==component_map.get(b),"Relation component mismatch")
        require(all(eid in ev for eid in r["evidence_ids"]),"Relation evidence missing")
        incident[a].append(rid);incident[b].append(rid)
    cases=[];entity_plan=[];witnesses=[];work_relation_plan=[];partitions=defaultdict(list);name_refs=defaultdict(list)
    seen_occ=set();seen_attr=set();seen_titles=set()
    candidate_entity={}
    for cid,row in sorted(q.items()):
        decision=d[cid]
        require(decision["decision_status"]=="PROPOSED" and decision["outcome"]=="UNRESOLVED"
                and "resulting_work_entity_ids" not in decision
                and decision["candidate_decision_id"]==row["candidate_decision_id"],"Candidate should be unresolved")
        require(set(decision["affected_source_occurrence_ids"])=={x["source_occurrence_id"] for x in row["members"]},"Candidate decision coverage mismatch")
        evids=decision["evidence_ids"]
        require(all(x in ev for x in evids),"Candidate evidence missing")
        component=component_map.get(cid)
        pending_relations=sorted(incident[cid])
        flags=list(row["conflict_flags"])
        if pending_relations:flags.append("CROSS_CANDIDATE_IDENTITY_UNRESOLVED")
        case=make_case("CANDIDATE",cid,evids,flags,component["node_count"] if component else 0)
        case["candidate_decision_id"]=decision["candidate_decision_id"]
        case["review_priority"]=row["priority"]
        case["pending_candidate_relation_ids"]=pending_relations
        cases.append(case)
        wid=stable_id("WKE",METHOD,"EXACT_CANDIDATE",cid)
        candidate_entity[cid]=wid
        entity_plan.append({
            "plan_kind":"EXACT_NORMALIZED_CANDIDATE",
            "planned_work_entity_id":wid,"planned_work_type":"SINGLE_POEM","planned_entity_status":"PROVISIONAL",
            "identity_scope":"SOURCE_BOUNDED_EXACT_NORMALIZED_TEXT_GROUP_ONLY; HISTORICAL_IDENTITY_UNRESOLVED",
            "candidate_work_id":cid,"candidate_decision_id":decision["candidate_decision_id"],
            "source_occurrence_ids":sorted(x["source_occurrence_id"] for x in row["members"]),
            "evidence_ids":sorted(evids),"review_case_id":case["case_id"],
            "review_flags":case["review_flags"],"pending_candidate_relation_ids":pending_relations,
            "preferred_title_policy":"NO_CANONICAL_TITLE_SELECTION",
            "retrieval_scope":"SOURCE_VERBATIM_TEXT_AND_SOURCE_REPORTED_METADATA_ONLY",
            "historical_approval":False,
        })
        for m in sorted(row["members"],key=lambda x:x["source_occurrence_id"]):
            oid=m["source_occurrence_id"]
            require(oid not in seen_occ,"Duplicate witness")
            seen_occ.add(oid)
            aid,tid=m["attribution_assertion_id"],m["title_assertion_id"]
            require(aid in ats and tid in tts and aid not in seen_attr and tid not in seen_titles,"Duplicate or missing assertion")
            seen_attr.add(aid);seen_titles.add(tid)
            a,t=ats[aid],tts[tid]
            require(a["subject_type"]==t["subject_type"]=="SOURCE_OCCURRENCE" and a["subject_id"]==t["subject_id"]==oid
                    and a["assertion_kind"]=="SOURCE_RECORDED" and a["assessment_status"]=="UNASSESSED"
                    and a["evidence_strength"]=="UNASSESSED" and "author_entity_id" not in a
                    and t["title_type"]=="SOURCE_RECORDED" and t["status"]=="UNASSESSED","Unexpected historical assertion status")
            name_id=a["author_name_id"]
            require(name_id in names and names[name_id]["name_as_recorded"]==m["author_as_recorded"].strip()
                    and t["title_as_recorded"]==m["title_as_recorded"].strip(),"Source assertion mismatch")
            eid=m["provenance_evidence_id"]
            require(eid in ev and ev[eid]["source_record_id"]==m["source_record_id"] and ev[eid]["evidence_type"]=="OTHER"
                    and a["evidence_ids"]==t["evidence_ids"]==[eid],"Source evidence mismatch")
            partition=m["source_partition_id"]
            collection=stable_id("WKE",METHOD,"SOURCE_COLLECTION",partition)
            version=stable_id("WKV",METHOD,"SOURCE_WITNESS",wid,oid)
            link=stable_id("WVL",METHOD,version,m["source_verbatim_text_version_id"])
            membership=stable_id("CLM",METHOD,collection,wid,oid)
            witness={
                "candidate_work_id":cid,"planned_child_work_entity_id":wid,"source_occurrence_id":oid,
                "source_record_id":m["source_record_id"],"source_dataset_id":m["source_dataset_id"],
                "source_partition_id":partition,"source_locator":m["source_locator"],
                "author_name_id":name_id,"author_as_recorded":m["author_as_recorded"],
                "title_as_recorded":m["title_as_recorded"],"sequence_as_recorded":m["sequence_as_recorded"],
                "metadata_scope":m["metadata_scope"],"source_verbatim_text_version_id":m["source_verbatim_text_version_id"],
                "source_verbatim_sha256":m["source_verbatim_sha256"],"normalized_text_version_id":m["normalized_text_version_id"],
                "attribution_assertion_id":aid,"title_assertion_id":tid,"provenance_evidence_id":eid,
                "planned_work_version_id":version,"planned_version_type":"SOURCE_ATTESTED",
                "planned_version_status":"PROVISIONAL","planned_work_version_text_link_id":link,
                "planned_link_role":"SOURCE_WITNESS","planned_link_status":"PROVISIONAL",
                "planned_parent_collection_id":collection,"planned_collection_membership_id":membership,
                "planned_membership_status":"PROVISIONAL","planned_sequence_scope":"SOURCE_SPECIFIC",
            }
            witnesses.append(witness);partitions[partition].append(witness);name_refs[name_id].append(witness)
    require(seen_attr==set(ats) and seen_titles==set(tts),"Assertion coverage incomplete")
    for partition,items in sorted(partitions.items()):
        entity_plan.append({
            "plan_kind":"SOURCE_SPECIFIC_COLLECTION","planned_work_entity_id":items[0]["planned_parent_collection_id"],
            "planned_work_type":"POEM_SEQUENCE","planned_entity_status":"PROVISIONAL",
            "identity_scope":"SOURCE_PARTITION_COLLECTION_ONLY; NOT_A_CANONICAL_HISTORICAL_COLLECTION",
            "source_partition_id":partition,"source_dataset_id":items[0]["source_dataset_id"],
            "source_occurrence_ids":sorted(x["source_occurrence_id"] for x in items),
            "evidence_ids":sorted({x["provenance_evidence_id"] for x in items}),
            "preferred_title_policy":"ONLY_SOURCE_RECORDED_COLLECTION_LABEL",
            "retrieval_scope":"SOURCE_SPECIFIC_MEMBERSHIP_AND_SEQUENCE_ONLY","historical_approval":False,
        })
    for rid,r in sorted(rel.items()):
        a,b=r["source_candidate_work_id"],r["target_candidate_work_id"]
        comp=component_map[a]
        flags=["PROPOSED_TEXT_VARIANT_ONLY"]
        if comp["node_count"]>2:flags.append("MULTI_NODE_COMPONENT_REVIEW")
        case=make_case("RELATION",rid,r["evidence_ids"],flags,comp["node_count"])
        case["candidate_work_ids"]=[a,b]
        cases.append(case)
        wa,wb=sorted([candidate_entity[a],candidate_entity[b]])
        work_relation_plan.append({
            "candidate_relation_id":rid,"planned_work_relation_id":stable_id("WKR",METHOD,"POSSIBLE_SAME_WORK",wa,wb),
            "planned_source_work_entity_id":wa,"planned_target_work_entity_id":wb,
            "planned_relation_type":"POSSIBLE_SAME_WORK","planned_status":"PROPOSED",
            "evidence_ids":sorted(r["evidence_ids"]),"review_case_id":case["case_id"],
            "component_id":comp["component_id"],"historical_approval":False,
        })
    require(set(name_refs)==set(names),"AuthorName coverage mismatch")
    for name_id,items in sorted(name_refs.items()):
        case=make_case("AUTHOR_NAME",name_id,[x["provenance_evidence_id"] for x in items],["SOURCE_LABEL_NOT_HISTORICAL_PERSON"])
        case["name_as_recorded"]=names[name_id]["name_as_recorded"]
        case["source_occurrence_count"]=len(items)
        cases.append(case)
    require(len({x["planned_work_entity_id"] for x in entity_plan})==len(entity_plan),"Planned entity ID collision")
    require(len({x["case_id"] for x in cases})==len(cases),"Review case ID collision")
    for key in ("planned_work_version_id","planned_work_version_text_link_id","planned_collection_membership_id"):
        require(len({x[key] for x in witnesses})==len(witnesses),f"Planned {key} collision")
    # The currently accepted Evidence ledger is structurally evaluated without any invented reviewer approvals.
    for case in cases:
        case["documentary_evidence_eligible_counts"]={
            dim:sum(documentary_eligible(ev[eid],dim) for eid in case["present_evidence_ids"]) for dim in case["dimensions"]
        }
        case["historical_confirmation_readiness"]="BLOCKED_NO_ELIGIBLE_DOCUMENTARY_EVIDENCE" if not any(case["documentary_evidence_eligible_counts"].values()) else "REQUIRES_HUMAN_DOCUMENT_REVIEW"
    return cases,entity_plan,witnesses,work_relation_plan

def read_audit(root,g1,snapshot,out):
    subprocess.run([sys.executable,str(root/"scripts/validate_v1_1_references.py"),"--v1-data-dir",str(g1),
                    "--v1-1-data-dir",str(snapshot),"--schema-dir",str(root/"schemas/v1.1"),"--out-dir",str(out)],cwd=root,check=True)
    reports=list(out.glob("v1_1_referential_integrity_audit_*.json"))
    require(len(reports)==1,"Expected a single audit result")
    s=read_json(reports[0])["summary"]
    require(s["status"]=="PASSED" and s["errors"]==s["warnings"]==s["schema_invalid_count"]==0 and
            s["v1_0_files_loaded"]==5 and s["v1_1_files_loaded"]==8 and s["v1_1_records"]==2536 and s["schemas_checked"]==18,"Unexpected audit result")
    return s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--review-requests",type=Path,help="Optional non-mutating review requests JSONL; existing Evidence only")
    args=p.parse_args()
    root=args.project_root.resolve();processed=root/"data/processed"
    g1=prev.select([d/"jiangxing_v1_regression" for d in sorted(processed.glob("pr03_gate1_*"),reverse=True)],prev.G1,"Gate 1")
    ga=prev.select(sorted(processed.glob("pr04_gate3a_*"),reverse=True),prev.G3A,"Gate 3A")
    g3=prev.select(sorted(processed.glob("pr04_gate3b03_*"),reverse=True),prev.G3B03,"Gate 3B-03")
    g4=prev.select(sorted(processed.glob("pr04_gate3b04_*"),reverse=True),G3B04,"Gate 3B-04")
    print(f"Accepted inputs:\n{g1}\n{ga}\n{g3}\n{g4}",flush=True)
    report=read_json(g4/"gate3b04_report.json")
    require(report["status"]=="PASSED" and report["baseline_commit"]==BASELINE and report["historical_adjudication_completed"] is False,"Invalid Gate 3B-04 status")
    q=read_jsonl(ga/"review/candidate_review_queue.jsonl")
    decisions=read_jsonl(g4/"v1_1/candidate_decisions.jsonl")
    e0=read_jsonl(ga/"v1_1/evidence.jsonl")
    relations=read_jsonl(g4/"v1_1/candidate_relations.jsonl")
    evidence=read_jsonl(g4/"v1_1/evidence.jsonl")
    comps=read_jsonl(g4/"review/relation_components.jsonl")
    review=read_jsonl(g4/"review/relation_evidence_review.jsonl")
    proposals=read_jsonl(g3/"alignment_relation_review_queue.jsonl")
    r,e,v=prev.verify_and_build(q,decisions,e0,proposals,report["generated_at"])
    require(r==relations and e0+e==evidence and v==review,"Recomputed relations/evidence/review differ")
    require((g4/"v1_1/evidence.jsonl").read_bytes().startswith((ga/"v1_1/evidence.jsonl").read_bytes()),"Prior Evidence bytes changed")
    require(sorted(comps,key=lambda x:x["component_id"])==sorted({x["payload"]["component"]["component_id"]:x["payload"]["component"] for x in review}.values(),key=lambda x:x["component_id"]),"Component list mismatch")
    names=read_jsonl(g4/"v1_1/author_names.jsonl")
    ats=read_jsonl(g4/"v1_1/attribution_assertions.jsonl")
    titles=read_jsonl(g4/"v1_1/title_assertions.jsonl")
    require(len(q)==len(decisions)==205 and len(relations)==61 and len(evidence)==468 and len(names)==2,"Unexpected prior counts")
    cases,entities,witnesses,work_relations=build_plan(q,decisions,relations,evidence,comps,names,ats,titles)
    case_counts=dict(Counter(x["case_kind"] for x in cases))
    entity_counts=dict(Counter(x["plan_kind"] for x in entities))
    require(case_counts=={"CANDIDATE":205,"RELATION":61,"AUTHOR_NAME":2} and entity_counts=={"EXACT_NORMALIZED_CANDIDATE":205,"SOURCE_SPECIFIC_COLLECTION":4}
            and len(witnesses)==400 and len(work_relations)==61,"Provisional plan count mismatch")
    require(all(x["historical_confirmation_readiness"]=="BLOCKED_NO_ELIGIBLE_DOCUMENTARY_EVIDENCE" for x in cases),"Unexpected documentary evidence eligibility")
    slots=Counter((w["source_partition_id"],int(w["sequence_as_recorded"])) for w in witnesses)
    require(len(slots)==400 and all(n==1 for n in slots.values()),"Duplicate or incomplete source-specific slots")
    versions=index(read_jsonl(g1/"text_versions.jsonl"),"text_version_id")
    for w in witnesses:
        tv=versions[w["source_verbatim_text_version_id"]]
        require(tv["source_occurrence_id"]==w["source_occurrence_id"] and tv["version_kind"]=="source_verbatim" and tv["text_sha256"]==w["source_verbatim_sha256"]
                and prev.text_audit.sha_text(tv["text_content"])==tv["text_sha256"],"Witness text version hash/identity mismatch")
    results=[]
    case_idx=index(cases,"case_id")
    ev_idx=index(evidence,"evidence_id")
    if args.review_requests:
        for request in read_jsonl(args.review_requests):
            c=case_idx.get(request.get("case_id"))
            result=evaluate_request(request,c,ev_idx) if c else {"status":"BLOCKED","reasons":["CASE_ID_NOT_FOUND"],"historical_approval":False}
            results.append({"request":request,"result":result})
    out=processed/("pr04_gate3c_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    plan_dir=out/"gate4_plan";plan_dir.mkdir()
    write_jsonl(out/"review_cases.jsonl",cases)
    write_jsonl(out/"review_request_evaluations.jsonl",results)
    write_jsonl(plan_dir/"provisional_work_entity_plan.jsonl",entities)
    write_jsonl(plan_dir/"source_witness_plan.jsonl",witnesses)
    write_jsonl(plan_dir/"proposed_work_relation_plan.jsonl",work_relations)
    summary=read_audit(root,g1,g4/"v1_1",out/"audit")
    require(prev.match(g1,prev.G1) and prev.match(ga,prev.G3A) and prev.match(g3,prev.G3B03) and prev.match(g4,G3B04),"Accepted inputs changed")
    evidence_types=dict(Counter(x["evidence_type"] for x in evidence))
    output={
        "status":"PASSED","method":METHOD,"baseline_commit":BASELINE,
        "generated_at":datetime.now(timezone.utc).isoformat(),
        "input_artifacts_verified":len(prev.G1)+len(prev.G3A)+len(prev.G3B03)+len(G3B04),
        "inputs_unchanged":True,"independently_regenerated_candidate_relations":len(r),
        "independently_regenerated_relation_evidence":len(e),
        "review_case_counts":case_counts,"review_cases_total":len(cases),
        "historical_confirmation_blocked_cases":len(cases),"evidence_type_counts":evidence_types,
        "actual_documentary_evidence_records":sum(x["evidence_type"] in DOCUMENTARY_TYPES for x in evidence),
        "historical_adjudication_completed":False,"approved_candidate_decisions":0,"confirmed_candidate_relations":0,
        "actual_new_v1_1_records":0,"gate4_plan_counts":{"source_bounded_single_poem_entities":205,"source_specific_collection_entities":4,
                   "source_attested_work_versions":400,"source_witness_text_links":400,
                   "source_specific_collection_memberships":400,"proposed_work_relations":61,"author_entities":0},
        "work_entities_created":0,"author_entities_created":0,
        "reference_audit":summary,"optional_review_requests_evaluated":len(results),
        "output_artifact_sha256":{str(f.relative_to(out)).replace("\\","/"):sha_file(f) for f in sorted(out.rglob("*.jsonl"))},
        "interpretation":"Gate 3C validates review eligibility and provisional source-bounded materialization plan only; no historical identity approval, author resolution, canonical title, historical sequence or cross-candidate merge.",
    }
    write_json(out/"gate3c_report.json",output)
    print(json.dumps(output,ensure_ascii=False,indent=2))
    print("PR04 GATE 3C PASSED (review policy and provisional Gate 4 plan only)")
    print(f"Evidence directory: {out}")

if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"PR04 GATE 3C FAILED: {exc}",file=sys.stderr)
        raise SystemExit(1)
