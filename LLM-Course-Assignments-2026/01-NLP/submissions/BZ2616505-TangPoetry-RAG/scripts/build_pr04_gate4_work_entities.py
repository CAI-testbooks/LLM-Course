#!/usr/bin/env python3
"""Materialize the accepted Gate 3C source-bounded plan without historical adjudication."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import build_pr04_gate3c_adjudication_plan as prior

prev = prior.prev
require, index = prior.require, prior.index
read_json, read_jsonl = prior.read_json, prior.read_jsonl
write_json, write_jsonl = prior.write_json, prior.write_jsonl
sha_file = prior.sha_file
METHOD = "pr04-gate4-provisional-source-entity-v1"
BASELINE = prior.BASELINE
G3C = {
    "gate3c_report.json": "605c5096db6e422355e097cc253adea88240d98db85eb8e893c2a3ee510ac731",
    "review_cases.jsonl": "4fe76cca1159e82720be64058f3b2913aea6b527355314c0c136b8ef972cb69c",
    "review_request_evaluations.jsonl": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "gate4_plan/provisional_work_entity_plan.jsonl": "f0269f2d627c39e5ed74ae474b67818cfb90cbb13c9e342263bae47812ab4780",
    "gate4_plan/source_witness_plan.jsonl": "b22a9836e079bb2ecff1fe206b57be52be74acf6aa5f2f459553480c96d17c55",
    "gate4_plan/proposed_work_relation_plan.jsonl": "596074ec087a955b52410fbed9b958b6525c4244b2c00b56e61244935578bbaa",
    "audit/v1_1_referential_integrity_audit_20261217_234330.json": "3d3cbb4aba645760b386ac632a54669a226b83bf0ee8985b08022782a719ad45",
}
PLAN_FILES = (
    "review_cases.jsonl",
    "gate4_plan/provisional_work_entity_plan.jsonl",
    "gate4_plan/source_witness_plan.jsonl",
    "gate4_plan/proposed_work_relation_plan.jsonl",
)
OLD_COUNTS = {
    "text_segments":600, "segmentation_decisions":400, "author_names":2,
    "attribution_assertions":400, "title_assertions":400, "evidence":468,
    "candidate_decisions":205, "candidate_relations":61,
}
NEW_COUNTS = {
    "work_entities":209, "work_versions":400, "work_version_text_links":400,
    "collection_memberships":400, "work_relations":61,
}
IDS = {
    "work_entities":"work_entity_id", "work_versions":"work_version_id",
    "work_version_text_links":"work_version_text_link_id",
    "collection_memberships":"collection_membership_id","work_relations":"work_relation_id",
}

def work_relation_id(plan_id, a, b):
    """Gate 3C used WKR in the plan. Schema requires WRL; preserve its digest."""
    require(a < b, "Work relation endpoints must be canonical, distinct")
    require(plan_id == prior.stable_id("WKR",prior.METHOD,"POSSIBLE_SAME_WORK",a,b),
            "Plan relation ID does not match its endpoints")
    return prior.stable_id("WRL",prior.METHOD,"POSSIBLE_SAME_WORK",a,b)

def materialize(entities, witnesses, relations, created_at):
    by_entity = index(entities,"planned_work_entity_id")
    seen_candidates, seen_partitions = set(), set()
    output = {k:[] for k in NEW_COUNTS}
    mapping = []
    for e in entities:
        wid = e["planned_work_entity_id"]
        require(e["historical_approval"] is False and e["planned_entity_status"]=="PROVISIONAL",
                "Historical approval or non-provisional entity plan")
        if e["plan_kind"] == "EXACT_NORMALIZED_CANDIDATE":
            cid = e["candidate_work_id"]
            require(cid not in seen_candidates and e["planned_work_type"]=="SINGLE_POEM"
                    and wid==prior.stable_id("WKE",prior.METHOD,"EXACT_CANDIDATE",cid)
                    and e["preferred_title_policy"]=="NO_CANONICAL_TITLE_SELECTION","Invalid candidate entity")
            seen_candidates.add(cid)
        elif e["plan_kind"] == "SOURCE_SPECIFIC_COLLECTION":
            pid = e["source_partition_id"]
            require(pid not in seen_partitions and e["planned_work_type"]=="POEM_SEQUENCE"
                    and wid==prior.stable_id("WKE",prior.METHOD,"SOURCE_COLLECTION",pid),
                    "Invalid source collection")
            seen_partitions.add(pid)
        else:
            raise ValueError("Unknown entity plan")
        # Candidate decision stays unresolved; do not add resulting entity IDs to it.
        # Its ID is retained in the immutable lineage plan, not asserted as a formal approval.
        output["work_entities"].append({
            "schema_version":"1.1","work_entity_id":wid,"work_type":e["planned_work_type"],
            "entity_status":"PROVISIONAL","identity_scope":e["identity_scope"],
            "evidence_ids":e["evidence_ids"],"created_at":created_at,
        })
    by_occ = index(witnesses,"source_occurrence_id")
    occurrence_sets = defaultdict(set)
    slots = set()
    for oid,w in by_occ.items():
        wid,pid = w["planned_child_work_entity_id"],w["planned_parent_collection_id"]
        child,parent = by_entity[wid],by_entity[pid]
        require(child["plan_kind"]=="EXACT_NORMALIZED_CANDIDATE" and child["candidate_work_id"]==w["candidate_work_id"]
                and parent["plan_kind"]=="SOURCE_SPECIFIC_COLLECTION" and parent["source_partition_id"]==w["source_partition_id"]
                and parent["source_dataset_id"]==w["source_dataset_id"] and wid!=pid,"Witness entity/collection mismatch")
        require(w["planned_version_type"]=="SOURCE_ATTESTED" and w["planned_version_status"]=="PROVISIONAL"
                and w["planned_link_role"]=="SOURCE_WITNESS" and w["planned_link_status"]=="PROVISIONAL"
                and w["planned_membership_status"]=="PROVISIONAL" and w["planned_sequence_scope"]=="SOURCE_SPECIFIC",
                "Witness status or scope not allowed")
        vid,link,mem=(w[k] for k in ("planned_work_version_id","planned_work_version_text_link_id","planned_collection_membership_id"))
        tv=w["source_verbatim_text_version_id"]
        require(vid==prior.stable_id("WKV",prior.METHOD,"SOURCE_WITNESS",wid,oid)
                and link==prior.stable_id("WVL",prior.METHOD,vid,tv)
                and mem==prior.stable_id("CLM",prior.METHOD,pid,wid,oid)
                and tv!=w["normalized_text_version_id"],"Invalid witness ID or normalized-only link")
        require(re.fullmatch("[0-9a-f]{64}",w["source_verbatim_sha256"]) is not None,"Bad source hash")
        seq=int(w["sequence_as_recorded"]);slot=(pid,seq)
        require(seq>=1 and slot not in slots,"Duplicate or invalid source sequence slot")
        slots.add(slot);occurrence_sets[wid].add(oid);occurrence_sets[pid].add(oid)
        ev=[w["provenance_evidence_id"]]
        require(ev[0] in child["evidence_ids"] and ev[0] in parent["evidence_ids"],"Missing provenance evidence")
        output["work_versions"].append({
            "schema_version":"1.1","work_version_id":vid,"work_entity_id":wid,
            "version_type":"SOURCE_ATTESTED","version_label":f'{w["source_dataset_id"]} | recorded author: {w["author_as_recorded"]} | source sequence: {w["sequence_as_recorded"]}',
            "text_content_hash":w["source_verbatim_sha256"],"version_status":"PROVISIONAL",
            "editorial_note":"One source occurrence only; author and sequence labels are source-reported, not historical adjudications.",
            "evidence_ids":ev,"created_at":created_at,
        })
        output["work_version_text_links"].append({
            "schema_version":"1.1","work_version_text_link_id":link,"work_version_id":vid,
            "text_version_id":tv,"link_role":"SOURCE_WITNESS","link_status":"PROVISIONAL",
            "evidence_ids":ev,"notes":"Source-verbatim TextVersion only; no editorial reconstruction.","created_at":created_at,
        })
        output["collection_memberships"].append({
            "schema_version":"1.1","collection_membership_id":mem,"parent_work_entity_id":pid,
            "child_work_entity_id":wid,"sequence_no":seq,"sequence_label":w["sequence_as_recorded"],
            "membership_status":"PROVISIONAL","sequence_scope":"SOURCE_SPECIFIC",
            "source_occurrence_id":oid,"evidence_ids":ev,
            "notes":"Position applies only to this source partition, not a historical or canonical order.","created_at":created_at,
        })
    for wid,e in by_entity.items():
        require(occurrence_sets[wid]==set(e["source_occurrence_ids"]) and occurrence_sets[wid]
                and len(e["source_occurrence_ids"])==len(occurrence_sets[wid]),"Incomplete or duplicate entity witness coverage")
    edges=set()
    for p in relations:
        a,b=p["planned_source_work_entity_id"],p["planned_target_work_entity_id"]
        require(a in by_entity and b in by_entity and by_entity[a]["planned_work_type"]==by_entity[b]["planned_work_type"]=="SINGLE_POEM"
                and p["planned_relation_type"]=="POSSIBLE_SAME_WORK" and p["planned_status"]=="PROPOSED"
                and p["historical_approval"] is False and (a,b) not in edges,"Invalid or duplicate proposed relation")
        edges.add((a,b))
        rid=work_relation_id(p["planned_work_relation_id"],a,b)
        output["work_relations"].append({
            "schema_version":"1.1","work_relation_id":rid,"source_work_entity_id":a,"target_work_entity_id":b,
            "relation_type":"POSSIBLE_SAME_WORK","status":"PROPOSED",
            "rationale":"Direct prior TEXT_VARIANT_CANDIDATE proposal only; not a confirmed work identity and not a transitive merge.",
            "evidence_ids":p["evidence_ids"],"created_at":created_at,
        })
        mapping.append({
            "planned_work_relation_id":p["planned_work_relation_id"],"work_relation_id":rid,
            "candidate_relation_id":p["candidate_relation_id"],"review_case_id":p["review_case_id"],
            "source_work_entity_id":a,"target_work_entity_id":b,
            "mapping_rule":"WKR_TO_WRL_SAME_DETERMINISTIC_DIGEST","historical_approval":False,
        })
    for table,rows in output.items():
        index(rows,IDS[table])
    index(mapping,"planned_work_relation_id");index(mapping,"candidate_relation_id")
    return output,mapping

def check_source_lineage(g1, queue, witnesses):
    """Verify the 400 actual source occurrences and 800 normalized/verbatim versions."""
    versions=prev.text_audit.version_index(read_jsonl(g1/"text_versions.jsonl"))
    slots,_=prev.text_audit.validated_members(queue,versions)
    require(len(versions)==800 and len(slots)==400,"Unexpected V1.0 version coverage")
    occurrences=index(read_jsonl(g1/"source_occurrences.jsonl"),"source_occurrence_id")
    records=index(read_jsonl(g1/"source_records.jsonl"),"source_record_id")
    candidates=index(read_jsonl(g1/"work_candidates.jsonl"),"candidate_work_id")
    datasets=index(read_jsonl(g1/"source_datasets.jsonl"),"source_dataset_id")
    q=index(queue,"candidate_work_id")
    require(set(q)==set(candidates) and len(records)==202,"V1.0 candidate/record coverage mismatch")
    widx=index(witnesses,"source_occurrence_id")
    require(set(widx)==set(occurrences),"V1.0 occurrence coverage mismatch")
    for cid,c in candidates.items():
        require(c["historical_identity_confirmed"] is False and not c["resolved_work_id"]
                and c["normalized_text_sha256"]==q[cid]["normalized_text_sha256"]
                and set(c["source_occurrence_ids"])=={m["source_occurrence_id"] for m in q[cid]["members"]},
                "V1.0 candidate identity/coverage mismatch")
    partitions=defaultdict(set); labels=defaultdict(set); seen_records=set()
    for oid,w in widx.items():
        o=occurrences[oid];r=records[w["source_record_id"]]
        vid=w["source_verbatim_text_version_id"];norm=w["normalized_text_version_id"]
        t=versions[vid]
        require(o["source_record_id"]==w["source_record_id"] and o["candidate_work_id"]==w["candidate_work_id"]
                and o["occurrence_locator"]==w["source_locator"]
                and o["author_name_as_recorded"]==w["author_as_recorded"] and o["title_as_recorded"]==w["title_as_recorded"]
                and set(o["text_version_ids"])=={vid,norm}
                and r["source_dataset_id"]==w["source_dataset_id"] and w["source_dataset_id"] in datasets
                and t["is_source_verbatim"] is True and t["version_kind"]=="source_verbatim"
                and t["text_sha256"]==w["source_verbatim_sha256"]
                and o["occurrence_locator"]["source_sequence_label"]==w["sequence_as_recorded"],
                "V1.0 lineage differs from source witness plan")
        seen_records.add(w["source_record_id"])
        partitions[w["source_partition_id"]].add(int(w["sequence_as_recorded"]))
        labels[w["source_partition_id"]].add((w["source_dataset_id"],w["author_as_recorded"]))
    require(seen_records==set(records),"Source record coverage mismatch")
    require(len(partitions)==4 and all(s==set(range(1,101)) for s in partitions.values())
            and all(len(x)==1 for x in labels.values()) and len({next(iter(x)) for x in labels.values()})==4,
            "Each source-specific collection must have exactly slots 1–100")
    return {p:len(s) for p,s in partitions.items()}

def regenerate(ga,g3,g4,gc):
    """Independent Gate 3B-04 regeneration and exact Gate 3C plan comparison."""
    report=read_json(g4/"gate3b04_report.json")
    cr=read_json(gc/"gate3c_report.json")
    require(cr["status"]=="PASSED" and cr["baseline_commit"]==BASELINE and cr["historical_adjudication_completed"] is False
            and cr["actual_new_v1_1_records"]==0 and cr["input_artifacts_verified"]==29
            and cr["optional_review_requests_evaluated"]==0,"Unaccepted Gate 3C status")
    for k,h in cr["output_artifact_sha256"].items():
        require(k in G3C and G3C[k]==h,"Gate 3C report output hash mismatch")
    require(set(cr["output_artifact_sha256"])==set(PLAN_FILES)|{"review_request_evaluations.jsonl"},"Gate 3C report incomplete")
    q=read_jsonl(ga/"review/candidate_review_queue.jsonl")
    old={k:read_jsonl(g4/"v1_1"/(k+".jsonl")) for k in OLD_COUNTS}
    require({k:len(v) for k,v in old.items()}==OLD_COUNTS,"Unexpected prior snapshot counts")
    require(set(p.name for p in (g4/"v1_1").glob("*.jsonl"))=={k+".jsonl" for k in OLD_COUNTS},"Unexpected prior record category")
    ev0=read_jsonl(ga/"v1_1/evidence.jsonl")
    r,e,review=prev.verify_and_build(q,old["candidate_decisions"],ev0,read_jsonl(g3/"alignment_relation_review_queue.jsonl"),report["generated_at"])
    require(r==old["candidate_relations"] and ev0+e==old["evidence"] and review==read_jsonl(g4/"review/relation_evidence_review.jsonl"),"Gate 3B-04 regeneration mismatch")
    comps=read_jsonl(g4/"review/relation_components.jsonl")
    require(sorted(comps,key=lambda x:x["component_id"])==sorted({x["payload"]["component"]["component_id"]:x["payload"]["component"] for x in review}.values(),key=lambda x:x["component_id"]),"Component set mismatch")
    plan=prior.build_plan(q,old["candidate_decisions"],old["candidate_relations"],old["evidence"],comps,old["author_names"],old["attribution_assertions"],old["title_assertions"])
    for fname,rows in zip(PLAN_FILES,plan):
        require(read_jsonl(gc/fname)==rows,f"Gate 3C plan regeneration mismatch: {fname}")
    cases,entities,witnesses,relations=plan
    require(Counter(x["case_kind"] for x in cases)=={"CANDIDATE":205,"RELATION":61,"AUTHOR_NAME":2} and
            all(x["historical_approval"] is False and x["historical_confirmation_readiness"]=="BLOCKED_NO_ELIGIBLE_DOCUMENTARY_EVIDENCE" for x in cases),
            "Historical review policy mismatch")
    require(Counter(x["plan_kind"] for x in entities)=={"EXACT_NORMALIZED_CANDIDATE":205,"SOURCE_SPECIFIC_COLLECTION":4}
            and len(witnesses)==400 and len(relations)==61,"Plan count mismatch")
    return q,old,plan

def run_audit(root,g1,snapshot,out):
    subprocess.run([sys.executable,str(root/"scripts/validate_v1_1_references.py"),"--v1-data-dir",str(g1),
                    "--v1-1-data-dir",str(snapshot),"--schema-dir",str(root/"schemas/v1.1"),"--out-dir",str(out)],cwd=root,check=True)
    reports=list(out.glob("v1_1_referential_integrity_audit_*.json"))
    require(len(reports)==1,"Expected unique audit")
    s=read_json(reports[0])["summary"]
    require(s["status"]=="PASSED" and s["errors"]==s["warnings"]==s["schema_invalid_count"]==0
            and s["v1_0_files_loaded"]==5 and s["v1_1_files_loaded"]==13 and s["schemas_checked"]==18
            and s["v1_1_records"]==4006,"Unexpected final audit summary")
    return s

def export_evidence(out, directory):
    directory.mkdir(parents=True,exist_ok=True)
    report=read_json(out/"gate4_report.json")
    files={f.relative_to(out).as_posix():f for f in out.rglob("*") if f.is_file()}
    require(set(files)==set(report["output_artifact_sha256"])|{"gate4_report.json"},"Evidence file set mismatch")
    require(all(sha_file(files[k])==h for k,h in report["output_artifact_sha256"].items()),"Evidence changed before export")
    path=directory/("TangPoetry_PR04_Gate4_Evidence_"+out.name.removeprefix("pr04_gate4_")+".zip")
    require(not path.exists(),"Evidence ZIP already exists")
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,f in sorted(files.items()):
            z.write(f,name)
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and set(z.namelist())==set(files),"Evidence ZIP validation failed")
        for k,f in files.items():
            require(z.read(k)==f.read_bytes(),"Evidence ZIP bytes mismatch")
    return path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--export-dir",type=Path,help="Optional directory for the complete, verified Gate 4 evidence ZIP")
    args=p.parse_args();root=args.project_root.resolve();processed=root/"data/processed"
    g1=prev.select([d/"jiangxing_v1_regression" for d in sorted(processed.glob("pr03_gate1_*"),reverse=True)],prev.G1,"Gate 1")
    ga=prev.select(sorted(processed.glob("pr04_gate3a_*"),reverse=True),prev.G3A,"Gate 3A")
    g3=prev.select(sorted(processed.glob("pr04_gate3b03_*"),reverse=True),prev.G3B03,"Gate 3B-03")
    g4=prev.select(sorted(processed.glob("pr04_gate3b04_*"),reverse=True),prior.G3B04,"Gate 3B-04")
    gc=prev.select(sorted(processed.glob("pr04_gate3c_*"),reverse=True),G3C,"Gate 3C")
    inputs=[(g1,prev.G1),(ga,prev.G3A),(g3,prev.G3B03),(g4,prior.G3B04),(gc,G3C)]
    print("Accepted inputs:\n"+"\n".join(str(x[0]) for x in inputs),flush=True)
    q,old,plan=regenerate(ga,g3,g4,gc)
    cases,entities,witnesses,relations=plan
    partitions=check_source_lineage(g1,q,witnesses)
    created_at=datetime.now(timezone.utc).isoformat()
    output,mapping=materialize(entities,witnesses,relations,created_at)
    require({k:len(v) for k,v in output.items()}==NEW_COUNTS,"Gate 4 materialization count mismatch")
    # Every evidence reference must be part of the accepted prior ledger.
    ev=index(old["evidence"],"evidence_id")
    require(all(r["evidence_ids"] and len(r["evidence_ids"])==len(set(r["evidence_ids"]))
                and all(x in ev for x in r["evidence_ids"]) for rows in output.values() for r in rows),"Missing or duplicate evidence")
    out=processed/("pr04_gate4_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    snapshot=out/"v1_1";snapshot.mkdir()
    for name in OLD_COUNTS:
        path=name+".jsonl";shutil.copyfile(g4/"v1_1"/path,snapshot/path)
        require(sha_file(snapshot/path)==prior.G3B04["v1_1/"+path],"Prior V1.1 bytes changed")
    for name,rows in output.items():
        write_jsonl(snapshot/(name+".jsonl"),rows)
    lineage=out/"lineage";lineage.mkdir()
    for f in PLAN_FILES:
        shutil.copyfile(gc/f,lineage/Path(f).name)
        require(sha_file(lineage/Path(f).name)==G3C[f],"Lineage bytes changed")
    write_jsonl(lineage/"work_relation_id_mapping.jsonl",mapping)
    summary=run_audit(root,g1,snapshot,out/"audit")
    require(all(prev.match(d,pins) for d,pins in inputs),"Accepted inputs changed")
    for name in OLD_COUNTS:
        path=name+".jsonl";require(sha_file(snapshot/path)==prior.G3B04["v1_1/"+path],"Prior snapshot bytes changed")
    report={
        "status":"PASSED","method":METHOD,"baseline_commit":BASELINE,"generated_at":created_at,
        "input_artifacts_verified":sum(len(p) for _,p in inputs),"inputs_unchanged":True,
        "gate3c_plan_independently_regenerated":True,"source_text_versions_verified":800,"source_occurrences_verified":400,
        "prior_v1_1_records_preserved_bytewise":sum(OLD_COUNTS.values()),"prior_v1_1_files_preserved":len(OLD_COUNTS),
        "new_v1_1_record_counts":NEW_COUNTS,"actual_new_v1_1_records":sum(NEW_COUNTS.values()),"total_v1_1_records":4006,
        "work_entity_type_counts":dict(Counter(r["work_type"] for r in output["work_entities"])),
        "work_entities_created":209,"work_versions_created":400,"collection_memberships_created":400,"work_relations_created":61,
        "collection_source_specific_slot_counts":sorted(partitions.values()),
        "work_version_status":"PROVISIONAL","work_entity_status":"PROVISIONAL","work_relation_status":"PROPOSED",
        "relation_id_prefix_mappings":len(mapping),"source_witness_text_links":400,
        "approved_candidate_decisions":0,"confirmed_candidate_relations":0,"confirmed_work_relations":0,
        "author_entities_created":0,"new_evidence_records":0,"historical_adjudication_completed":False,
        "reference_audit":summary,
        "output_artifact_sha256":{f.relative_to(out).as_posix():sha_file(f) for f in sorted(out.rglob("*")) if f.is_file()},
        "interpretation":"Provisional source-bounded entities and source-specific sequence only; no canonical title, historical authorship, historical identity, or transitive merge.",
    }
    write_json(out/"gate4_report.json",report)
    if args.export_dir:
        zip_path=export_evidence(out,args.export_dir.resolve())
        print(f"Evidence ZIP: {zip_path}",flush=True)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print("PR04 GATE 4 PASSED (provisional source-bounded knowledge entities only)")
    print(f"Evidence directory: {out}")

if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"PR04 GATE 4 FAILED: {exc}",file=sys.stderr)
        raise SystemExit(1)
