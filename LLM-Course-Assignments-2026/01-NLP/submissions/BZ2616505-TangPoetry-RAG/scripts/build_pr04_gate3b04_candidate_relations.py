#!/usr/bin/env python3
"""Gate 3B-04: validated, evidence-linked PROPOSED relations; no identity approval."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

# The previous Gate 3B-03 module is reused for independent local recomputation.
import audit_pr04_gate3b_text_alignment as text_audit

METHOD = "pr04-gate3b04-candidate-relation-v1"
BASELINE = "e450729d7d894fcf4a835f22caba63cb88704b4d"
RELTYPE = "TEXT_VARIANT_CANDIDATE"
G1 = {
    "source_datasets.jsonl":"04f66d8189dd571d6de0be0675ed64fd4efd6e7c97645e1295008815eb0d14d3",
    "source_records.jsonl":"877b0e7526ec8f396dfd9b64f13e7f0f09738228a62e1ddda56b9a8e68402e79",
    "source_occurrences.jsonl":"5bf5d67a5953b77816b241494c072694f08351e9636ea0d15194e9cc0eca50f5",
    "text_versions.jsonl":"5d02e8b6840be23c80ed148713d884c36b3a841216e6e211e9ce8caefb142d7a",
    "work_candidates.jsonl":"7db4bcd9b9bcd8569fea054bac7e2739b0681d31b299d0e3806636269f97e5a6",
}
G3A = {
    "gate3a_report.json":"d47398a242b8efe79ea59b9f3de8b1a6ae2b71499c211e9e4f39524994a0acd4",
    "review/candidate_review_queue.jsonl":"7a8e1a7d12128f259cd080a387a307b44761531a054c81a8c66420fad30b36fa",
    "v1_1/text_segments.jsonl":"b608a4ed766b2be80ef808ff7902b60493993a06f1cc1a8a097b31ceb016972b",
    "v1_1/segmentation_decisions.jsonl":"434b73dbbc044251e8ca5147da9c6a6e7900e366db56642b0d26366625cad35d",
    "v1_1/author_names.jsonl":"32a649a05c5e0d6bb7a7f9a9aa6a6ab9c399a2e1ff53caea9acc1a3566ac61d4",
    "v1_1/attribution_assertions.jsonl":"610c8fa851c5cc3037fc7f2599a5b63ad0f6bd902dbc8e07ad9d712d335f04c9",
    "v1_1/title_assertions.jsonl":"344a245a1070cdfea58d7a461c9dc6e104d5ae418548de731af0151971aa80db",
    "v1_1/candidate_decisions.jsonl":"630812bbba95a80d2453b44c92e68dba90f43f4094b48d38b45fd87ec167d4fb",
    "v1_1/evidence.jsonl":"2e8cdbde7bc764038f52b0e9cd4307db41bb5809c8272f9dc948abfdf9637977",
}
G3B03 = {
    "gate3b03_summary.json":"af8b4028056e48f98d9bd3e998959455be07c51144f1200d47a61a38052d983e",
    "exact_pair_difference_metrics.jsonl":"3e75bfab01cbf196713b8e3e49be8fa72bc2d88e7be850d97761c96057ca63e2",
    "alignment_relation_review_queue.jsonl":"3e9e06f6cc123cd3c83c1380dc8d624c582c94483a038f87bb2bd83279e70b82",
}
require = text_audit.require
sha_file = text_audit.sha_file
read_json = text_audit.read_json
read_jsonl = text_audit.read_jsonl
write_json = text_audit.write_json
write_jsonl = text_audit.write_jsonl

def canonical_hash(payload):
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()

def stable_id(prefix,*parts):
    return prefix+"-"+hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]

def match(directory,pins):
    return all((directory/k).is_file() and sha_file(directory/k)==v for k,v in pins.items())

def select(dirs,pins,label):
    for d in dirs:
        if match(d,pins):return d.resolve()
    raise ValueError(f"No approved {label} directory matches all SHA-256 identities.")

def index(rows,key):
    result={}
    for r in rows:
        k=r[key]
        require(isinstance(k,str) and k and k not in result,f"Missing or duplicate {key}: {k}")
        result[k]=r
    return result

def graph_components(edges):
    adj=defaultdict(set)
    for u,v in edges:
        require(u<v,f"Noncanonical or self edge: {u} {v}")
        adj[u].add(v);adj[v].add(u)
    node_map={}
    for start in sorted(adj):
        if start in node_map:continue
        todo=[start];members=set()
        while todo:
            node=todo.pop()
            if node in members:continue
            members.add(node);todo.extend(adj[node]-members)
        ordered=sorted(members)
        component={"component_id":stable_id("RGC",METHOD,*ordered),
                   "candidate_work_ids":ordered,"node_count":len(ordered)}
        for node in ordered:node_map[node]=component
    return node_map

def verify_and_build(queue,decisions,existing_evidence,proposals,now):
    q=index(queue,"candidate_work_id")
    d=index(decisions,"candidate_work_id")
    ev=index(existing_evidence,"evidence_id")
    require(set(q)==set(d),"Review queue/decision candidate set mismatch")
    member={}
    for cid,r in q.items():
        require(d[cid]["candidate_decision_id"]==r["candidate_decision_id"] and
                d[cid]["decision_status"]=="PROPOSED" and d[cid]["outcome"]=="UNRESOLVED" and
                "resulting_work_entity_ids" not in d[cid],"Unexpected preapproved candidate")
        aid=r["algorithm_evidence_id"]
        require(aid in ev and ev[aid]["evidence_type"]=="ALGORITHM" and ev[aid]["content_hash"]==r["normalized_text_sha256"],"Candidate algorithm evidence mismatch")
        m=r["members"]
        require(set(d[cid]["affected_source_occurrence_ids"])=={x["source_occurrence_id"] for x in m},"Candidate coverage mismatch")
        for x in m:
            oid=x["source_occurrence_id"];eid=x["provenance_evidence_id"]
            require(oid not in member and eid in ev and ev[eid]["evidence_type"]=="OTHER"
                    and ev[eid]["source_record_id"]==x["source_record_id"],"Invalid source evidence link")
            member[oid]=(cid,x)
    edge_keys=[(r["left_candidate_work_id"],r["right_candidate_work_id"]) for r in proposals]
    require(len(set(edge_keys))==len(edge_keys),"Duplicate relation edge")
    graph=graph_components(edge_keys)
    relation_rows=[];evidence_rows=[];review_rows=[];seen_pairs=set()
    for r in proposals:
        a,b=r["left_candidate_work_id"],r["right_candidate_work_id"]
        require(a<b and a in q and b in q,"Invalid candidate relation")
        require(r["review_status"]=="PENDING" and r["proposal_class"]=="SAME_RECORDED_AUTHOR_AND_SEQUENCE_REVIEW_ONLY",
                "Unexpected proposal status")
        pairs=r["supporting_pair_comparisons"]
        require(pairs and len(pairs)==r["pair_count"],"Invalid support count")
        provenance=set()
        for p in pairs:
            pair_ids=(p["left_source_occurrence_id"],p["right_source_occurrence_id"])
            require(pair_ids not in seen_pairs and pair_ids[0]!=pair_ids[1] and all(x in member for x in pair_ids),"Duplicate/invalid alignment pair")
            seen_pairs.add(pair_ids)
            require(tuple(sorted((p["left_candidate_work_id"],p["right_candidate_work_id"])))==(a,b),"Pair is not a member of its edge")
            for side,oid in zip(("left","right"),pair_ids):
                cid,x=member[oid]
                require(p[f"{side}_candidate_work_id"]==cid and p[f"{side}_dataset"]==x["source_dataset_id"]
                        and p[f"{side}_author_as_recorded"]==x["author_as_recorded"] and p[f"{side}_sequence_as_recorded"]==x["sequence_as_recorded"]
                        and p[f"{side}_raw_version_id"]==x["source_verbatim_text_version_id"]
                        and p[f"{side}_provenance_evidence_id"]==x["provenance_evidence_id"],"Pair source metadata mismatch")
                provenance.add(x["provenance_evidence_id"])
            require(p["left_dataset"]=="chinese_poetry_b1" and p["right_dataset"]=="chinese_poetry_b2"
                    and p["left_author_as_recorded"]==p["right_author_as_recorded"]
                    and p["left_sequence_as_recorded"]==p["right_sequence_as_recorded"],"Unexpected alignment criteria")
            require(p["raw_difference_category"]=="NORMALIZED_CHAR_SEQUENCE_DIFFERS" and
                    type(p["normalized_edit_distance"]) is int and p["normalized_edit_distance"]>0,"Invalid distinct-candidate comparison")
            length=max(p["left_normalized_length"],p["right_normalized_length"])
            require(length>0 and 0<p["normalized_edit_distance"]<=length and
                    p["normalized_similarity"]==round(1-p["normalized_edit_distance"]/length,6),"Distance/similarity mismatch")
        distances=[p["normalized_edit_distance"] for p in pairs]
        similarities=[p["normalized_similarity"] for p in pairs]
        require(r["minimum_normalized_edit_distance"]==min(distances) and r["maximum_normalized_similarity"]==max(similarities),"Relation aggregate mismatch")
        # These are review flags, never automatic adjudication thresholds.
        flags=[]
        component=graph[a]
        require(component==graph[b],"Inconsistent relation component")
        if component["node_count"]>2:flags.append("MULTI_NODE_COMPONENT_REVIEW")
        if max(distances)>=3:flags.append("LARGER_NORMALIZED_TEXT_DIFFERENCE")
        if any("AUTHOR_METADATA_CONFLICT" in q[c]["conflict_flags"] for c in (a,b)):
            flags.append("AUTHOR_METADATA_CONFLICT_PRESENT")
        relation_id=stable_id("CRL",METHOD,RELTYPE,a,b)
        prior_algorithm=sorted({q[a]["algorithm_evidence_id"],q[b]["algorithm_evidence_id"]})
        payload={
            "method":METHOD,"candidate_relation_id":relation_id,"relation_type":RELTYPE,
            "source_candidate_work_id":a,"target_candidate_work_id":b,
            "component":component,"review_flags":flags,
            "prior_candidate_algorithm_evidence_ids":prior_algorithm,
            "supporting_provenance_evidence_ids":sorted(provenance),
            "supporting_pair_comparisons":pairs,
        }
        payload_hash=canonical_hash(payload)
        evidence_id=stable_id("EVD",METHOD,relation_id,payload_hash)
        require(evidence_id not in ev,"Generated evidence ID collision")
        evidence_rows.append({
            "schema_version":"1.1","evidence_id":evidence_id,"evidence_type":"ALGORITHM",
            "evidence_scope":["WORK_IDENTITY","TEXT_VARIANT","SEQUENCE"],
            "content_hash":payload_hash,
            "independence_note":"Derived from previously imported B1/B2 data, Gate 3A candidate evidence and Gate 3B-03 comparisons; not an independent historical source.",
            "reliability_note":"SHA-256 of the UTF-8 canonical JSON payload in relation_evidence_review.jsonl (payload field; sorted object keys, compact separators, ensure_ascii=False). Same recorded author and sequence plus measured normalized-text difference proposes review only, not historical identity, attribution or preferred edition.",
            "created_at":now,
        })
        relation_rows.append({
            "schema_version":"1.1","candidate_relation_id":relation_id,
            "source_candidate_work_id":a,"target_candidate_work_id":b,
            "relation_type":RELTYPE,"status":"PROPOSED",
            "rationale":f"{len(pairs)} matched source-slot comparison(s), normalized edit distance(s) {distances}; lexical ID orientation only. Review flags: {', '.join(flags) or 'none'}. No identity resolution, author adjudication, direction or transitive merge is asserted.",
            "evidence_ids":sorted(provenance|set(prior_algorithm)|{evidence_id}),
            "created_at":now,
        })
        review_rows.append({
            "candidate_relation_id":relation_id,"relation_evidence_id":evidence_id,
            "payload_sha256":payload_hash,"payload":payload,
            "minimum_normalized_edit_distance":min(distances),"maximum_normalized_edit_distance":max(distances),
            "minimum_normalized_similarity":min(similarities),"maximum_normalized_similarity":max(similarities),
            "support_count":len(pairs),"review_status":"PENDING",
        })
    require(len({r["candidate_relation_id"] for r in relation_rows})==len(relation_rows)
            and len({r["evidence_id"] for r in evidence_rows})==len(evidence_rows),"Generated ID collision")
    return relation_rows,evidence_rows,review_rows

def audit_output(root,g1,snapshot,out):
    subprocess.run([sys.executable,str(root/"scripts/validate_v1_1_references.py"),
                    "--v1-data-dir",str(g1),"--v1-1-data-dir",str(snapshot),
                    "--schema-dir",str(root/"schemas/v1.1"),"--out-dir",str(out)],
                    cwd=root,check=True)
    reports=list(out.glob("v1_1_referential_integrity_audit_*.json"))
    require(len(reports)==1,"Expected exactly one new audit report")
    s=read_json(reports[0])["summary"]
    require(s["status"]=="PASSED" and s["errors"]==s["warnings"]==s["schema_invalid_count"]==0 and
            s["v1_0_files_loaded"]==5 and s["v1_1_files_loaded"]==8 and s["v1_1_records"]==2536
            and s["schemas_checked"]==18,f"Unexpected audit summary: {s}")
    return s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--gate1-dir",type=Path)
    p.add_argument("--gate3a-dir",type=Path)
    p.add_argument("--gate3b03-dir",type=Path)
    args=p.parse_args()
    root=args.project_root.resolve();processed=root/"data/processed"
    g1=select([args.gate1_dir] if args.gate1_dir else [d/"jiangxing_v1_regression" for d in sorted(processed.glob("pr03_gate1_*"),reverse=True)],G1,"Gate 1")
    g3a=select([args.gate3a_dir] if args.gate3a_dir else sorted(processed.glob("pr04_gate3a_*"),reverse=True),G3A,"Gate 3A")
    g3b=select([args.gate3b03_dir] if args.gate3b03_dir else sorted(processed.glob("pr04_gate3b03_*"),reverse=True),G3B03,"Gate 3B-03")
    print(f"Accepted Gate 1: {g1}\nAccepted Gate 3A: {g3a}\nAccepted Gate 3B-03: {g3b}",flush=True)
    a_report=read_json(g3a/"gate3a_report.json");b_report=read_json(g3b/"gate3b03_summary.json")
    require(all(r["status"]=="PASSED" and r["historical_adjudication_completed"] is False and r["baseline_commit"]==BASELINE for r in [a_report,b_report]),"Unexpected prior report status")
    q=read_jsonl(g3a/"review/candidate_review_queue.jsonl")
    decisions=read_jsonl(g3a/"v1_1/candidate_decisions.jsonl")
    evidence=read_jsonl(g3a/"v1_1/evidence.jsonl")
    require(len(q)==len(decisions)==205 and len(evidence)==407,"Unexpected Gate 3A counts")
    original_candidates=index(read_jsonl(g1/"work_candidates.jsonl"),"candidate_work_id")
    require(set(original_candidates)=={r["candidate_work_id"] for r in q},"V1.0 candidate membership mismatch")
    for r in q:
        c=original_candidates[r["candidate_work_id"]]
        require(c["historical_identity_confirmed"] is False and c["resolved_work_id"] is None and
                set(c["source_occurrence_ids"])=={m["source_occurrence_id"] for m in r["members"]},"Invalid V1.0 candidate snapshot")
    # Re-run the actual local text comparison and compare every output row, not merely aggregate counts.
    versions=text_audit.version_index(read_jsonl(g1/"text_versions.jsonl"))
    exact,proposals,_,stats=text_audit.run_audit(q,versions)
    require(exact==read_jsonl(g3b/"exact_pair_difference_metrics.jsonl")
            and proposals==read_jsonl(g3b/"alignment_relation_review_queue.jsonl")
            and stats==b_report["metrics"],"Recomputed text-alignment evidence differs from accepted Gate 3B-03")
    now=datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00","Z")
    relation_rows,new_evidence,review_rows=verify_and_build(q,decisions,evidence,proposals,now)
    distance_counts=Counter(str(r["maximum_normalized_edit_distance"]) for r in review_rows)
    support_counts=Counter(str(r["support_count"]) for r in review_rows)
    components={r["payload"]["component"]["component_id"]:r["payload"]["component"] for r in review_rows}
    comp_counts=Counter(str(r["node_count"]) for r in components.values())
    flags=Counter(f for r in review_rows for f in r["payload"]["review_flags"])
    require(len(relation_rows)==len(new_evidence)==len(review_rows)==61 and dict(distance_counts)=={"1":44,"2":11,"3":6}
            and dict(support_counts)=={"1":44,"2":17} and dict(comp_counts)=={"2":53,"3":4}
            and flags["MULTI_NODE_COMPONENT_REVIEW"]==8 and sum(r["support_count"] for r in review_rows)==78,"Baseline relation distribution mismatch")
    require(sum(len(r["evidence_ids"]) for r in relation_rows)==339,"Unexpected evidence reference count")
    for review in review_rows:
        require(canonical_hash(review["payload"])==review["payload_sha256"],"Payload re-hash failed")
    out=processed/("pr04_gate3b04_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False);snapshot=out/"v1_1";snapshot.mkdir()
    for key,expected in G3A.items():
        if key.startswith("v1_1/") and key!="v1_1/evidence.jsonl":
            dest=snapshot/Path(key).name
            shutil.copyfile(g3a/key,dest)
            require(sha_file(dest)==expected,f"Snapshot copy changed: {dest}")
    original_bytes=(g3a/"v1_1/evidence.jsonl").read_bytes()
    require(original_bytes.endswith(b"\n"),"Gate 3A evidence must end in newline")
    with (snapshot/"evidence.jsonl").open("wb") as f:
        f.write(original_bytes)
        for r in new_evidence:
            f.write((json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode("utf-8"))
    write_jsonl(snapshot/"candidate_relations.jsonl",relation_rows)
    review_dir=out/"review";review_dir.mkdir()
    write_jsonl(review_dir/"relation_evidence_review.jsonl",review_rows)
    write_jsonl(review_dir/"relation_components.jsonl",sorted(components.values(),key=lambda x:x["component_id"]))
    s=audit_output(root,g1,snapshot,out/"audit")
    require(match(g1,G1) and match(g3a,G3A) and match(g3b,G3B03),"Accepted inputs changed during Gate 3B-04")
    report={
        "status":"PASSED","method":METHOD,"baseline_commit":BASELINE,"generated_at":now,
        "input_artifacts_verified":len(G1)+len(G3A)+len(G3B03),"inputs_unchanged":True,
        "independently_recomputed_exact_pairs":len(exact),"independently_recomputed_alignment_pairs":78,
        "candidate_relations_created":61,"relation_type":RELTYPE,"relation_status":"PROPOSED",
        "algorithm_evidence_added":61,"evidence_total":468,"relation_evidence_reference_count":339,
        "relation_distance_counts":dict(distance_counts),"relation_support_counts":dict(support_counts),
        "component_size_counts":dict(comp_counts),"review_flag_counts":dict(flags),
        "approved_candidate_decisions":0,"confirmed_candidate_relations":0,
        "historical_adjudication_completed":False,"work_entities_created":0,"author_entities_created":0,
        "reference_audit":s,
        "output_artifact_sha256":{str(p.relative_to(out)).replace("\\","/"):sha_file(p)
                 for p in sorted(out.rglob("*.jsonl"))},
        "interpretation":"Only proposed undirected text-variant candidate relations; no historical work merge, author confirmation or transitive closure.",
    }
    write_json(out/"gate3b04_report.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print("PR04 GATE 3B-04 PASSED (candidate relations proposed only)")
    print(f"Evidence directory: {out}")

if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"PR04 GATE 3B-04 FAILED: {exc}",file=sys.stderr)
        raise SystemExit(1)
