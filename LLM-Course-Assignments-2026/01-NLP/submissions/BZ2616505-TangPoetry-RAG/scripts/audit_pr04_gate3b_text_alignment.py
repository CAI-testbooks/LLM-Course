#!/usr/bin/env python3
"""Gate 3B-03: read-only text/alignment audit; no historical decisions or entity writes."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import sys
import unicodedata as ud
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASELINE = "e450729d7d894fcf4a835f22caba63cb88704b4d"
PINS = {
    "gate3a_report.json": "d47398a242b8efe79ea59b9f3de8b1a6ae2b71499c211e9e4f39524994a0acd4",
    "review/candidate_review_queue.jsonl": "7a8e1a7d12128f259cd080a387a307b44761531a054c81a8c66420fad30b36fa",
    "text_versions.jsonl": "5d02e8b6840be23c80ed148713d884c36b3a841216e6e211e9ce8caefb142d7a",
}
METHOD = "pr04-gate3b03-source-text-alignment-v1"
B1, B2 = "chinese_poetry_b1", "chinese_poetry_b2"
AUTHORS = ("錢起", "錢珝")

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def read_jsonl(p):
    with p.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    require(all(isinstance(r, dict) for r in rows), f"Invalid JSONL row in {p}")
    return rows

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

def select_pinned(candidates, keys):
    for directory in candidates:
        if all((directory / k).is_file() and sha_file(directory / k) == PINS[k] for k in keys):
            return directory.resolve()
    raise ValueError(f"No approved input directory matches the pinned SHA-256 values for {keys}.")

def strip_ws(s):
    return "".join(c for c in s if not c.isspace())

def strip_punct_ws(s):
    return "".join(c for c in s if not c.isspace() and not ud.category(c).startswith("P"))

def match_normalize(s):
    # Exact V1.0 importer algorithm (NFKC, discard whitespace and category P).
    return strip_punct_ws(ud.normalize("NFKC", s))

def edit_distance(a,b):
    # Ordinary code-point Levenshtein distance; no language-specific folding.
    if len(a) > len(b):
        a,b=b,a
    previous = list(range(len(a)+1))
    for j,y in enumerate(b,1):
        current=[j]
        for i,x in enumerate(a,1):
            current.append(min(current[-1]+1, previous[i]+1, previous[i-1]+(x!=y)))
        previous=current
    return previous[-1]

def raw_category(a,b):
    if a == b: return "RAW_IDENTICAL"
    if strip_ws(a) == strip_ws(b): return "WHITESPACE_ONLY"
    if strip_punct_ws(a) == strip_punct_ws(b): return "PUNCTUATION_OR_WHITESPACE"
    if match_normalize(a) == match_normalize(b): return "NFKC_PUNCTUATION_WHITESPACE_EQUIVALENT"
    return "NORMALIZED_CHAR_SEQUENCE_DIFFERS"

def version_index(rows):
    out={}
    for r in rows:
        k=r["text_version_id"]
        require(k not in out, f"Duplicate TextVersion: {k}")
        require(isinstance(r["text_content"],str) and sha_text(r["text_content"])==r["text_sha256"],f"Text hash mismatch: {k}")
        out[k]=r
    return out

def validated_members(queue, versions):
    by_slot, by_candidate, seen_versions, seen_occ = {}, {}, set(), set()
    for r in queue:
        cid=r["candidate_work_id"]
        require(cid not in by_candidate, f"Duplicate candidate {cid}")
        members=[]
        for m in r["members"]:
            oid=m["source_occurrence_id"]
            require(oid not in seen_occ, f"Duplicate occurrence {oid}")
            seen_occ.add(oid)
            ri,ni=m["source_verbatim_text_version_id"],m["normalized_text_version_id"]
            require(ri in versions and ni in versions and ri!=ni and not({ri,ni}&seen_versions),f"Invalid version references: {oid}")
            seen_versions.update([ri,ni])
            raw,norm=versions[ri],versions[ni]
            require(raw["source_occurrence_id"]==norm["source_occurrence_id"]==oid and raw["version_kind"]=="source_verbatim"
                    and norm["version_kind"]=="match_normalized" and norm["parent_text_version_id"]==ri, f"Version lineage mismatch: {oid}")
            require(raw["text_sha256"]==m["source_verbatim_sha256"] and norm["text_sha256"]==r["normalized_text_sha256"]
                    and match_normalize(raw["text_content"])==norm["text_content"],f"Normalization/hash mismatch: {oid}")
            ds,au,seq=m["source_dataset_id"],m["author_as_recorded"],int(m["sequence_as_recorded"])
            slot=(ds,au,seq)
            require(ds in (B1,B2) and au in AUTHORS and 1<=seq<=100 and slot not in by_slot, f"Invalid source slot {slot}")
            item={"candidate_work_id":cid,"metadata":m,"raw":raw["text_content"],"normalized":norm["text_content"]}
            members.append(item)
            by_slot[slot]=item
        require(len(members)==r["source_occurrence_count"] and len({m["metadata"]["source_partition_id"] for m in members})==len(members),f"Unexpected member/partition count: {cid}")
        by_candidate[cid]=members
    require(seen_versions==set(versions), "Missing TextVersion coverage")
    return by_slot,by_candidate

def comparison(a,b):
    x,y=a["metadata"],b["metadata"]
    na,nb=a["normalized"],b["normalized"]
    d=edit_distance(na,nb)
    length=max(len(na),len(nb))
    return {
        "left_candidate_work_id":a["candidate_work_id"],"right_candidate_work_id":b["candidate_work_id"],
        "left_source_occurrence_id":x["source_occurrence_id"],"right_source_occurrence_id":y["source_occurrence_id"],
        "left_dataset":x["source_dataset_id"],"right_dataset":y["source_dataset_id"],
        "left_author_as_recorded":x["author_as_recorded"],"right_author_as_recorded":y["author_as_recorded"],
        "left_sequence_as_recorded":x["sequence_as_recorded"],"right_sequence_as_recorded":y["sequence_as_recorded"],
        "left_raw_version_id":x["source_verbatim_text_version_id"],"right_raw_version_id":y["source_verbatim_text_version_id"],
        "left_provenance_evidence_id":x["provenance_evidence_id"],"right_provenance_evidence_id":y["provenance_evidence_id"],
        "raw_difference_category":raw_category(a["raw"],b["raw"]),
        "left_normalized_length":len(na),"right_normalized_length":len(nb),"normalized_edit_distance":d,
        "normalized_similarity":round(1-d/length,6) if length else 1.0,
    }

def bucket(d):
    if d==0:return "0"
    if d==1:return "1"
    if d==2:return "2"
    if d<=5:return "3-5"
    return "6+"

def components(edge_keys):
    graph=defaultdict(set)
    for u,v in edge_keys:
        require(u!=v,"Self-edge")
        graph[u].add(v);graph[v].add(u)
    seen=set();sizes=Counter()
    for u in graph:
        if u in seen: continue
        nodes=set();todo=[u]
        while todo:
            x=todo.pop()
            if x in nodes:continue
            nodes.add(x);todo.extend(graph[x]-nodes)
        seen.update(nodes);sizes[str(len(nodes))]+=1
    return len(graph),dict(sorted(sizes.items()))

def run_audit(queue, versions):
    slot,candidates=validated_members(queue,versions)
    require(len(candidates)==205 and len(slot)==400 and len(versions)==800,"Unexpected accepted subset counts")
    require(set(slot)=={(ds,au,n) for ds in (B1,B2) for au in AUTHORS for n in range(1,101)}, "Incomplete source slot coverage")
    exact=[]
    category_by_dataset=defaultdict(Counter)
    local_text=[]
    for cid,members in sorted(candidates.items()):
        for a,b in itertools.combinations(members,2):
            r=comparison(a,b)
            require(r["normalized_edit_distance"]==0 and r["raw_difference_category"]!="NORMALIZED_CHAR_SEQUENCE_DIFFERS",
                    f"Exact group has normalized difference: {cid}")
            exact.append(r)
            category_by_dataset["SAME_DATASET" if r["left_dataset"]==r["right_dataset"] else "CROSS_DATASET"][r["raw_difference_category"]]+=1
            local_text.append({"pair_type":"EXACT_CLUSTER","comparison":r,"left_source_verbatim":a["raw"],"right_source_verbatim":b["raw"]})
    require(len(exact)==282,"Exact pair count mismatch")
    edges=defaultdict(list)
    unmatched=Counter()
    matched=Counter()
    for author in AUTHORS:
        for seq in range(1,101):
            a,b=slot[(B1,author,seq)],slot[(B2,author,seq)]
            if a["candidate_work_id"]==b["candidate_work_id"]:
                matched[author]+=1
                continue
            r=comparison(a,b)
            require(r["normalized_edit_distance"]>0,"Distinct candidate IDs have exactly equal normalized text")
            unmatched[author]+=1
            edges[tuple(sorted([a["candidate_work_id"],b["candidate_work_id"]]))].append(r)
            local_text.append({"pair_type":"SAME_RECORDED_AUTHOR_SEQUENCE_DIFFERENT_CANDIDATE","comparison":r,
                               "left_source_verbatim":a["raw"],"right_source_verbatim":b["raw"],
                               "left_match_normalized":a["normalized"],"right_match_normalized":b["normalized"]})
    require(dict(unmatched)=={"錢起":37,"錢珝":41} and len(edges)==61,"Cross-candidate alignment count mismatch")
    relations=[]
    for (a,b),pairs in sorted(edges.items()):
        relations.append({
            "left_candidate_work_id":a,"right_candidate_work_id":b,
            "proposal_class":"SAME_RECORDED_AUTHOR_AND_SEQUENCE_REVIEW_ONLY",
            "review_status":"PENDING","pair_count":len(pairs),
            "minimum_normalized_edit_distance":min(p["normalized_edit_distance"] for p in pairs),
            "maximum_normalized_similarity":max(p["normalized_similarity"] for p in pairs),
            "supporting_pair_comparisons":pairs,
        })
    nodes,comp=components(edges)
    require(nodes==118 and comp=={"2":53,"3":4},"Alignment graph mismatch")
    allpairs=[p for r in relations for p in r["supporting_pair_comparisons"]]
    require(len(allpairs)==78,"Cross-candidate pair total mismatch")
    stats={
        "candidate_count":len(candidates),"occurrence_count":len(slot),"text_versions_verified":len(versions),
        "exact_match_pair_count":len(exact),"exact_raw_difference_categories":dict(Counter(x["raw_difference_category"] for x in exact)),
        "exact_raw_categories_by_dataset_scope":{k:dict(v) for k,v in category_by_dataset.items()},
        "same_author_same_sequence_exact_match_counts":dict(matched),
        "same_author_same_sequence_different_candidate_counts":dict(unmatched),
        "different_candidate_pair_count":len(allpairs),"different_candidate_edge_count":len(relations),
        "alignment_graph_nodes":nodes,"alignment_component_size_counts":comp,
        "cross_candidate_edit_distance_buckets":dict(Counter(bucket(p["normalized_edit_distance"]) for p in allpairs)),
        "cross_candidate_edit_distance_buckets_by_recorded_author":{au:dict(Counter(bucket(p["normalized_edit_distance"]) for p in allpairs if p["left_author_as_recorded"]==au)) for au in AUTHORS},
    }
    return exact,relations,local_text,stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--gate3a-dir",type=Path)
    p.add_argument("--gate1-dir",type=Path)
    args=p.parse_args()
    root=args.project_root.resolve();processed=root/"data/processed"
    g3=select_pinned([args.gate3a_dir] if args.gate3a_dir else sorted(processed.glob("pr04_gate3a_*"),reverse=True),
                     ("gate3a_report.json","review/candidate_review_queue.jsonl"))
    g1=select_pinned([args.gate1_dir] if args.gate1_dir else [d/"jiangxing_v1_regression" for d in sorted(processed.glob("pr03_gate1_*"),reverse=True)],("text_versions.jsonl",))
    report=read_json(g3/"gate3a_report.json")
    require(report["status"]=="PASSED" and report["baseline_commit"]==BASELINE and report["historical_adjudication_completed"] is False,"Invalid Gate 3A report")
    print(f"Accepted Gate 3A: {g3}\nAccepted Gate 1 TextVersion: {g1}",flush=True)
    queue=read_jsonl(g3/"review/candidate_review_queue.jsonl")
    versions=version_index(read_jsonl(g1/"text_versions.jsonl"))
    exact,relations,local_text,stats=run_audit(queue,versions)
    require(sha_file(g3/"gate3a_report.json")==PINS["gate3a_report.json"] and sha_file(g3/"review/candidate_review_queue.jsonl")==PINS["review/candidate_review_queue.jsonl"]
            and sha_file(g1/"text_versions.jsonl")==PINS["text_versions.jsonl"],"Input changed during audit")
    out=processed/("pr04_gate3b03_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    write_jsonl(out/"exact_pair_difference_metrics.jsonl",exact)
    write_jsonl(out/"alignment_relation_review_queue.jsonl",relations)
    write_jsonl(out/"LOCAL_ONLY_text_comparison.jsonl",local_text)
    summary={
        "status":"PASSED","method":METHOD,"generated_at":datetime.now(timezone.utc).isoformat(),
        "baseline_commit":BASELINE,"input_artifact_sha256":PINS,"inputs_unchanged":True,
        "historical_adjudication_completed":False,"candidate_relations_created":0,
        "work_entities_created":0,"author_entities_created":0,
        "metrics":stats,
        "interpretation":"Text difference metrics, not proof of work identity, authorship, edition priority, or historical order."
    }
    write_json(out/"gate3b03_summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print("PR04 GATE 3B-03 PASSED (text/alignment audit only)")
    print(f"Evidence directory: {out}")

if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"PR04 GATE 3B-03 FAILED: {exc}",file=sys.stderr)
        raise SystemExit(1)
