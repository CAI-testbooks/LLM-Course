#!/usr/bin/env python3
"""PR05-02: preserve source witnesses, build deterministic retrieval chunks.
No historical identity inference. Standard library only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

METHOD = "pr05-02-source-witness-corpus-v1"
ACCEPTED_GATE5_REPORT_SHA256 = "e058604597c284e3090fabd4549315a0891aadbb3b9fff37ba293a32ed5a5bb7"
MAX_CHARS = 384
OVERLAP = 48
BASE_FILES = ("source_datasets.jsonl", "source_records.jsonl", "source_occurrences.jsonl",
              "text_versions.jsonl", "work_candidates.jsonl")
LINEAGE_FILES = ("lineage/source_witness_index.jsonl", "lineage/candidate_entity_index.jsonl",
                 "lineage/noncandidate_exceptions.jsonl")
BOUNDARIES = "\n。！？；.!?;"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            require(bool(line.strip()), f"Blank line: {path}:{n}")
            obj = json.loads(line)
            require(isinstance(obj, dict), f"Non-object: {path}:{n}")
            yield obj

def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

def write(f, obj):
    f.write(dump(obj) + "\n")

def index(path, key, projection=lambda x: x):
    result = {}
    for row in rows(path):
        ident = row[key]
        require(isinstance(ident, str) and ident and ident not in result,
                f"Duplicate/invalid {key}: {ident} in {path.name}")
        result[ident] = projection(row)
    print(f"Indexed {path.name}: {len(result):,}", flush=True)
    return result

def doc_id(oid, rawhash):
    return "RD-" + sha_text(METHOD + "|" + oid + "|" + rawhash)

def chunk_id(did, start, end, text):
    return "RC-" + sha_text(f"{METHOD}|{did}|{start}|{end}|{sha_text(text)}")

def chunk_spans(text, maximum=MAX_CHARS, overlap=OVERLAP):
    """Python Unicode code-point offsets; retrieval windows, not poem boundaries."""
    require(maximum > overlap >= 0, "Invalid chunk configuration")
    require(bool(text), "Cannot chunk empty text")
    start = 0
    while start < len(text):
        end = min(start + maximum, len(text))
        if end < len(text):
            lower = start + max(overlap + 1, maximum * 3 // 4)
            # Prefer an original punctuation/line boundary in the final quarter.
            options = [i + 1 for i in range(lower - 1, end) if text[i] in BOUNDARIES]
            if options:
                end = options[-1]
        yield start, end
        if end == len(text):
            break
        start = end - overlap

def search_text(doc, fragment):
    lines = []
    for label, key in (("题名（来源记录）", "title_as_recorded"),
                       ("作者（来源记录）", "author_as_recorded")):
        if doc[key]:
            lines.append(label + "：" + doc[key])
    lines.append("原文片段：\n" + fragment)
    return "\n".join(lines)

def make_chunks(doc):
    raw = doc["source_text"]
    for no, (start, end) in enumerate(chunk_spans(raw)):
        fragment = raw[start:end]
        yield {
            "schema_version": "1.0.0", "chunk_id": chunk_id(doc["document_id"], start, end, fragment),
            "document_id": doc["document_id"], "chunk_index_zero_based": no,
            "start_char": start, "end_char_exclusive": end,
            "source_text": fragment, "source_text_sha256": sha_text(fragment),
            "search_text": search_text(doc, fragment),
            "source_occurrence_id": doc["source_occurrence_id"],
            "source_verbatim_text_version_id": doc["source_verbatim_text_version_id"],
            "source_dataset_id": doc["source_dataset_id"],
            "candidate_work_id": doc["candidate_work_id"],
            "historical_approval": False,
            "chunk_kind": "RETRIEVAL_WINDOW_NOT_HISTORICAL_SEGMENTATION"
        }

def project_record(r):
    f = r["extracted_fields"]
    return {k: r[k] for k in ("source_dataset_id", "source_release_id", "source_locator",
                              "raw_record_sha256", "quality_flags")} | {
        "title": f["title_as_recorded"], "author": f["author_name_as_recorded"]
    }

def project_occ(o):
    keys = ("source_record_id", "candidate_work_id", "occurrence_locator",
            "title_as_recorded", "author_name_as_recorded", "text_version_ids",
            "occurrence_kind", "segmentation_status", "part_index", "total_parts",
            "quality_flags")
    return {k: o[k] for k in keys}

def project_tv(t):
    text = t["text_content"]
    require(isinstance(text, str) and sha_text(text) == t["text_sha256"],
            "TextVersion content hash mismatch")
    kind = t["version_kind"]
    require(kind in ("source_verbatim", "match_normalized"), f"Unexpected TextVersion: {kind}")
    require(t["is_source_verbatim"] == (kind == "source_verbatim"), "Incorrect verbatim flag")
    if kind == "source_verbatim":
        require("\n".join(t["text_segments"]) == text and t["parent_text_version_id"] is None,
                "Verbatim text/segments mismatch")
    return {k: t[k] for k in ("source_occurrence_id", "version_kind", "text_content",
                              "text_sha256", "parent_text_version_id", "normalization_profile_id")}

def verify_witness(w, o, r, ds, raw, norm):
    oid = w["source_occurrence_id"]
    require(w["historical_approval"] is False, f"Unexpected historical approval: {oid}")
    require(w["source_record_id"] == o["source_record_id"] and
            w["source_dataset_id"] == r["source_dataset_id"] == ds["source_dataset_id"] and
            r["source_release_id"] == ds["source_release_id"], f"Source/release mismatch: {oid}")
    require(w["source_locator"] == o["occurrence_locator"] and
            w["candidate_work_id"] == o["candidate_work_id"], f"Locator/candidate mismatch: {oid}")
    require(w["author_as_recorded"] == o["author_name_as_recorded"] == r["author"] and
            w["title_as_recorded"] == o["title_as_recorded"] == r["title"], f"Metadata mismatch: {oid}")
    ri, ni = w["source_verbatim_text_version_id"], w["normalized_text_version_id"]
    require(set(o["text_version_ids"]) == {ri, ni} and
            raw["source_occurrence_id"] == norm["source_occurrence_id"] == oid and
            raw["version_kind"] == "source_verbatim" and norm["version_kind"] == "match_normalized" and
            norm["parent_text_version_id"] == ri and
            raw["text_sha256"] == w["source_verbatim_sha256"] and
            norm["text_sha256"] == w["normalized_text_sha256"], f"Text lineage mismatch: {oid}")

def make_doc(w, o, r, ds, raw, norm, c):
    verify_witness(w, o, r, ds, raw, norm)
    oid = w["source_occurrence_id"]
    cid = w["candidate_work_id"]
    require(bool(cid) and c["candidate_work_id"] == cid and bool(norm["text_content"]) and
            c["normalized_text_sha256"] == norm["text_sha256"] and
            c["historical_approval"] is False and c["work_entity_id"] == w["work_entity_id"] and
            w["source_dataset_id"] in c["source_dataset_ids"], f"Candidate lineage mismatch: {oid}")
    require(all(w[k] for k in ("work_entity_id", "work_version_id", "work_version_text_link_id",
                               "provenance_evidence_id")), f"Missing lineage: {oid}")
    rawtext = raw["text_content"]
    require(bool(rawtext), f"Empty eligible text: {oid}")
    return {
        "schema_version": "1.0.0", "document_id": doc_id(oid, raw["text_sha256"]),
        "document_kind": "SOURCE_WITNESS", "source_text": rawtext,
        "source_text_sha256": raw["text_sha256"],
        "match_normalized_text": norm["text_content"],
        "normalized_text_sha256": norm["text_sha256"],
        "normalization_profile_id": norm["normalization_profile_id"],
        "source_record_id": w["source_record_id"], "source_occurrence_id": oid,
        "source_dataset_id": w["source_dataset_id"], "source_partition_id": w["source_partition_id"],
        "source_dataset_name": ds["dataset_name"], "source_release_id": r["source_release_id"],
        "source_repository_url": ds.get("repository_url"), "source_doi": ds.get("doi"),
        "source_landing_page_url": ds.get("landing_page_url"),
        "source_record_locator": r["source_locator"], "occurrence_locator": w["source_locator"],
        "raw_record_sha256": r["raw_record_sha256"],
        "source_verbatim_text_version_id": w["source_verbatim_text_version_id"],
        "normalized_text_version_id": w["normalized_text_version_id"],
        "candidate_work_id": cid, "candidate_decision_id": c["candidate_decision_id"],
        "work_entity_id": w["work_entity_id"], "work_version_id": w["work_version_id"],
        "work_version_text_link_id": w["work_version_text_link_id"],
        "collection_membership_id": w["collection_membership_id"],
        "work_type": "SINGLE_POEM" if c["prior_gate4_candidate"] else "UNKNOWN_COMPOSITE",
        "title_as_recorded": w["title_as_recorded"], "author_as_recorded": w["author_as_recorded"],
        "author_name_id": w["author_name_id"], "attribution_assertion_id": w["attribution_assertion_id"],
        "title_assertion_id": w["title_assertion_id"],
        "segmentation_decision_id": w["segmentation_decision_id"],
        "occurrence_kind": o["occurrence_kind"], "segmentation_status": o["segmentation_status"],
        "part_index": o["part_index"], "total_parts": o["total_parts"],
        "source_sequence_label": w["source_locator"]["source_sequence_label"],
        "provenance_evidence_id": w["provenance_evidence_id"],
        "candidate_conflict_flags": c["conflict_flags"], "candidate_priority": c["priority"],
        "candidate_occurrence_count": c["occurrence_count"],
        "source_record_quality_flags": r["quality_flags"], "occurrence_quality_flags": o["quality_flags"],
        "historical_approval": False,
        "identity_scope": "SOURCE_BOUNDED_PROVISIONAL"
    }

def check_chunks(doc, chunks):
    raw = doc["source_text"]
    did = doc["document_id"]
    require(doc["historical_approval"] is False and
            sha_text(raw) == doc["source_text_sha256"] and
            sha_text(doc["match_normalized_text"]) == doc["normalized_text_sha256"] and
            did == doc_id(doc["source_occurrence_id"], doc["source_text_sha256"]), "Bad document hash/id")
    last_end = 0
    count = 0
    for no, chunk in enumerate(chunks):
        a, b = chunk["start_char"], chunk["end_char_exclusive"]
        frag = raw[a:b]
        require(chunk["document_id"] == did and chunk["chunk_index_zero_based"] == no and
                chunk["historical_approval"] is False and
                chunk["source_occurrence_id"] == doc["source_occurrence_id"] and
                chunk["source_verbatim_text_version_id"] == doc["source_verbatim_text_version_id"] and
                chunk["source_dataset_id"] == doc["source_dataset_id"] and
                chunk["candidate_work_id"] == doc["candidate_work_id"], "Chunk lineage/order mismatch")
        require(0 <= a < b <= len(raw) and b-a <= MAX_CHARS and
                a == (0 if no == 0 else last_end-OVERLAP) and b > last_end, "Chunk coverage mismatch")
        require(chunk["source_text"] == frag and chunk["source_text_sha256"] == sha_text(frag) and
                chunk["chunk_id"] == chunk_id(did,a,b,frag) and
                chunk["search_text"] == search_text(doc, frag), "Chunk content mismatch")
        last_end = b
        count += 1
    require(count > 0 and last_end == len(raw), "Incomplete source coverage")
    return count

def verify_output(out):
    docs = chunks = 0
    by_ds = Counter()
    doc_ids, chunk_ids, occurrences = set(), set(), set()
    iterator = iter(rows(out/"chunks.jsonl"))
    current = next(iterator, None)
    for doc in rows(out/"documents.jsonl"):
        did, oid = doc["document_id"], doc["source_occurrence_id"]
        require(did not in doc_ids and oid not in occurrences, "Duplicate document or occurrence")
        doc_ids.add(did); occurrences.add(oid)
        group = []
        while current is not None and current["document_id"] == did:
            require(current["chunk_id"] not in chunk_ids, "Duplicate chunk ID")
            chunk_ids.add(current["chunk_id"])
            group.append(current)
            current = next(iterator, None)
        n = check_chunks(doc, group)
        docs += 1; chunks += n; by_ds[doc["source_dataset_id"]] += 1
    require(current is None, "Orphan chunk")
    excluded = set()
    for row in rows(out/"excluded_sources.jsonl"):
        oid = row["source_occurrence_id"]
        require(oid not in excluded and oid not in occurrences and row["candidate_work_id"] is None,
                "Excluded source duplicated or searchable")
        excluded.add(oid)
    return {"documents": docs, "chunks": chunks, "excluded_sources": len(excluded),
            "documents_by_dataset": dict(by_ds), "exact_chunk_coverage": True}

def pins(source, gate5, report):
    p = {source/name: report["full_v1_0_input_sha256"][name] for name in BASE_FILES}
    p.update({gate5/name: report["output_artifact_sha256"][name] for name in LINEAGE_FILES})
    p[gate5/"gate5_report.json"] = ACCEPTED_GATE5_REPORT_SHA256
    for path, expected in p.items():
        require(sha_file(path) == expected, f"Input SHA256 mismatch: {path}")
    return p

def build(source, gate5, out):
    started = time.perf_counter()
    require(sha_file(gate5/"gate5_report.json") == ACCEPTED_GATE5_REPORT_SHA256,
            "Wrong accepted Gate 5 report")
    gate = read_json(gate5/"gate5_report.json")
    require(gate["status"] == "PASSED" and gate["historical_adjudication_completed"] is False and
            gate["candidate_memberships"] == 149028 and gate["candidate_groups"] == 107180 and
            gate["source_audit"]["source_occurrences"] == 149208 and
            gate["metrics"]["noncandidate_exceptions"] == 180, "Gate 5 acceptance mismatch")
    p = pins(source, gate5, gate)
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "stage": "PR05-02", "method": METHOD, "status": "FAILED",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gate5_report_sha256": ACCEPTED_GATE5_REPORT_SHA256,
        "inputs": {str(k): v for k,v in p.items()},
        "max_chunk_unicode_codepoints": MAX_CHARS, "overlap_codepoints": OVERLAP,
        "embedding_token_budget_validated": False, "historical_adjudication_completed": False
    }
    try:
        ds = index(source/"source_datasets.jsonl", "source_dataset_id")
        rec = index(source/"source_records.jsonl", "source_record_id", project_record)
        occ = index(source/"source_occurrences.jsonl", "source_occurrence_id", project_occ)
        tv = index(source/"text_versions.jsonl", "text_version_id", project_tv)
        cand = index(gate5/LINEAGE_FILES[1], "candidate_work_id")
        excluded = index(gate5/LINEAGE_FILES[2], "source_occurrence_id")
        counts = gate["indexed_v1_0_counts"]
        require((len(ds),len(rec),len(occ),len(tv),len(cand),len(excluded)) ==
                (counts["source_datasets"],counts["source_records"],counts["source_occurrences"],
                 counts["text_versions"],gate["candidate_groups"],180), "Input counts mismatch")
        seen, used_tv = set(), set()
        member_counts, byds, docs_by_ds, work_types, reasons = (Counter() for _ in range(5))
        n_docs = n_chunks = split_docs = whitespace_chunks = 0
        max_chars = 0
        samples = {}
        with (out/"documents.jsonl").open("x",encoding="utf-8",newline="\n") as df, \
             (out/"chunks.jsonl").open("x",encoding="utf-8",newline="\n") as cf, \
             (out/"excluded_sources.jsonl").open("x",encoding="utf-8",newline="\n") as ef:
            for w in rows(gate5/LINEAGE_FILES[0]):
                oid = w["source_occurrence_id"]
                require(oid not in seen, f"Duplicate witness: {oid}")
                seen.add(oid)
                o = occ[oid]; r = rec[w["source_record_id"]]; dataset = ds[w["source_dataset_id"]]
                ri,ni = w["source_verbatim_text_version_id"],w["normalized_text_version_id"]
                require(ri not in used_tv and ni not in used_tv and ri != ni, "Duplicate TextVersion usage")
                used_tv.update((ri,ni))
                raw,norm = tv[ri],tv[ni]
                byds[w["source_dataset_id"]] += 1
                cid = w["candidate_work_id"]
                if cid is None:
                    verify_witness(w,o,r,dataset,raw,norm)
                    e = excluded[oid]
                    reason = ("EMPTY_OR_WHITESPACE" if not raw["text_content"].strip()
                              else "PUNCTUATION_OR_NORMALIZATION_EMPTY")
                    require(not norm["text_content"] and
                            not any(w[k] for k in ("work_entity_id","work_version_id","work_version_text_link_id")) and
                            e["source_record_id"] == w["source_record_id"] and
                            e["source_dataset_id"] == w["source_dataset_id"] and
                            e["source_verbatim_text_version_id"] == ri and
                            e["source_verbatim_sha256"] == raw["text_sha256"] and
                            e["candidate_work_id"] is None and e["classification"] == reason, "Exception mismatch")
                    reasons[reason] += 1
                    write(ef, e | {"source_record_locator":r["source_locator"],
                                   "occurrence_locator":w["source_locator"],"historical_approval":False})
                else:
                    require(oid not in excluded, "Eligible witness in exception index")
                    doc = make_doc(w,o,r,dataset,raw,norm,cand[cid])
                    ch = list(make_chunks(doc))
                    require(check_chunks(doc,ch) == len(ch), "In-memory chunk check failed")
                    write(df,doc)
                    for chunk in ch:
                        write(cf,chunk)
                        whitespace_chunks += int(not chunk["source_text"].strip())
                        max_chars = max(max_chars,len(chunk["source_text"]))
                    n_docs += 1; n_chunks += len(ch); split_docs += int(len(ch)>1)
                    member_counts[cid] += 1
                    docs_by_ds[w["source_dataset_id"]] += 1
                    work_types[doc["work_type"]] += 1
                    if w["source_dataset_id"] not in samples:
                        samples[w["source_dataset_id"]] = {
                            "document_id":doc["document_id"],"source_occurrence_id":oid,
                            "title_as_recorded":doc["title_as_recorded"],"author_as_recorded":doc["author_as_recorded"],
                            "source_file_path":r["source_locator"]["source_file_path"],
                            "occurrence_locator":w["source_locator"],"text_preview":doc["source_text"][:100]
                        }
                if len(seen)%20000 == 0:
                    print(f"Processed {len(seen):,} witnesses; {n_docs:,} documents; {n_chunks:,} chunks",flush=True)
        require(seen == set(occ) and used_tv == set(tv), "Incomplete occurrence/TextVersion coverage")
        require(dict(byds) == gate["source_audit"]["source_occurrence_counts"], "Dataset occurrence count mismatch")
        require(dict(reasons) == gate["source_audit"]["noncandidate_classification"], "Exception count mismatch")
        require(n_docs == gate["candidate_memberships"] and len(member_counts) == len(cand) and
                all(member_counts[k] == c["occurrence_count"] for k,c in cand.items()), "Candidate membership count mismatch")
        require(n_docs + sum(reasons.values()) == len(occ), "Total occurrence reconciliation failed")
        print("Reading generated outputs back for independent coverage checks...",flush=True)
        audit = verify_output(out)
        require(audit["documents"] == n_docs and audit["chunks"] == n_chunks and
                audit["excluded_sources"] == len(excluded) and
                audit["documents_by_dataset"] == dict(docs_by_ds), "Output audit count mismatch")
        require(all(sha_file(path) == h for path,h in p.items()), "Accepted input changed during build")
        report.update({
            "status":"PASSED","source_occurrences":len(seen),"eligible_source_documents":n_docs,
            "candidate_groups":len(member_counts),"retrieval_chunks":n_chunks,
            "documents_by_dataset":dict(docs_by_ds),"documents_by_provisional_work_type":dict(work_types),
            "excluded_sources":sum(reasons.values()),"excluded_reasons":dict(reasons),
            "documents_with_multiple_chunks":split_docs,"max_observed_chunk_chars":max_chars,
            "whitespace_only_chunks":whitespace_chunks,"source_inputs_unchanged":True,
            "output_audit":audit,"samples":samples,
            "output_artifact_sha256":{name:sha_file(out/name) for name in
                                      ("documents.jsonl","chunks.jsonl","excluded_sources.jsonl")},
            "interpretation":"Per-source witnesses, not distinct historically confirmed poems. Chunk boundaries are retrieval windows only."
        })
    except Exception as exc:
        report["status"] = "FAILED"; report["error"] = str(exc)
        raise
    finally:
        report["elapsed_seconds"] = round(time.perf_counter()-started,3)
        (out/"pr05_02_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--gate5",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a = p.parse_args()
    try:
        report = build(a.source.resolve(),a.gate5.resolve(),a.output.resolve())
        print(json.dumps(report,ensure_ascii=True,indent=2))
        print("PR05-02 SOURCE WITNESS CORPUS PASSED")
    except Exception as e:
        print(f"PR05-02 FAILED: {e}",file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
