#!/usr/bin/env python3
"""PR04 Gate 3A: evidence-linked candidate review preparation, not adjudication."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

V10 = {
    "source_datasets": ("source_dataset_id", 2),
    "source_records": ("source_record_id", 202),
    "source_occurrences": ("source_occurrence_id", 400),
    "text_versions": ("text_version_id", 800),
    "work_candidates": ("candidate_work_id", 205),
}
V11 = {
    "text_segments": ("text_segment_id", 600),
    "segmentation_decisions": ("segmentation_decision_id", 400),
    "author_names": ("author_name_id", 2),
    "attribution_assertions": ("attribution_assertion_id", 400),
    "title_assertions": ("title_assertion_id", 400),
    "evidence": ("evidence_id", 202),
}
BASELINE_STATS = {
    "shared_across_partitions": 134, "single_partition": 71,
    "author_conflict": 73, "cross_sequence": 38, "pairwise_edges": 282,
    "candidates": 205, "occurrences": 400,
}
METHOD = "pr04-gate3a-exact-text-review-v1"
BASELINE_COMMIT = "e450729d7d894fcf4a835f22caba63cb88704b4d"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def stable_id(prefix, *parts):
    return prefix + "-" + sha_text("\x1f".join(parts))[:32]

def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    require(all(isinstance(row, dict) for row in rows), f"Non-object JSONL: {path}")
    return rows

def index(rows, key):
    result = {}
    for row in rows:
        identifier = row.get(key)
        require(isinstance(identifier, str) and identifier and identifier not in result,
                f"Missing/duplicate {key}: {identifier}")
        result[identifier] = row
    return result

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

def verify_manifest(manifest):
    expected = {k + ".jsonl": n for k, (_, n) in (V10 | V11).items()}
    require(isinstance(manifest, list) and len(manifest) == len(expected), "Invalid manifest size")
    result = {}
    for row in manifest:
        f = row["File"]
        require(f in expected and f not in result and row["Records"] == expected[f],
                f"Invalid manifest record: {f}")
        digit = row["SHA256"].lower()
        require(len(digit) == 64 and all(c in "0123456789abcdef" for c in digit), f"Invalid SHA: {f}")
        require(isinstance(row["Bytes"], int) and row["Bytes"] > 0, f"Invalid size: {f}")
        result[f] = {"sha256": digit, "bytes": row["Bytes"], "records": row["Records"]}
    return result

def matches(directory, spec, names):
    for name in names:
        filename = name + ".jsonl"
        p = directory / filename
        if not p.is_file() or p.stat().st_size != spec[filename]["bytes"] or sha_file(p) != spec[filename]["sha256"]:
            return False
    return True

def select_baseline(processed, supplied, pattern, suffix, manifest, names):
    dirs = [supplied.resolve()] if supplied else [
        (p / suffix).resolve() if suffix else p.resolve()
        for p in sorted(processed.glob(pattern), reverse=True) if p.is_dir()
    ]
    eligible = [p for p in dirs if matches(p, manifest, names)]
    require(eligible, f"No exact PR03 accepted artifact match for {pattern}; "
                      "restore the original accepted artifacts (do not regenerate or change the manifest).")
    return eligible[0]

def load_layer(directory, definition):
    out = {}
    for name, (id_key, count) in definition.items():
        rows = read_jsonl(directory / (name + ".jsonl"))
        require(len(rows) == count, f"Record count changed: {name}")
        out[name] = index(rows, id_key)
    return out

def one_per_subject(rows, name, occurrence_ids):
    result = {}
    for row in rows.values():
        require(row.get("subject_type") == "SOURCE_OCCURRENCE", f"Unexpected {name} subject type")
        subject = row["subject_id"]
        require(subject in occurrence_ids and subject not in result, f"Invalid/duplicate {name}: {subject}")
        result[subject] = row
    require(set(result) == occurrence_ids, f"Incomplete {name} coverage")
    return result

def prepare_review(v10, v11, now):
    records = v10["source_records"]
    occs = v10["source_occurrences"]
    versions = v10["text_versions"]
    candidates = v10["work_candidates"]
    names = v11["author_names"]
    evidence = v11["evidence"]
    by_record = {}
    for row in evidence.values():
        rec = row.get("source_record_id")
        require(rec in records and rec not in by_record, f"Invalid/duplicate provenance evidence: {rec}")
        require(row.get("evidence_type") == "OTHER" and "SOURCE_PROVENANCE" in row["evidence_scope"],
                f"Unexpected Gate 2 evidence type: {rec}")
        require(row.get("content_hash") == records[rec]["raw_record_sha256"], f"Evidence hash mismatch: {rec}")
        require(row["locator"]["json_pointer"] == records[rec]["source_locator"]["json_pointer"],
                f"Evidence locator mismatch: {rec}")
        by_record[rec] = row["evidence_id"]
    require(set(by_record) == set(records), "Incomplete source evidence coverage")
    attrs = one_per_subject(v11["attribution_assertions"], "attribution", set(occs))
    titles = one_per_subject(v11["title_assertions"], "title", set(occs))
    all_by_candidate = defaultdict(set)
    all_versions = set()
    for oid, o in occs.items():
        require(o["candidate_work_id"] in candidates, f"Dangling candidate: {oid}")
        all_by_candidate[o["candidate_work_id"]].add(oid)
    queue, decisions, algorithm_evidence = [], [], []
    stats = Counter()
    for cid, c in sorted(candidates.items()):
        require(c["candidate_status"] == "unverified" and c["historical_identity_confirmed"] is False
                and c["resolved_work_id"] is None, f"Non-unverified baseline candidate: {cid}")
        member_ids = sorted(c["source_occurrence_ids"])
        require(member_ids and len(member_ids) == len(set(member_ids)) and set(member_ids) == all_by_candidate[cid],
                f"Candidate/member mismatch: {cid}")
        require(c["normalized_text"] and sha_text(c["normalized_text"]) == c["normalized_text_sha256"],
                f"Candidate text hash mismatch: {cid}")
        provenance, member_rows, partitions, authors, texts, sequences, title_labels, record_ids, datasets = (
            set(), [], Counter(), set(), set(), set(), set(), set(), set()
        )
        for oid in member_ids:
            o = occs[oid]
            rec_id = o["source_record_id"]
            require(rec_id in records, f"Dangling source record: {oid}")
            sr = records[rec_id]
            ds = sr["source_dataset_id"]
            require(ds in v10["source_datasets"], f"Dangling dataset: {ds}")
            partition = f"{ds}@{sr['source_release_id']}:{sr['source_locator']['source_file_path']}"
            partitions[partition] += 1
            record_ids.add(rec_id)
            datasets.add(ds)
            ev = by_record[rec_id]
            provenance.add(ev)
            tv_ids = o["text_version_ids"]
            require(len(tv_ids) == 2 and len(set(tv_ids)) == 2
                    and all(t in versions and t not in all_versions for t in tv_ids),
                    f"Unexpected TextVersion references: {oid}")
            all_versions.update(tv_ids)
            tv = {versions[t]["version_kind"]: versions[t] for t in tv_ids}
            require(set(tv) == {"source_verbatim", "match_normalized"} and
                    all(x["source_occurrence_id"] == oid and sha_text(x["text_content"]) == x["text_sha256"]
                        for x in tv.values()), f"TextVersion identity/hash mismatch: {oid}")
            require(tv["match_normalized"]["text_content"] == c["normalized_text"]
                    and tv["match_normalized"]["text_sha256"] == c["normalized_text_sha256"]
                    and tv["match_normalized"]["normalization_profile_id"] == c["normalization_profile_id"]
                    and tv["match_normalized"]["parent_text_version_id"] == tv["source_verbatim"]["text_version_id"],
                    f"Normalized text not equal to candidate: {oid}")
            texts.add(tv["source_verbatim"]["text_sha256"])
            a, t = attrs[oid], titles[oid]
            require(a["source_record_id"] == rec_id and t["source_record_id"] == rec_id
                    and a["evidence_ids"] == [ev] and t["evidence_ids"] == [ev],
                    f"Gate 2 evidence/record link mismatch: {oid}")
            require(a["assessment_status"] == "UNASSESSED" and a["evidence_strength"] == "UNASSESSED"
                    and a["assertion_kind"] == "SOURCE_RECORDED" and "author_entity_id" not in a
                    and t["status"] == "UNASSESSED" and t["title_type"] == "SOURCE_RECORDED",
                    f"Unexpected Gate 2 assertion status: {oid}")
            name_id = a["author_name_id"]
            require(name_id in names and names[name_id]["name_as_recorded"] == (o["author_name_as_recorded"] or "").strip()
                    and t["title_as_recorded"] == (o["title_as_recorded"] or "").strip(), f"Source label mismatch: {oid}")
            author = o["author_name_as_recorded"]
            title = o["title_as_recorded"]
            seq = o["occurrence_locator"]["source_sequence_label"]
            if author:
                authors.add(author)
            if title:
                title_labels.add(title)
            if seq is not None:
                sequences.add(seq)
            member_rows.append({
                "source_occurrence_id": oid, "source_record_id": rec_id, "source_dataset_id": ds,
                "source_partition_id": partition, "source_locator": o["occurrence_locator"],
                "source_file_path": sr["source_locator"]["source_file_path"],
                "author_as_recorded": author, "title_as_recorded": title,
                "sequence_as_recorded": seq,
                "metadata_scope": "COLLECTION_INHERITED" if o["occurrence_kind"] == "poem_within_collection_record" else "SOURCE_OCCURRENCE",
                "source_verbatim_text_version_id": tv["source_verbatim"]["text_version_id"],
                "source_verbatim_sha256": tv["source_verbatim"]["text_sha256"],
                "normalized_text_version_id": tv["match_normalized"]["text_version_id"],
                "attribution_assertion_id": a["attribution_assertion_id"],
                "title_assertion_id": t["title_assertion_id"], "provenance_evidence_id": ev,
            })
        require(set(c["source_partition_ids"]) == set(partitions) and set(c["source_record_ids"]) == record_ids
                and set(c["source_dataset_ids"]) == datasets and set(c["author_names_as_recorded"]) == authors
                and set(c["title_variants_as_recorded"]) == title_labels,
                f"Candidate aggregates differ from source: {cid}")
        flags = []
        if len(authors) > 1: flags.append("AUTHOR_METADATA_CONFLICT")
        if len(sequences) > 1: flags.append("CROSS_SEQUENCE_ALIGNMENT")
        if len(title_labels) > 1: flags.append("TITLE_VARIANT")
        if len(texts) > 1: flags.append("TEXT_VARIANT")
        if len(partitions) == 1: flags.append("SINGLE_SOURCE_ONLY")
        require(set(flags) == set(c["conflict_flags"]), f"Candidate conflict flags mismatch: {cid}")
        priority = "HIGH" if len(authors) > 1 or len(sequences) > 1 else "MEDIUM" if len(partitions) == 1 else "LOW"
        require(c["review"]["priority"] == priority, f"Priority mismatch: {cid}")
        stats["candidates"] += 1
        stats["occurrences"] += len(member_ids)
        stats["shared_across_partitions" if len(partitions) > 1 else "single_partition"] += 1
        stats["author_conflict"] += int(len(authors) > 1)
        stats["cross_sequence"] += int(len(sequences) > 1)
        sizes = list(partitions.values())
        stats["pairwise_edges"] += sum(min(a,b) for i,a in enumerate(sizes) for b in sizes[i+1:])
        algo_id = stable_id("EVD", METHOD, cid, c["normalized_text_sha256"])
        decision_id = stable_id("CDS", METHOD, cid)
        algorithm_evidence.append({
            "schema_version": "1.1", "evidence_id": algo_id, "evidence_type": "ALGORITHM",
            "evidence_scope": ["WORK_IDENTITY", "TEXT_VARIANT"],
            "content_hash": c["normalized_text_sha256"],
            "independence_note": "Computed from existing candidate members; not a new independent documentary source.",
            "reliability_note": "Exact match of V1.0 normalized text verified; does not establish historical work identity, authorship, sequence or preferred title. Method: " + METHOD,
            "created_at": now,
        })
        rationale = ("Exact normalized-text candidate independently reconciled with recorded source IDs and hashes; "
                     "historical work identity remains unresolved. " + ("Flags: " + ", ".join(flags) if flags else "No listed metadata conflicts; absence of conflict is not confirmation."))
        decisions.append({
            "schema_version": "1.1", "candidate_decision_id": decision_id, "candidate_work_id": cid,
            "outcome": "UNRESOLVED", "affected_source_occurrence_ids": member_ids,
            "rationale": rationale, "reviewer": "algorithm:" + METHOD,
            "evidence_ids": sorted(provenance | {algo_id}), "decision_status": "PROPOSED",
            "decided_at": now, "created_at": now,
        })
        queue.append({
            "candidate_work_id": cid, "candidate_decision_id": decision_id,
            "priority": priority, "conflict_flags": flags, "source_occurrence_count": len(member_ids),
            "source_partition_count": len(partitions), "source_record_count": len(record_ids),
            "source_dataset_count": len(datasets), "authors_as_recorded": sorted(authors),
            "titles_as_recorded": sorted(title_labels), "sequence_labels_as_recorded": sorted(sequences),
            "normalized_text_sha256": c["normalized_text_sha256"],
            "provenance_evidence_ids": sorted(provenance), "algorithm_evidence_id": algo_id,
            "review_status": "PENDING_HUMAN_OR_DOCUMENTARY_REVIEW",
            "members": member_rows,
        })
    require(all_versions == set(versions), "TextVersion coverage mismatch")
    require(len(set(x["evidence_id"] for x in algorithm_evidence)) == len(algorithm_evidence)
            and not set(x["evidence_id"] for x in algorithm_evidence) & set(evidence),
            "Algorithm evidence IDs collide")
    rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    queue.sort(key=lambda x: (rank[x["priority"]], x["candidate_work_id"]))
    return queue, decisions, algorithm_evidence, dict(stats)

def audit_output(root, input_dir, v11_dir, audit_dir):
    validator = root / "scripts/validate_v1_1_references.py"
    schemas = root / "schemas/v1.1"
    subprocess.run([sys.executable, str(validator), "--v1-data-dir", str(input_dir),
                    "--v1-1-data-dir", str(v11_dir), "--schema-dir", str(schemas),
                    "--out-dir", str(audit_dir)], cwd=root, check=True)
    reports = list(audit_dir.glob("v1_1_referential_integrity_audit_*.json"))
    require(len(reports) == 1, "Expected exactly one new cross-file audit")
    report = read_json(reports[0])
    s = report["summary"]
    require(s["status"] == "PASSED" and s["errors"] == s["warnings"] == s["schema_invalid_count"] == 0
            and s["v1_0_files_loaded"] == 5 and s["v1_1_files_loaded"] == 7
            and s["v1_1_records"] == 2414 and s["schemas_checked"] == 18,
            f"Unexpected cross-file audit summary: {s}")
    return s

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--gate1-dir", type=Path, help="Exact accepted Gate 1 jiangxing_v1_regression directory")
    p.add_argument("--gate2-dir", type=Path, help="Exact accepted Gate 2 output directory")
    args = p.parse_args()
    root = args.project_root.resolve()
    processed = root / "data/processed"
    manifest_path = root / "docs/pr04/PR03_ACCEPTED_ARTIFACT_MANIFEST.json"
    manifest = verify_manifest(read_json(manifest_path))
    manifest_sha = sha_file(manifest_path)
    g1 = select_baseline(processed, args.gate1_dir, "pr03_gate1_*", "jiangxing_v1_regression", manifest, V10)
    g2 = select_baseline(processed, args.gate2_dir, "pr03_gate2_*", "", manifest, V11)
    print(f"Accepted Gate 1 input: {g1}\nAccepted Gate 2 input: {g2}", flush=True)
    lineage = read_json(g2 / "input_manifest.json")
    require(lineage["read_only_inputs_verified_unchanged"] is True, "Gate 2 lineage did not verify inputs")
    for name in V10:
        f = name + ".jsonl"
        require(lineage["inputs"][f]["sha256"].lower() == manifest[f]["sha256"]
                and lineage["inputs"][f]["records"] == manifest[f]["records"], f"Gate 2 lineage mismatch: {f}")
    require(read_json(g2 / "build_report.json")["status"] == "PASSED", "Gate 2 build did not pass")
    v10 = load_layer(g1, V10)
    v11 = load_layer(g2, V11)
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    queue, decisions, algorithm_evidence, stats = prepare_review(v10, v11, now)
    require(stats == BASELINE_STATS, f"Baseline reconciliation mismatch: {stats}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = processed / ("pr04_gate3a_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "v1_1"
    snapshot.mkdir()
    for name in V11:
        if name != "evidence":
            filename = name + ".jsonl"
            shutil.copyfile(g2 / filename, snapshot / filename)
            require(sha_file(snapshot / filename) == manifest[filename]["sha256"], f"Copy mismatch: {filename}")
    # Write the original evidence bytes verbatim, then append derived algorithm evidence.
    prior = (g2 / "evidence.jsonl").read_bytes()
    require(prior.endswith(b"\n"), "Gate 2 evidence must end with a newline")
    with (snapshot / "evidence.jsonl").open("wb") as f:
        f.write(prior)
        for item in algorithm_evidence:
            f.write((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    write_jsonl(snapshot / "candidate_decisions.jsonl", decisions)
    review_dir = out / "review"
    review_dir.mkdir()
    write_jsonl(review_dir / "candidate_review_queue.jsonl", queue)
    # Review worksheet is a local aid, never treated as a Schema entity.
    csv_fields = ["candidate_work_id", "candidate_decision_id", "priority", "conflict_flags",
                  "source_occurrence_count", "source_partition_count", "source_record_count",
                  "source_dataset_count", "authors_as_recorded", "titles_as_recorded",
                  "sequence_labels_as_recorded", "normalized_text_sha256", "review_status"]
    with (review_dir / "candidate_review_queue.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for row in queue:
            selected = {k: row[k] for k in csv_fields}
            for k, value in selected.items():
                if isinstance(value, list):
                    selected[k] = json.dumps(value, ensure_ascii=False)
            w.writerow(selected)
    summary = audit_output(root, g1, snapshot, out / "audit")
    require(matches(g1, manifest, V10) and matches(g2, manifest, V11) and sha_file(manifest_path) == manifest_sha,
            "Read-only baseline changed during the run")
    result = {
        "report_type": "PR04 Gate 3A candidate review preparation",
        "status": "PASSED", "historical_adjudication_completed": False,
        "baseline_commit": BASELINE_COMMIT, "generated_at": now, "method": METHOD,
        "gate1_dir": str(g1), "gate2_dir": str(g2),
        "accepted_manifest_sha256": manifest_sha, "input_artifacts_verified": len(manifest),
        "baseline_reconciliation": stats, "review_priority_counts": dict(Counter(x["priority"] for x in queue)),
        "conflict_flag_counts": dict(Counter(flag for x in queue for flag in x["conflict_flags"])),
        "proposed_unresolved_decisions": len(decisions), "approved_decisions": 0,
        "new_algorithm_evidence": len(algorithm_evidence), "original_provenance_evidence": len(v11["evidence"]),
        "work_entities_created": 0, "author_entities_created": 0,
        "candidate_relations_created": 0,
        "reference_audit": summary, "inputs_unchanged": True,
    }
    write_json(out / "gate3a_report.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("PR04 GATE 3A PASSED (review preparation only)")
    print(f"Evidence directory: {out}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"PR04 GATE 3A FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
