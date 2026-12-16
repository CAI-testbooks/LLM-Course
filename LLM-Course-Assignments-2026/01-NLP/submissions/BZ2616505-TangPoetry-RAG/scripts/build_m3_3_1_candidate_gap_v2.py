import json
import csv
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

ROOT = Path.cwd()
V1 = ROOT / "data/processed/v1"
V11 = ROOT / "data/processed/v1_1"
REPORT = V11 / "reports"
SCHEMA = ROOT / "schemas/v1.1_v0.2"

def iter_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception as e:
                    raise RuntimeError(f"{path}:{n}: {e}")

def norm_id(value):
    if value is None:
        return None
    value = str(value).strip()
    return value if value else None

def parse_ids(value):
    if value is None:
        return []

    if isinstance(value, (list, tuple, set)):
        return [str(x) for x in value if x is not None]

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []

        try:
            decoded = json.loads(value)
            if isinstance(decoded, list):
                return [str(x) for x in decoded if x is not None]
            if isinstance(decoded, str) and decoded:
                return [decoded]
        except Exception:
            pass

        return [value]

    return []

def candidate_id_of(row):
    for key in (
        "candidate_work_id",
        "work_candidate_id",
        "candidate_id"
    ):
        value = norm_id(row.get(key))
        if value:
            return value
    return None

def schema_info(name):
    p = SCHEMA / (name + ".schema.json")
    if not p.exists():
        return {"exists": False}

    obj = json.loads(p.read_text(encoding="utf-8-sig"))

    return {
        "exists": True,
        "required": obj.get("required", []),
        "properties": list((obj.get("properties") or {}).keys()),
        "additionalProperties": obj.get("additionalProperties")
    }

print("=" * 76)
print("M3.3.1 CANDIDATE GAP ANALYSIS V2")
print("=" * 76)

REPORT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Target IDs
# --------------------------------------------------

audits = sorted(
    REPORT.glob("m3_3_0_4_coverage_reconciliation_*.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not audits:
    raise RuntimeError("M3.3.0.4 audit report missing.")

audit_path = audits[0]
audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))

target_ids = set()

for item in (audit.get("processed_table_hits") or {}).values():
    target_ids.update(
        str(x) for x in (item.get("fields") or {}).keys()
    )

if len(target_ids) != 180:
    raise RuntimeError(
        f"Target count mismatch: expected 180, found {len(target_ids)}"
    )

print("\n[1] TARGET:", len(target_ids))
print("Audit:", audit_path.name)

# --------------------------------------------------
# 2. Required input files
# --------------------------------------------------

files = {
    "source_occurrences": V1 / "source_occurrences.jsonl",
    "source_records": V1 / "source_records.jsonl",
    "text_versions": V1 / "text_versions.jsonl",
    "work_candidates": V1 / "work_candidates.jsonl",
    "candidate_memberships":
        V11 / "candidates/candidate_memberships.jsonl",
    "normalization_results":
        V11 / "normalization/normalization_results.jsonl"
}

for name, path in files.items():
    if not path.is_file():
        raise RuntimeError(f"Required input missing: {name}: {path}")

# --------------------------------------------------
# 3. Source occurrence indexing
# --------------------------------------------------

occurrences = {}
all_occurrence_ids = set()
occurrence_duplicates = Counter()
occurrence_total = 0

for row in iter_jsonl(files["source_occurrences"]):
    occurrence_total += 1
    sid = norm_id(row.get("source_occurrence_id"))

    if not sid:
        continue

    all_occurrence_ids.add(sid)

    if sid in target_ids:
        if sid in occurrences:
            occurrence_duplicates[sid] += 1
        occurrences[sid] = row

target_record_ids = {
    norm_id(row.get("source_record_id"))
    for row in occurrences.values()
    if norm_id(row.get("source_record_id"))
}

print("\n[2] SOURCE OCCURRENCES")
print("Total rows:", occurrence_total)
print("Unique IDs:", len(all_occurrence_ids))
print("Target occurrences:", len(occurrences))
print("Target source record IDs:", len(target_record_ids))
print("Duplicate target IDs:", sum(occurrence_duplicates.values()))

# --------------------------------------------------
# 4. Source record indexing
# --------------------------------------------------

source_records = defaultdict(list)
source_record_total = 0

for row in iter_jsonl(files["source_records"]):
    source_record_total += 1
    rid = norm_id(row.get("source_record_id"))

    if rid in target_record_ids:
        source_records[rid].append(row)

print("\n[3] SOURCE RECORDS")
print("Total rows:", source_record_total)
print("Target source records found:", len(source_records))
print("Target source record duplicates:",
      sum(max(0, len(v)-1) for v in source_records.values()))

# --------------------------------------------------
# 5. Text version indexing
# --------------------------------------------------

version_counts = Counter()
verbatim_counts = Counter()
verbatim_version_ids = defaultdict(list)

for row in iter_jsonl(files["text_versions"]):
    sid = norm_id(row.get("source_occurrence_id"))

    if sid not in target_ids:
        continue

    version_counts[sid] += 1

    if (
        row.get("version_kind") == "source_verbatim"
        or row.get("is_source_verbatim") is True
    ):
        verbatim_counts[sid] += 1
        verbatim_version_ids[sid].append(
            norm_id(row.get("text_version_id"))
        )

# --------------------------------------------------
# 6. Normalization indexing
# --------------------------------------------------

normalization_by_source = defaultdict(list)

for row in iter_jsonl(files["normalization_results"]):
    sid = norm_id(row.get("source_occurrence_id"))

    if sid in target_ids:
        normalization_by_source[sid].append(row)

# --------------------------------------------------
# 7. Candidate membership indexing
# --------------------------------------------------

membership_by_source = defaultdict(list)
all_membership_source_ids = set()
membership_total = 0

for row in iter_jsonl(files["candidate_memberships"]):
    membership_total += 1

    sid = norm_id(row.get("source_occurrence_id"))

    if sid:
        all_membership_source_ids.add(sid)

    if sid in target_ids:
        membership_by_source[sid].append(row)

missing_membership_ids = (
    all_occurrence_ids - all_membership_source_ids
)

orphan_membership_ids = (
    all_membership_source_ids - all_occurrence_ids
)

print("\n[4] MEMBERSHIP GLOBAL RECONCILIATION")
print("Membership rows:", membership_total)
print("Unique membership source IDs:", len(all_membership_source_ids))
print("Missing membership IDs:", len(missing_membership_ids))
print("Missing target IDs:",
      len(missing_membership_ids & target_ids))
print("Orphan membership IDs:", len(orphan_membership_ids))
print("Missing set exactly equals target set:",
      missing_membership_ids == target_ids)

# --------------------------------------------------
# 8. Work candidate indexing
# --------------------------------------------------

candidate_index = defaultdict(list)
candidate_reverse_occurrence = defaultdict(set)
candidate_reverse_record = defaultdict(set)

candidate_total = 0
array_formats = Counter()

for row in iter_jsonl(files["work_candidates"]):
    candidate_total += 1

    cid = candidate_id_of(row)

    if not cid:
        continue

    candidate_index[cid].append(row)

    for field, target, index in (
        ("source_occurrence_ids",
         target_ids,
         candidate_reverse_occurrence),
        ("source_record_ids",
         target_record_ids,
         candidate_reverse_record)
    ):
        value = row.get(field)

        if isinstance(value, str):
            array_formats[field + "_string"] += 1
        elif isinstance(value, list):
            array_formats[field + "_array"] += 1
        elif value is None:
            array_formats[field + "_null"] += 1
        else:
            array_formats[field + "_other"] += 1

        for item in parse_ids(value):
            if item in target:
                index[item].add(cid)

print("\n[5] WORK CANDIDATES")
print("Total rows:", candidate_total)
print("Unique candidate IDs:", len(candidate_index))
print("Duplicate candidate ID rows:",
      sum(max(0, len(v)-1) for v in candidate_index.values()))
print("Array field formats:", dict(array_formats))

# --------------------------------------------------
# 9. Target-level mapping analysis
# --------------------------------------------------

results = []
proposals = []
status_counts = Counter()

for sid in sorted(target_ids):

    occ = occurrences.get(sid, {})
    rid = norm_id(occ.get("source_record_id"))
    recs = source_records.get(rid, [])
    rec = recs[0] if recs else {}

    direct_cid = norm_id(occ.get("candidate_work_id"))

    member_rows = membership_by_source.get(sid, [])

    member_cids = {
        candidate_id_of(r)
        for r in member_rows
        if candidate_id_of(r)
    }

    evidence = defaultdict(set)

    if direct_cid:
        evidence[direct_cid].add(
            "SOURCE_OCCURRENCES.candidate_work_id"
        )

    for cid in member_cids:
        evidence[cid].add(
            "CANDIDATE_MEMBERSHIPS.candidate_work_id"
        )

    for cid in candidate_reverse_occurrence.get(sid, set()):
        evidence[cid].add(
            "WORK_CANDIDATES.source_occurrence_ids"
        )

    if rid:
        for cid in candidate_reverse_record.get(rid, set()):
            evidence[cid].add(
                "WORK_CANDIDATES.source_record_ids"
            )

    candidate_ids = sorted(evidence.keys())

    candidate_summaries = []

    for cid in candidate_ids:

        candidate_rows = candidate_index.get(cid, [])
        candidate = candidate_rows[0] if candidate_rows else {}

        candidate_summaries.append({
            "candidate_work_id": cid,
            "candidate_record_count": len(candidate_rows),
            "candidate_found": bool(candidate_rows),
            "evidence": sorted(evidence[cid]),
            "reverse_occurrence_match":
                cid in candidate_reverse_occurrence.get(sid, set()),
            "reverse_record_match":
                bool(rid and
                     cid in candidate_reverse_record.get(rid, set())),
            "candidate_status": candidate.get("candidate_status"),
            "candidate_basis": candidate.get("candidate_basis"),
            "historical_identity_confirmed":
                candidate.get("historical_identity_confirmed"),
            "conflict_flags": candidate.get("conflict_flags"),
            "review": candidate.get("review")
        })

    versions = version_counts[sid]
    verbatim = verbatim_counts[sid]
    norms = normalization_by_source.get(sid, [])

    unique_candidate = len(candidate_ids) == 1
    unique_cid = candidate_ids[0] if unique_candidate else None

    unique_candidate_rows = (
        candidate_index.get(unique_cid, [])
        if unique_cid else []
    )

    backref_confirmed = bool(
        unique_candidate and (
            unique_cid in candidate_reverse_occurrence.get(sid, set())
            or (
                rid and
                unique_cid in candidate_reverse_record.get(rid, set())
            )
        )
    )

    if not occ:
        status = "SOURCE_OCCURRENCE_MISSING"

    elif not rec:
        status = "SOURCE_RECORD_MISSING"

    elif not verbatim:
        status = "SOURCE_VERBATIM_MISSING"

    elif not norms:
        status = "NORMALIZATION_RESULT_MISSING"

    elif len(candidate_ids) > 1:
        status = "AMBIGUOUS_CANDIDATE_MAPPING"

    elif member_rows and not member_cids:
        status = "MEMBERSHIP_WITHOUT_CANDIDATE_ID"

    elif member_rows:
        if unique_candidate and len(unique_candidate_rows) == 1:
            status = "MEMBERSHIP_PRESENT_REVIEW_REQUIRED"
        else:
            status = "MEMBERSHIP_CANDIDATE_UNRESOLVED"

    elif not candidate_ids:
        status = "CANDIDATE_MAPPING_UNRESOLVED"

    elif not unique_candidate_rows:
        status = "CANDIDATE_ID_NOT_FOUND"

    elif len(unique_candidate_rows) > 1:
        status = "DUPLICATE_CANDIDATE_ID_RECORDS"

    elif backref_confirmed:
        status = "UNIQUE_BIDIRECTIONAL_MAPPING_REVIEW"

    else:
        status = "UNIQUE_FORWARD_ONLY_MAPPING_REVIEW"

    status_counts[status] += 1

    row = {
        "source_occurrence_id": sid,
        "source_record_id": rid,
        "source_dataset_id": rec.get("source_dataset_id"),
        "source_integrity_status": rec.get("integrity_status"),
        "source_occurrence_found": bool(occ),
        "source_record_found": bool(rec),
        "source_candidate_work_id": direct_cid,
        "text_version_count": versions,
        "source_verbatim_count": verbatim,
        "source_verbatim_version_ids":
            verbatim_version_ids.get(sid, []),
        "normalization_result_count": len(norms),
        "normalization_result_ids": [
            x.get("normalization_result_id") for x in norms
        ],
        "membership_count": len(member_rows),
        "membership_candidate_ids": sorted(member_cids),
        "candidate_ids": candidate_ids,
        "candidate_summaries": candidate_summaries,
        "candidate_mapping_bidirectional": backref_confirmed,
        "status": status
    }

    results.append(row)

    # Proposal only. Never create or apply membership automatically.
    if (
        not member_rows
        and unique_candidate
        and len(unique_candidate_rows) == 1
        and occ
        and rec
        and verbatim > 0
        and norms
    ):
        proposals.append({
            "source_occurrence_id": sid,
            "source_record_id": rid,
            "proposed_candidate_work_id": unique_cid,
            "match_basis": sorted(evidence[unique_cid]),
            "bidirectional_reference_confirmed": backref_confirmed,
            "candidate_status":
                unique_candidate_rows[0].get("candidate_status"),
            "candidate_basis":
                unique_candidate_rows[0].get("candidate_basis"),
            "historical_identity_confirmed":
                unique_candidate_rows[0].get(
                    "historical_identity_confirmed"
                ),
            "conflict_flags":
                unique_candidate_rows[0].get("conflict_flags"),
            "status": "REVIEW_REQUIRED_NOT_APPLIED"
        })

# --------------------------------------------------
# 10. Schema and quality checks
# --------------------------------------------------

membership_schema = schema_info("candidate_memberships")
normalization_schema = schema_info("normalization_results")

coverage = {
    "target_count": len(target_ids),
    "source_occurrences_found": sum(
        bool(x["source_occurrence_found"]) for x in results
    ),
    "source_records_found": sum(
        bool(x["source_record_found"]) for x in results
    ),
    "source_verbatim_found": sum(
        x["source_verbatim_count"] > 0 for x in results
    ),
    "normalization_found": sum(
        x["normalization_result_count"] > 0 for x in results
    ),
    "membership_existing": sum(
        x["membership_count"] > 0 for x in results
    ),
    "candidate_mapping_resolved": sum(
        len(x["candidate_ids"]) == 1 for x in results
    ),
    "candidate_mapping_bidirectional": sum(
        x["candidate_mapping_bidirectional"] for x in results
    ),
    "candidate_mapping_proposals": len(proposals)
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

json_path = REPORT / f"m3_3_1_candidate_gap_v2_{stamp}.json"
csv_path = REPORT / f"m3_3_1_candidate_gap_v2_{stamp}.csv"
md_path = REPORT / f"m3_3_1_candidate_gap_v2_{stamp}.md"
proposal_path = REPORT / f"m3_3_1_candidate_mapping_proposals_v2_{stamp}.jsonl"

summary = {
    "report_type": "M3.3.1 Candidate Gap Analysis V2",
    "generated_at": datetime.now().astimezone().isoformat(),
    "target_count": len(target_ids),
    "input_files": {
        name: {
            "path": str(path.relative_to(ROOT)),
            "total_records": (
                occurrence_total if name == "source_occurrences"
                else source_record_total if name == "source_records"
                else candidate_total if name == "work_candidates"
                else membership_total if name == "candidate_memberships"
                else None
            )
        }
        for name, path in files.items()
    },
    "global_membership_reconciliation": {
        "unique_source_occurrences": len(all_occurrence_ids),
        "unique_membership_source_ids": len(all_membership_source_ids),
        "missing_membership_count": len(missing_membership_ids),
        "missing_membership_target_count":
            len(missing_membership_ids & target_ids),
        "orphan_membership_count": len(orphan_membership_ids),
        "missing_set_exactly_equals_target":
            missing_membership_ids == target_ids
    },
    "coverage": coverage,
    "status_distribution": dict(status_counts),
    "array_field_formats": dict(array_formats),
    "schemas": {
        "candidate_memberships": membership_schema,
        "normalization_results": normalization_schema
    },
    "candidate_id_field": "candidate_work_id",
    "proposals_not_applied": True,
    "original_data_modified": False,
    "records": results
}

json_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

columns = [
    "source_occurrence_id",
    "source_record_id",
    "source_dataset_id",
    "source_integrity_status",
    "source_candidate_work_id",
    "text_version_count",
    "source_verbatim_count",
    "normalization_result_count",
    "membership_count",
    "membership_candidate_ids",
    "candidate_ids",
    "candidate_summaries",
    "candidate_mapping_bidirectional",
    "status"
]

with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

    for row in results:
        out = row.copy()

        for key in (
            "membership_candidate_ids",
            "candidate_ids",
            "candidate_summaries"
        ):
            out[key] = json.dumps(
                out[key], ensure_ascii=False
            )

        writer.writerow({k: out.get(k) for k in columns})

with proposal_path.open("w", encoding="utf-8") as f:
    for row in proposals:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

md = [
    "# M3.3.1 Candidate Gap Analysis V2",
    "",
    f"Generated: {summary['generated_at']}",
    "",
    "## 1. Coverage",
    ""
]

for key, value in coverage.items():
    md.append(f"- {key}: {value}")

md += [
    "",
    "## 2. Global Membership Reconciliation",
    "",
    json.dumps(
        summary["global_membership_reconciliation"],
        ensure_ascii=False,
        indent=2
    ),
    "",
    "## 3. Status Distribution",
    ""
]

for key, value in status_counts.most_common():
    md.append(f"- {key}: {value}")

md += [
    "",
    "## 4. Decision Policy",
    "",
    "- No automatic candidate membership creation.",
    "- No automatic work merging.",
    "- Candidate IDs are mapping evidence, not historical identity confirmation.",
    "- All mapping proposals require independent review.",
    "- Original V1.0 and V1.1 data remain unchanged.",
    ""
]

md_path.write_text("\n".join(md), encoding="utf-8")

# --------------------------------------------------
# 11. Final output
# --------------------------------------------------

print("\n" + "=" * 76)
print("M3.3.1 CANDIDATE GAP ANALYSIS V2 COMPLETED")
print("=" * 76)

print("\nCOVERAGE")
for key, value in coverage.items():
    print(f"{key}: {value}")

print("\nGLOBAL MEMBERSHIP RECONCILIATION")
print(json.dumps(
    summary["global_membership_reconciliation"],
    ensure_ascii=False,
    indent=2
))

print("\nSTATUS DISTRIBUTION")
for key, value in status_counts.most_common():
    print(f"{key}: {value}")

print("\nOUTPUT FILES")
print("JSON:", json_path)
print("CSV:", csv_path)
print("Markdown:", md_path)
print("Proposals:", proposal_path)

print("\nORIGINAL DATA MODIFIED: NO")
print("AUTOMATIC MEMBERSHIP CREATION: NO")
print("AUTOMATIC WORK MERGING: NO")
print("=" * 76)
