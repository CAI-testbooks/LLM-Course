import json, csv
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

ROOT = Path.cwd()
V1 = ROOT / "data/processed/v1"
V11 = ROOT / "data/processed/v1_1"
REPORT = V11 / "reports"
SCHEMA = ROOT / "schemas/v1.1_v0.2/candidate_memberships.schema.json"

REPORT.mkdir(parents=True, exist_ok=True)

def find_file(base, name):
    # Priority 1: canonical file at the specified data root.
    preferred = base / name
    if preferred.is_file():
        return preferred

    # Priority 2: unique active file, excluding historical copies.
    excluded = {
        "evidence_review_round1",
        "reports",
        "archive",
        "archives",
        "backup",
        "backups",
        "audit",
        "audits"
    }

    matches = [
        item for item in base.rglob(name)
        if not any(
            part.lower() in excluded
            for part in item.relative_to(base).parts[:-1]
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Cannot resolve canonical {name}. "
            f"Active matches: {matches[:10]}"
        )

    return matches[0]

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def stream_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception as e:
                    raise RuntimeError(f"{path}:{line_no}: {e}")

def author_of(record):
    for container in (
        record.get("extracted_fields") or {},
        record.get("source_payload") or {}
    ):
        for key in (
            "author_name_as_recorded", "author",
            "author_name", "author_name_recorded"
        ):
            value = container.get(key)
            if isinstance(value, dict):
                value = value.get("recorded") or value.get("canonical")
            if value:
                return str(value)
    return ""

def title_of(occ, record):
    if occ.get("title_as_recorded"):
        return str(occ["title_as_recorded"])

    for container in (
        record.get("extracted_fields") or {},
        record.get("source_payload") or {}
    ):
        for key in ("title", "title_as_recorded", "work_title"):
            if container.get(key):
                return str(container[key])
    return ""

def pick_key(row, choices):
    return next((k for k in choices if k in row), None)

print("=" * 72)
print("M3.3.1 SOURCE-TO-CANDIDATE GAP ANALYSIS")
print("=" * 72)

# --------------------------------------------------
# 1. Load target IDs from the completed M3.3.0.4 audit
# --------------------------------------------------

audit_path = find_file(
    REPORT,
    sorted(
        REPORT.glob("m3_3_0_4_coverage_reconciliation_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )[0].name
)

audit = read_json(audit_path)

target_ids = set()
for item in audit.get("processed_table_hits", {}).values():
    target_ids.update(item.get("fields", {}).keys())

if len(target_ids) != 180:
    raise RuntimeError(
        f"Expected 180 target IDs, found {len(target_ids)}"
    )

print("\n[1] TARGET RECORDS:", len(target_ids))

# --------------------------------------------------
# 2. Discover all data files
# --------------------------------------------------

paths = {
    name: find_file(V1, name)
    for name in (
        "source_occurrences.jsonl",
        "source_records.jsonl",
        "text_versions.jsonl",
        "work_candidates.jsonl"
    )
}


# M3_3_1_PATH_KEY_COMPATIBILITY
_required_path_keys = ('candidate_memberships', 'normalization_results', 'source_occurrences', 'source_records', 'text_versions', 'work_candidates')

_added_path_aliases = []

for _key in _required_path_keys:
    _filename = _key + ".jsonl"

    if _key not in paths and _filename in paths:
        paths[_key] = paths[_filename]
        _added_path_aliases.append((_key, _filename))

_unresolved_path_keys = [
    _key for _key in _required_path_keys
    if _key not in paths
]

if _unresolved_path_keys:
    raise RuntimeError(
        "Unresolved paths dictionary keys: "
        + repr(_unresolved_path_keys)
    )

print("Path key compatibility: PASS")
print("Aliases added:", _added_path_aliases)

paths["candidate_memberships"] = find_file(
    V11, "candidate_memberships.jsonl"
)
paths["normalization_results"] = find_file(
    V11, "normalization_results.jsonl"
)

print("\n[2] INPUT FILES")
for name, path in paths.items():
    print(name, "=>", path.relative_to(ROOT))

# --------------------------------------------------
# 3. Locate source occurrences
# --------------------------------------------------

occurrences = {}
for row in stream_jsonl(paths["source_occurrences"]):
    sid = row.get("source_occurrence_id")
    if sid in target_ids:
        occurrences[sid] = row

record_ids = {
    row.get("source_record_id")
    for row in occurrences.values()
    if row.get("source_record_id")
}

# --------------------------------------------------
# 4. Locate source records
# --------------------------------------------------

source_records = {}
for row in stream_jsonl(paths["source_records"]):
    rid = row.get("source_record_id")
    if rid in record_ids:
        source_records[rid] = row

# --------------------------------------------------
# 5. Locate source-verbatim text versions
# --------------------------------------------------

text_versions = defaultdict(list)

for row in stream_jsonl(paths["text_versions"]):
    sid = row.get("source_occurrence_id")
    if sid in target_ids:
        text_versions[sid].append(row)

# --------------------------------------------------
# 6. Inspect existing membership structure
# --------------------------------------------------

membership_sample = None
membership_count = 0
membership_ids = set()
membership_duplicates = 0

for row in stream_jsonl(paths["candidate_memberships"]):
    membership_count += 1
    if membership_sample is None:
        membership_sample = row

    sid = row.get("source_occurrence_id")
    if sid:
        if sid in membership_ids:
            membership_duplicates += 1
        membership_ids.add(sid)

membership_source_key = pick_key(
    membership_sample or {},
    ["source_occurrence_id"]
)

membership_candidate_key = pick_key(
    membership_sample or {},
    ["work_candidate_id", "candidate_id"]
)

target_memberships = target_ids & membership_ids

# --------------------------------------------------
# 7. Inspect and index work candidates
# --------------------------------------------------

candidate_sample = None
candidate_count = 0
candidate_id_key = None

by_record = defaultdict(list)
by_occurrence = defaultdict(list)

for row in stream_jsonl(paths["work_candidates"]):
    candidate_count += 1

    if candidate_sample is None:
        candidate_sample = row
        candidate_id_key = pick_key(
            row,
            ["work_candidate_id", "candidate_id", "id"]
        )

    cid = row.get(candidate_id_key) if candidate_id_key else None

    if not cid:
        continue

    sid = row.get("source_occurrence_id")
    rid = row.get("source_record_id")

    if sid in target_ids:
        by_occurrence[sid].append(row)

    if rid in record_ids:
        by_record[rid].append(row)

# --------------------------------------------------
# 8. Build target-level mapping analysis
# --------------------------------------------------

results = []
proposal_rows = []
status_counts = Counter()

for sid in sorted(target_ids):
    occ = occurrences.get(sid, {})
    rid = occ.get("source_record_id")
    rec = source_records.get(rid, {})

    versions = text_versions.get(sid, [])
    verbatim = [
        x for x in versions
        if x.get("version_kind") == "source_verbatim"
    ]

    direct = by_occurrence.get(sid, [])
    record_matches = by_record.get(rid, []) if rid else []

    matches = {}
    for candidate in direct + record_matches:
        cid = candidate.get(candidate_id_key) if candidate_id_key else None
        if cid:
            matches[str(cid)] = candidate

    match_list = list(matches.values())

    if sid in target_memberships:
        status = "MEMBERSHIP_ALREADY_EXISTS"
    elif not occ:
        status = "SOURCE_OCCURRENCE_MISSING"
    elif not rec:
        status = "SOURCE_RECORD_MISSING"
    elif not verbatim:
        status = "SOURCE_VERBATIM_MISSING"
    elif len(match_list) > 1:
        status = "AMBIGUOUS_CANDIDATE_MAPPING"
    elif len(match_list) == 1:
        status = "UNIQUE_CANDIDATE_MAPPING_REVIEW"
    else:
        status = "CANDIDATE_GENERATION_REQUIRED"

    status_counts[status] += 1

    candidate_summaries = []

    for candidate in match_list:
        cid = candidate.get(candidate_id_key)
        candidate_summaries.append({
            "candidate_id": cid,
            "title": (
                candidate.get("title")
                or candidate.get("candidate_title")
                or candidate.get("title_as_recorded")
            ),
            "author": (
                candidate.get("author")
                or candidate.get("candidate_author")
            ),
            "match_basis": (
                "SOURCE_OCCURRENCE_ID"
                if candidate in direct
                else "SOURCE_RECORD_ID"
            )
        })

    if status == "UNIQUE_CANDIDATE_MAPPING_REVIEW":
        candidate = match_list[0]
        cid = candidate.get(candidate_id_key)

        proposal_rows.append({
            "source_occurrence_id": sid,
            "source_record_id": rid,
            "proposed_candidate_id": cid,
            "match_basis": candidate_summaries[0]["match_basis"],
            "status": "REVIEW_REQUIRED_NOT_APPLIED"
        })

    row = {
        "source_occurrence_id": sid,
        "source_record_id": rid,
        "source_dataset_id": rec.get("source_dataset_id"),
        "title": title_of(occ, rec),
        "author_as_recorded": author_of(rec),
        "source_occurrence_found": bool(occ),
        "source_record_found": bool(rec),
        "source_verbatim_version_count": len(verbatim),
        "all_text_version_count": len(versions),
        "existing_membership": sid in target_memberships,
        "candidate_match_count": len(match_list),
        "candidate_matches": candidate_summaries,
        "text_preview": (
            str(verbatim[0].get("text_content", ""))[:300]
            if verbatim else ""
        ),
        "status": status
    }

    results.append(row)

# --------------------------------------------------
# 9. Schema inspection
# --------------------------------------------------

schema_info = {"available": SCHEMA.exists()}

if SCHEMA.exists():
    schema = read_json(SCHEMA)
    schema_info.update({
        "required": schema.get("required", []),
        "properties": list(
            (schema.get("properties") or {}).keys()
        ),
        "additionalProperties": schema.get(
            "additionalProperties"
        )
    })

# --------------------------------------------------
# 10. Final report
# --------------------------------------------------

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

json_path = REPORT / f"m3_3_1_candidate_gap_{stamp}.json"
csv_path = REPORT / f"m3_3_1_candidate_gap_{stamp}.csv"
md_path = REPORT / f"m3_3_1_candidate_gap_{stamp}.md"
proposal_path = REPORT / f"m3_3_1_candidate_mapping_proposals_{stamp}.jsonl"

summary = {
    "report_type": "M3.3.1 Source-to-Candidate Gap Analysis",
    "generated_at": datetime.now().astimezone().isoformat(),
    "target_count": len(target_ids),
    "source_occurrences_found": len(occurrences),
    "source_records_found": len(source_records),
    "source_verbatim_versions_found": sum(
        bool([
            x for x in text_versions.get(sid, [])
            if x.get("version_kind") == "source_verbatim"
        ])
        for sid in target_ids
    ),
    "existing_membership_count": membership_count,
    "existing_membership_target_hits": len(target_memberships),
    "membership_duplicates": membership_duplicates,
    "work_candidate_count": candidate_count,
    "candidate_id_key": candidate_id_key,
    "membership_source_key": membership_source_key,
    "membership_candidate_key": membership_candidate_key,
    "status_distribution": dict(status_counts),
    "unique_mapping_proposals": len(proposal_rows),
    "schema": schema_info,
    "automatic_membership_creation": False,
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
    "title",
    "author_as_recorded",
    "source_occurrence_found",
    "source_record_found",
    "source_verbatim_version_count",
    "existing_membership",
    "candidate_match_count",
    "candidate_matches",
    "status"
]

with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

    for row in results:
        out = row.copy()
        out["candidate_matches"] = json.dumps(
            out["candidate_matches"], ensure_ascii=False
        )
        writer.writerow({k: out.get(k) for k in columns})

with proposal_path.open("w", encoding="utf-8") as f:
    for row in proposal_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

md = [
    "# M3.3.1 Candidate Membership Gap Analysis",
    "",
    f"Generated: {summary['generated_at']}",
    "",
    "## Summary",
    ""
]

for key, value in summary.items():
    if key not in ("records", "schema"):
        md.append(f"- {key}: {value}")

md += ["", "## Status Distribution", ""]

for key, value in status_counts.most_common():
    md.append(f"- {key}: {value}")

md += [
    "",
    "## Candidate Membership Schema",
    "",
    json.dumps(schema_info, ensure_ascii=False, indent=2),
    "",
    "## Decision Policy",
    "",
    "- No automatic candidate membership creation.",
    "- No automatic work merging.",
    "- Unique mappings are proposals only.",
    "- Original V1.0 and V1.1 data preserved."
]

md_path.write_text("\n".join(md), encoding="utf-8")

print("\n" + "=" * 72)
print("M3.3.1 COMPLETED")
print("=" * 72)

print("\nSOURCE COVERAGE")
print("Target:", len(target_ids))
print("Occurrences:", len(occurrences))
print("Source records:", len(source_records))
print("Source-verbatim coverage:", summary["source_verbatim_versions_found"])

print("\nEXISTING DATA")
print("Candidate memberships:", membership_count)
print("Work candidates:", candidate_count)
print("Existing target memberships:", len(target_memberships))

print("\nCANDIDATE MAPPING RESULTS")
for key, value in status_counts.most_common():
    print(f"{key}: {value}")

print("\nUnique mapping proposals:", len(proposal_rows))

print("\nSCHEMA")
print("Required:", schema_info.get("required"))
print("Properties:", schema_info.get("properties"))

print("\nOUTPUT FILES")
print("JSON:", json_path)
print("CSV:", csv_path)
print("Markdown:", md_path)
print("Proposals:", proposal_path)

print("\nORIGINAL DATA MODIFIED: NO")
print("AUTOMATIC MEMBERSHIP CREATION: NO")
print("=" * 72)
