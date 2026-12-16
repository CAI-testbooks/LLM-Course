import json
import csv
import hashlib
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

ROOT = Path.cwd()
V1 = ROOT / "data/processed/v1"
V11 = ROOT / "data/processed/v1_1"
REPORT = V11 / "reports"

def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception as e:
                    raise RuntimeError(f"{path}:{n}: {e}")

def clean(value):
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    value = unicodedata.normalize("NFC", value)
    value = "".join(value.split())
    return value if value else None

def walk(obj, prefix="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, prefix + "." + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, prefix + f"[{i}]")
    else:
        yield prefix, obj

def key_values(row, predicate):
    result = []
    for k, v in row.items():
        if predicate(k.lower()):
            if isinstance(v, list):
                result.extend(str(x) for x in v if x is not None)
            elif isinstance(v, str) and v.strip():
                result.append(v)
    return result

def candidate_id(row, id_fields):
    for key in (
        "candidate_work_id",
        "work_candidate_id",
        "candidate_id",
        "id",
        "work_id"
    ):
        if key in row and row[key] is not None:
            return str(row[key])
    for key in id_fields:
        if row.get(key) is not None:
            return str(row[key])
    return None

print("=" * 76)
print("M3.3.2 ROOT CAUSE ANALYSIS")
print("=" * 76)

# ------------------------------------------------
# 1. Load target set
# ------------------------------------------------

audits = sorted(
    REPORT.glob("m3_3_0_4_coverage_reconciliation_*.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not audits:
    raise RuntimeError("M3.3.0.4 audit report missing.")

audit_path = audits[0]
audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))

targets = set()

for item in (audit.get("processed_table_hits") or {}).values():
    targets.update(
        str(x) for x in (item.get("fields") or {}).keys()
    )

if len(targets) != 180:
    raise RuntimeError(f"Target count error: {len(targets)}")

print("\n[1] TARGET SET:", len(targets))

# ------------------------------------------------
# 2. Load source occurrences and records
# ------------------------------------------------

paths = {
    "occurrences": V1 / "source_occurrences.jsonl",
    "records": V1 / "source_records.jsonl",
    "versions": V1 / "text_versions.jsonl",
    "candidates": V1 / "work_candidates.jsonl",
    "memberships": V11 / "candidates/candidate_memberships.jsonl",
    "normalization": V11 / "normalization/normalization_results.jsonl"
}

for name, path in paths.items():
    if not path.is_file():
        raise RuntimeError(f"Missing input: {path}")

occurrences = {}
record_ids = set()

for row in read_jsonl(paths["occurrences"]):
    sid = str(row.get("source_occurrence_id") or "")
    if sid in targets:
        occurrences[sid] = row
        if row.get("source_record_id"):
            record_ids.add(str(row["source_record_id"]))

records = {}

for row in read_jsonl(paths["records"]):
    rid = str(row.get("source_record_id") or "")
    if rid in record_ids:
        records.setdefault(rid, []).append(row)

print("[2] SOURCE")
print("Occurrences:", len(occurrences))
print("Source record IDs:", len(record_ids))
print("Source records:", sum(map(len, records.values())))

# ------------------------------------------------
# 3. Versions and normalization
# ------------------------------------------------

versions = defaultdict(list)
normalizations = defaultdict(list)

for row in read_jsonl(paths["versions"]):
    sid = str(row.get("source_occurrence_id") or "")
    if sid in targets:
        versions[sid].append(row)

for row in read_jsonl(paths["normalization"]):
    sid = str(row.get("source_occurrence_id") or "")
    if sid in targets:
        normalizations[sid].append(row)

# ------------------------------------------------
# 4. Existing memberships
# ------------------------------------------------

memberships = defaultdict(list)
membership_ids = set()

for row in read_jsonl(paths["memberships"]):
    sid = str(row.get("source_occurrence_id") or "")
    if sid:
        membership_ids.add(sid)
    if sid in targets:
        memberships[sid].append(row)

print("\n[3] EXISTING MEMBERSHIPS")
print("Target memberships:", sum(map(len, memberships.values())))
print("Missing target memberships:", len(targets - membership_ids))

# ------------------------------------------------
# 5. Candidate field discovery and indexing
# ------------------------------------------------

candidate_rows = []
candidate_fields = set()
candidate_id_fields = set()
title_fields = set()
author_fields = set()
text_fields = set()

for i, row in enumerate(read_jsonl(paths["candidates"]), 1):

    candidate_rows.append(row)
    candidate_fields.update(row.keys())

    for k in row:
        lk = k.lower()

        if (
            ("candidate" in lk or "work" in lk)
            and "id" in lk
        ):
            candidate_id_fields.add(k)

        if "title" in lk:
            title_fields.add(k)

        if "author" in lk or "poet" in lk:
            author_fields.add(k)

        if any(x in lk for x in ("text", "content", "poem", "verse")):
            text_fields.add(k)

candidate_id_fields.update(
    k for k in ("id", "candidate_work_id",
                "work_candidate_id", "candidate_id", "work_id")
    if k in candidate_fields
)

candidate_index = defaultdict(list)
title_index = defaultdict(list)
text_index = defaultdict(list)

reverse_occurrence = defaultdict(list)
reverse_record = defaultdict(list)

for i, row in enumerate(candidate_rows, 1):

    cid = candidate_id(row, candidate_id_fields)
    row_ref = cid or f"ROW#{i}"

    if cid:
        candidate_index[cid].append(row_ref)

    for field in title_fields:
        value = clean(row.get(field))
        if value:
            title_index[value].append(row_ref)

    for field in text_fields:
        value = clean(row.get(field))
        if value:
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
            text_index[digest].append(row_ref)

    # Search all nested fields for exact source ID references.
    for location, value in walk(row):
        if not isinstance(value, (str, int)):
            continue

        value = str(value)

        if value in targets:
            reverse_occurrence[value].append({
                "candidate_ref": row_ref,
                "location": location
            })

        if value in record_ids:
            reverse_record[value].append({
                "candidate_ref": row_ref,
                "location": location
            })

print("\n[4] CANDIDATE STRUCTURE")
print("Candidate rows:", len(candidate_rows))
print("Candidate ID fields:", sorted(candidate_id_fields))
print("Title fields:", sorted(title_fields))
print("Author fields:", sorted(author_fields))
print("Text fields:", sorted(text_fields))
print("Unique candidate IDs:", len(candidate_index))
print("Duplicate candidate ID groups:",
      sum(1 for v in candidate_index.values() if len(v) > 1))

# ------------------------------------------------
# 6. Build target evidence
# ------------------------------------------------

results = []
status_counts = Counter()

for sid in sorted(targets):

    occ = occurrences.get(sid, {})
    rid = str(occ.get("source_record_id") or "")
    rec_list = records.get(rid, [])
    rec = rec_list[0] if rec_list else {}

    source_rows = [occ, rec]

    for version in versions[sid]:
        if (
            version.get("version_kind") == "source_verbatim"
            or version.get("is_source_verbatim") is True
        ):
            source_rows.append(version)

    for norm in normalizations[sid]:
        source_rows.append(norm)

    direct_ids = set()

    for row in source_rows:
        values = key_values(
            row,
            lambda k: (
                ("candidate" in k or "work" in k)
                and "id" in k
            )
        )
        direct_ids.update(values)

    member_ids = set()

    for row in memberships[sid]:
        cid = candidate_id(row, candidate_id_fields)
        if cid:
            member_ids.add(cid)

    reverse_ids = {
        x["candidate_ref"] for x in reverse_occurrence[sid]
    }

    reverse_ids.update(
        x["candidate_ref"]
        for x in reverse_record[rid]
    )

    source_titles = set()
    source_authors = set()
    source_texts = set()

    for row in source_rows:

        source_titles.update(
            x for x in (
                clean(v) for v in key_values(
                    row, lambda k: "title" in k
                )
            ) if x
        )

        source_authors.update(
            x for x in (
                clean(v) for v in key_values(
                    row,
                    lambda k: "author" in k or "poet" in k
                )
            ) if x
        )

        source_texts.update(
            x for x in (
                clean(v) for v in key_values(
                    row,
                    lambda k: any(
                        t in k for t in
                        ("text_content", "poem_text", "content")
                    )
                )
            ) if x
        )

    for version in versions[sid]:
        if (
            version.get("version_kind") == "source_verbatim"
            or version.get("is_source_verbatim") is True
        ):
            value = clean(version.get("text_content"))
            if value:
                source_texts.add(value)

    exact_title_refs = set()
    exact_text_refs = set()

    for title in source_titles:
        exact_title_refs.update(title_index.get(title, []))

    for value in source_texts:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        exact_text_refs.update(text_index.get(digest, []))

    # Exact author agreement is checked separately.
    exact_title_author_refs = set()

    for candidate in candidate_rows:
        cid = candidate_id(candidate, candidate_id_fields)
        ref = cid or f"ROW#{candidate_rows.index(candidate)+1}"

        candidate_titles = {
            clean(v) for v in key_values(
                candidate, lambda k: "title" in k
            ) if clean(v)
        }

        candidate_authors = {
            clean(v) for v in key_values(
                candidate,
                lambda k: "author" in k or "poet" in k
            ) if clean(v)
        }

        if (
            source_titles.intersection(candidate_titles)
            and source_authors.intersection(candidate_authors)
        ):
            exact_title_author_refs.add(ref)

    direct_refs = {
        x for x in direct_ids if x in candidate_index
    }

    evidence = {
        "direct_candidate_ids": sorted(direct_ids),
        "direct_ids_resolved": sorted(direct_refs),
        "membership_candidate_ids": sorted(member_ids),
        "reverse_source_references": sorted(reverse_ids),
        "exact_title_matches": sorted(exact_title_refs),
        "exact_title_author_matches": sorted(exact_title_author_refs),
        "exact_text_matches": sorted(exact_text_refs)
    }

    all_refs = set()
    for values in evidence.values():
        all_refs.update(values)

    if direct_refs:
        status = "DIRECT_CANDIDATE_ID_EVIDENCE"
    elif reverse_ids:
        status = "REVERSE_SOURCE_REFERENCE_EVIDENCE"
    elif exact_text_refs:
        status = "EXACT_TEXT_MATCH_REVIEW"
    elif exact_title_author_refs:
        status = "EXACT_TITLE_AUTHOR_MATCH_REVIEW"
    elif exact_title_refs:
        status = "EXACT_TITLE_MATCH_ONLY"
    else:
        status = "NO_CANDIDATE_EVIDENCE_FOUND"

    status_counts[status] += 1

    results.append({
        "source_occurrence_id": sid,
        "source_record_id": rid,
        "source_dataset_id": occ.get("source_dataset_id"),
        "title": occ.get("title_as_recorded"),
        "author": rec.get("source_payload", {}).get("author")
            if isinstance(rec.get("source_payload"), dict)
            else None,
        "occurrence_kind": occ.get("occurrence_kind"),
        "segmentation_status": occ.get("segmentation_status"),
        "version_count": len(versions[sid]),
        "normalization_count": len(normalizations[sid]),
        "membership_count": len(memberships[sid]),
        "candidate_evidence": evidence,
        "candidate_evidence_count": len(all_refs),
        "status": status
    })

# ------------------------------------------------
# 7. Summary and reports
# ------------------------------------------------

dataset_counts = Counter(
    str(x["source_dataset_id"])
    for x in results
)

summary = {
    "report_type": "M3.3.2 Root Cause Analysis",
    "generated_at": datetime.now().astimezone().isoformat(),
    "target_count": len(targets),
    "candidate_rows": len(candidate_rows),
    "candidate_id_fields": sorted(candidate_id_fields),
    "candidate_title_fields": sorted(title_fields),
    "candidate_author_fields": sorted(author_fields),
    "candidate_text_fields": sorted(text_fields),
    "source_dataset_distribution": dict(dataset_counts),
    "status_distribution": dict(status_counts),
    "reverse_occurrence_reference_count":
        sum(map(len, reverse_occurrence.values())),
    "reverse_record_reference_count":
        sum(map(len, reverse_record.values())),
    "candidate_duplicate_id_groups":
        sum(1 for v in candidate_index.values() if len(v) > 1),
    "original_data_modified": False,
    "automatic_membership_creation": False,
    "automatic_work_merging": False,
    "results": results
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

json_path = REPORT / f"m3_3_2_root_cause_{stamp}.json"
csv_path = REPORT / f"m3_3_2_root_cause_{stamp}.csv"
md_path = REPORT / f"m3_3_2_root_cause_{stamp}.md"

json_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

columns = [
    "source_occurrence_id",
    "source_record_id",
    "source_dataset_id",
    "title",
    "author",
    "occurrence_kind",
    "segmentation_status",
    "version_count",
    "normalization_count",
    "membership_count",
    "candidate_evidence",
    "candidate_evidence_count",
    "status"
]

with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

    for row in results:
        out = row.copy()
        out["candidate_evidence"] = json.dumps(
            out["candidate_evidence"], ensure_ascii=False
        )
        writer.writerow({k: out.get(k) for k in columns})

md = [
    "# M3.3.2 Root Cause Analysis",
    "",
    f"Generated: {summary['generated_at']}",
    "",
    f"Target records: {len(targets)}",
    f"Candidate records: {len(candidate_rows)}",
    "",
    "## Source dataset distribution",
    ""
]

for k, v in dataset_counts.most_common():
    md.append(f"- {k}: {v}")

md += ["", "## Evidence classification", ""]

for k, v in status_counts.most_common():
    md.append(f"- {k}: {v}")

md += [
    "",
    "## Decision restrictions",
    "",
    "- No automatic candidate membership creation.",
    "- No automatic work merging.",
    "- Exact title or text matches are evidence for human review, not proof of identity.",
    "- Original source files were not modified.",
    ""
]

md_path.write_text("\n".join(md), encoding="utf-8")

print("\n" + "=" * 76)
print("M3.3.2 ROOT CAUSE ANALYSIS COMPLETED")
print("=" * 76)
print("Targets:", len(targets))
print("Candidates:", len(candidate_rows))
print("Dataset distribution:", dict(dataset_counts))
print("Status distribution:", dict(status_counts))
print("Reverse occurrence references:",
      summary["reverse_occurrence_reference_count"])
print("Reverse record references:",
      summary["reverse_record_reference_count"])
print("\nJSON:", json_path)
print("CSV:", csv_path)
print("Markdown:", md_path)
print("\nORIGINAL DATA MODIFIED: NO")
print("AUTOMATIC MEMBERSHIP CREATION: NO")
print("AUTOMATIC WORK MERGING: NO")
print("=" * 76)
