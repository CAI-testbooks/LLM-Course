import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

ROOT = Path.cwd()
V1 = ROOT / "data/processed/v1"
V11 = ROOT / "data/processed/v1_1"
REPORT = V11 / "reports"
SCHEMA = ROOT / "schemas/v1.1_v0.2"

def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception as e:
                    raise RuntimeError(f"{path}:{n}: {e}")
    return rows

def short_record(row):
    result = {}
    for k, v in row.items():
        s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
        result[k] = s[:220] if len(s) > 220 else v
    return result

def schema_summary(name):
    p = SCHEMA / (name + ".schema.json")
    if not p.exists():
        return {"exists": False}
    s = json.loads(p.read_text(encoding="utf-8-sig"))
    return {
        "exists": True,
        "required": s.get("required", []),
        "properties": list((s.get("properties") or {}).keys()),
        "additionalProperties": s.get("additionalProperties")
    }

print("=" * 72)
print("M3.3.1 RELATIONSHIP PREFLIGHT")
print("=" * 72)

audit_files = sorted(
    REPORT.glob("m3_3_0_4_coverage_reconciliation_*.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not audit_files:
    raise RuntimeError("M3.3.0.4 audit report missing.")

audit_path = audit_files[0]
audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))

target_ids = set()
for item in audit.get("processed_table_hits", {}).values():
    target_ids.update(str(x) for x in
                      (item.get("fields") or {}).keys())

if len(target_ids) != 180:
    raise RuntimeError(
        f"Expected 180 target IDs, found {len(target_ids)}"
    )

print("\n[1] TARGET")
print("Audit:", audit_path.name)
print("Target IDs:", len(target_ids))
print("Sample:", sorted(target_ids)[:5])

files = {
    "source_occurrences": V1 / "source_occurrences.jsonl",
    "source_records": V1 / "source_records.jsonl",
    "text_versions": V1 / "text_versions.jsonl",
    "work_candidates": V1 / "work_candidates.jsonl",
    "candidate_memberships": V11 / "candidates/candidate_memberships.jsonl",
    "normalization_results": V11 / "normalization/normalization_results.jsonl"
}

data = {}

print("\n[2] FILES AND RECORD COUNTS")

for name, path in files.items():
    if not path.is_file():
        raise RuntimeError(f"Missing canonical file: {path}")

    rows = read_jsonl(path)
    data[name] = rows

    keys = sorted(set().union(*(r.keys() for r in rows))) if rows else []

    print(f"\n{name}")
    print("Path:", path.relative_to(ROOT))
    print("Rows:", len(rows))
    print("Fields:", keys)

    for row in rows[:2]:
        print("Sample:", json.dumps(
            short_record(row), ensure_ascii=False
        ))

print("\n[3] SCHEMA")

schemas = {
    "candidate_memberships": schema_summary("candidate_memberships"),
    "normalization_results": schema_summary("normalization_results"),
    "work_candidates": schema_summary("work_candidates")
}

print(json.dumps(schemas, ensure_ascii=False, indent=2))

print("\n[4] TARGET ID FIELD MATCHES")

id_fields = [
    "source_occurrence_id",
    "source_record_id",
    "work_candidate_id",
    "candidate_id",
    "normalization_result_id",
    "id"
]

field_stats = {}

for name, rows in data.items():
    field_stats[name] = {}

    for key in id_fields:
        values = [
            str(r[key]) for r in rows
            if r.get(key) is not None
        ]

        hits = set(values) & target_ids

        if values:
            field_stats[name][key] = {
                "nonempty": len(values),
                "unique": len(set(values)),
                "target_hits": len(hits),
                "duplicate_values": len(values) - len(set(values))
            }

    print(name, json.dumps(
        field_stats[name], ensure_ascii=False
    ))

print("\n[5] CANDIDATE MEMBERSHIP RELATIONSHIPS")

memberships = data["candidate_memberships"]

membership_rows = [
    r for r in memberships
    if str(r.get("source_occurrence_id", "")) in target_ids
]

membership_by_source = defaultdict(set)
membership_pairs = []

for r in membership_rows:
    sid = str(r.get("source_occurrence_id", ""))
    cid = r.get("work_candidate_id") or r.get("candidate_id")

    if cid is not None:
        membership_by_source[sid].add(str(cid))
        membership_pairs.append((sid, str(cid)))

pair_counts = Counter(membership_pairs)

print("Target membership rows:", len(membership_rows))
print("Target source occurrences:", len(membership_by_source))
print("Unique source-candidate pairs:", len(pair_counts))
print("Exact repeated pairs:", sum(v - 1 for v in pair_counts.values()))

print("Membership cardinality:")
print(json.dumps(
    Counter(len(v) for v in membership_by_source.values()),
    ensure_ascii=False
))

print("\n[6] CANDIDATE JOIN")

candidates = data["work_candidates"]

candidate_key = next(
    (k for k in ("work_candidate_id", "candidate_id", "id")
     if candidates and k in candidates[0]),
    None
)

candidate_index = {}

if candidate_key:
    candidate_index = {
        str(r[candidate_key]): r
        for r in candidates if r.get(candidate_key) is not None
    }

linked_ids = {
    cid
    for values in membership_by_source.values()
    for cid in values
}

print("Candidate ID field:", candidate_key)
print("Unique referenced candidate IDs:", len(linked_ids))
print("Candidate IDs resolved:", len(linked_ids & set(candidate_index)))
print("Candidate IDs unresolved:", len(linked_ids - set(candidate_index)))

print("\n[7] NORMALIZATION CROSS-CHECK")

norm = data["normalization_results"]

for key in id_fields:
    values = {
        str(r[key]) for r in norm
        if r.get(key) is not None
    }
    if values:
        print(key, "unique:", len(values),
              "target intersection:", len(values & target_ids))

print("\n[8] SAMPLE TARGET RELATIONSHIPS")

for sid in sorted(target_ids)[:8]:
    print(json.dumps({
        "source_occurrence_id": sid,
        "candidate_ids": sorted(membership_by_source.get(sid, set()))
    }, ensure_ascii=False))

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = {
    "report_type": "M3.3.1 Relationship Preflight",
    "generated_at": datetime.now().astimezone().isoformat(),
    "target_count": len(target_ids),
    "input_files": {
        k: {
            "path": str(v.relative_to(ROOT)),
            "records": len(data[k])
        } for k, v in files.items()
    },
    "field_matches": field_stats,
    "schemas": schemas,
    "membership": {
        "target_membership_rows": len(membership_rows),
        "target_source_count": len(membership_by_source),
        "unique_source_candidate_pairs": len(pair_counts),
        "exact_repeated_pairs": sum(v-1 for v in pair_counts.values()),
        "cardinality": dict(Counter(
            len(v) for v in membership_by_source.values()
        ))
    },
    "candidate_join": {
        "candidate_id_key": candidate_key,
        "referenced_candidate_ids": len(linked_ids),
        "resolved": len(linked_ids & set(candidate_index)),
        "unresolved": len(linked_ids - set(candidate_index))
    },
    "automatic_changes": False
}

out = REPORT / f"m3_3_1_relationship_preflight_{stamp}.json"
out.write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 72)
print("PREFLIGHT COMPLETED")
print("JSON:", out)
print("SOURCE DATA MODIFIED: NO")
print("AUTOMATIC DECISIONS: NONE")
print("=" * 72)
