import json
import re
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path.cwd()
BASE = ROOT / "data/processed"
V1 = BASE / "v1"
V11 = BASE / "v1_1"

def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                yield json.loads(line)

def author_of(rec):
    ex = rec.get("extracted_fields", {})
    a = ex.get("author_name_as_recorded")
    if not a:
        a = (rec.get("source_payload") or {}).get("author")
    if isinstance(a, dict):
        return a.get("recorded") or a.get("canonical") or ""
    return str(a or "")

def excerpt(rec):
    ex = rec.get("extracted_fields", {})
    segs = ex.get("text_segments_as_recorded")
    if isinstance(segs, list):
        return "\n".join(str(x) for x in segs if x is not None)
    payload = rec.get("source_payload") or {}
    value = payload.get(ex.get("content_field_name"))
    if isinstance(value, list):
        return "\n".join(str(x) for x in value)
    return str(value or "")

def percentile(values, p):
    if not values:
        return 0
    a = sorted(values)
    return a[min(len(a)-1, round((len(a)-1)*p))]

records = {
    r["source_record_id"]: r
    for r in read_jsonl(V1 / "source_records.jsonl")
}

occurrences = list(read_jsonl(V1 / "source_occurrences.jsonl"))
occ_by_id = {o["source_occurrence_id"]: o for o in occurrences}

print("\n========== 1. SOURCE-OCCURRENCE RELATIONSHIP ==========")

record_counts = Counter(
    r.get("source_dataset_id", "UNKNOWN")
    for r in records.values()
)

kind_counts = defaultdict(Counter)
status_counts = defaultdict(Counter)
linked_records = set()
missing_record_refs = []

for o in occurrences:
    rid = o.get("source_record_id")
    rec = records.get(rid)
    ds = rec.get("source_dataset_id", "UNKNOWN") if rec else "ORPHAN"

    kind_counts[ds][o.get("occurrence_kind")] += 1
    status_counts[ds][o.get("segmentation_status")] += 1

    if rec:
        linked_records.add(rid)
    else:
        missing_record_refs.append(o.get("source_occurrence_id"))

unlinked = [
    {
        "dataset": r.get("source_dataset_id"),
        "record_id": rid,
        "title": (r.get("source_payload") or {}).get("title")
    }
    for rid, r in records.items()
    if rid not in linked_records
]

print("Source records:", len(records))
print("Occurrences:", len(occurrences))
print("Distinct source records linked:", len(linked_records))
print("Unlinked source records:", len(unlinked))
print("Occurrences with missing source record:", len(missing_record_refs))
print("Unlinked samples:", json.dumps(unlinked[:10], ensure_ascii=False))

for ds in sorted(record_counts):
    print(ds, {
        "records": record_counts[ds],
        "occurrence_kinds": dict(kind_counts[ds]),
        "segmentation_status": dict(status_counts[ds])
    })

print("\n========== 2. SOURCE VERBATIM TEXT PROFILE ==========")

stats = defaultdict(lambda: {
    "lengths": [], "segments": [], "empty": 0
})
verbatim_by_occ = {}
longest = []

for tv in read_jsonl(V1 / "text_versions.jsonl"):
    if tv.get("version_kind") != "source_verbatim":
        continue

    oid = tv.get("source_occurrence_id")
    o = occ_by_id.get(oid)
    if not o:
        continue

    rec = records.get(o.get("source_record_id"))
    ds = rec.get("source_dataset_id", "UNKNOWN") if rec else "UNKNOWN"

    content = tv.get("text_content") or ""
    segments = tv.get("text_segments") or []

    s = stats[ds]
    s["lengths"].append(len(content))
    s["segments"].append(len(segments))

    if not content.strip():
        s["empty"] += 1

    verbatim_by_occ[oid] = tv

    ex = rec.get("extracted_fields", {}) if rec else {}
    longest.append((
        len(content), ds,
        o.get("title_as_recorded"),
        author_of(rec) if rec else "",
        len(segments), oid, content[:120]
    ))

for ds, s in sorted(stats.items()):
    print(ds, {
        "records": len(s["lengths"]),
        "empty_text": s["empty"],
        "length_p50": percentile(s["lengths"], 0.50),
        "length_p90": percentile(s["lengths"], 0.90),
        "length_p95": percentile(s["lengths"], 0.95),
        "length_p99": percentile(s["lengths"], 0.99),
        "length_max": max(s["lengths"], default=0),
        "segments_p50": percentile(s["segments"], 0.50),
        "segments_p95": percentile(s["segments"], 0.95),
        "segments_max": max(s["segments"], default=0)
    })

print("\nTOP 10 LONGEST SOURCE TEXTS")
for item in sorted(longest, key=lambda x: (x[0], x[1] or "", x[2] or "", x[3] or ""), reverse=True)[:10]:
    n, ds, title, author, count, oid, head = item
    print(json.dumps({
        "length": n, "dataset": ds,
        "title": title, "author": author,
        "segments": count, "occurrence_id": oid,
        "text_head": head
    }, ensure_ascii=False))

print("\n========== 3. CANDIDATE CLUSTER PROFILE ==========")

basis = Counter()
status = Counter()
identity = Counter()
review = Counter()
dataset_count = Counter()
cluster_sizes = []
conflicts = Counter()
suspects = []

for c in read_jsonl(V1 / "work_candidates.jsonl"):
    basis[c.get("candidate_basis")] += 1
    status[c.get("candidate_status")] += 1
    identity[str(c.get("historical_identity_confirmed"))] += 1

    rv = c.get("review") or {}
    review[rv.get("status")] += 1

    dsids = c.get("source_dataset_ids") or []
    dataset_count[len(dsids)] += 1

    ids = c.get("source_occurrence_ids") or []
    cluster_sizes.append(len(ids))

    conflicts.update(c.get("conflict_flags") or [])

    normalized = c.get("normalized_text") or ""
    m = re.match(r"^([A-Za-z]{1,4})(?=[\u3400-\u9fff])", normalized)

    if m and len(suspects) < 12:
        suspects.append((c, m.group(1)))

print("Candidate count:", len(cluster_sizes))
print("Candidate basis:", dict(basis))
print("Candidate status:", dict(status))
print("Historical identity:", dict(identity))
print("Review status:", dict(review))
print("Source dataset count per cluster:", dict(dataset_count))
print("Conflict flags:", dict(conflicts))
print("Cluster size:", {
    "p50": percentile(cluster_sizes, 0.50),
    "p90": percentile(cluster_sizes, 0.90),
    "p99": percentile(cluster_sizes, 0.99),
    "max": max(cluster_sizes, default=0)
})

print("\n========== 4. LATIN PREFIX ANOMALY CHECK ==========")

for c, prefix in suspects:
    print("\nCANDIDATE:", c.get("candidate_work_id"))
    print("Prefix:", prefix)
    print("Normalized:", (c.get("normalized_text") or "")[:100])

    for oid in (c.get("source_occurrence_ids") or [])[:2]:
        o = occ_by_id.get(oid)
        if not o:
            continue

        rec = records.get(o.get("source_record_id"))
        tv = verbatim_by_occ.get(oid)

        print(json.dumps({
            "dataset": rec.get("source_dataset_id") if rec else None,
            "title": o.get("title_as_recorded"),
            "author": author_of(rec) if rec else "",
            "original_text": (
                tv.get("text_content", "")[:150] if tv else ""
            ),
            "source_record_id": o.get("source_record_id")
        }, ensure_ascii=False))

print("\n========== 5. COLLECTION FRAGMENT SAMPLES ==========")

shown = 0

for o in occurrences:
    if o.get("occurrence_kind") != "poem_within_collection_record":
        continue

    rec = records.get(o.get("source_record_id"))
    tv = verbatim_by_occ.get(o.get("source_occurrence_id"))

    print(json.dumps({
        "dataset": rec.get("source_dataset_id") if rec else None,
        "title": o.get("title_as_recorded"),
        "author": author_of(rec) if rec else "",
        "locator": o.get("occurrence_locator"),
        "text": tv.get("text_content", "")[:180] if tv else ""
    }, ensure_ascii=False))

    shown += 1
    if shown >= 10:
        break

print("\n" + "=" * 65)
print("M3.1 DEEP AUDIT COMPLETED")
print("All source files: READ-ONLY")
print("=" * 65)
