import json
import re
import csv
from pathlib import Path
from collections import Counter
from datetime import datetime

ROOT = Path.cwd()
V1 = ROOT / "data/processed/v1"
REPORT_DIR = ROOT / "data/processed/v1_1/reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False,
        sort_keys=True, separators=(",", ":")
    )

def resolve_pointer(root, pointer):
    parts = [
        x.replace("~1", "/").replace("~0", "~")
        for x in pointer.split("/") if x
    ]
    node = root
    for part in parts[:-1]:
        if isinstance(node, list):
            node = node[int(part)]
        elif isinstance(node, dict):
            node = node[part]
        else:
            raise ValueError("Invalid JSON pointer")
    return node

def has_content(value):
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(has_content(x) for x in value)
    if isinstance(value, dict):
        return any(has_content(x) for x in value.values())
    return False

triage_files = sorted(
    REPORT_DIR.glob("m3_2_2_triage_*.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not triage_files:
    raise FileNotFoundError("M3.2.2 triage report missing.")

triage = json.loads(
    triage_files[0].read_text(encoding="utf-8-sig")
)

p0 = [
    x for x in triage["candidates"]
    if x.get("review_priority") == "P0"
    and x.get("review_type") == "EMPTY_SOURCE_RECOVERY"
]

wanted = {x["source_occurrence_id"] for x in p0}

if len(p0) != 4:
    raise ValueError(f"Expected 4 P0 cases, found {len(p0)}")

occurrences = {}
for x in read_jsonl(V1 / "source_occurrences.jsonl"):
    if x.get("source_occurrence_id") in wanted:
        occurrences[x["source_occurrence_id"]] = x

record_ids = {
    x.get("source_record_id")
    for x in occurrences.values()
    if x.get("source_record_id")
}

records = {}
for x in read_jsonl(V1 / "source_records.jsonl"):
    if x.get("source_record_id") in record_ids:
        records[x["source_record_id"]] = x

versions = {}
for x in read_jsonl(V1 / "text_versions.jsonl"):
    oid = x.get("source_occurrence_id")
    if oid in wanted and x.get("version_kind") == "source_verbatim":
        versions.setdefault(oid, []).append(x)

results = []

for c in p0:
    oid = c["source_occurrence_id"]
    occ = occurrences.get(oid, {})
    rid = occ.get("source_record_id") or c.get("source_record_id")
    rec = records.get(rid, {})
    payload = rec.get("source_payload") or {}
    locator = occ.get("occurrence_locator") or {}
    pointer = locator.get("json_pointer") or ""

    match = re.search(r":(?P<path>data/raw/[^#]+)#", rid or "")
    raw_path = ROOT / match.group("path") if match else None

    raw_doc = None
    raw_record = None
    file_exists = bool(raw_path and raw_path.is_file())
    error = ""

    if file_exists:
        try:
            raw_doc = json.loads(
                raw_path.read_text(encoding="utf-8-sig")
            )
            raw_record = resolve_pointer(raw_doc, pointer)
        except Exception as e:
            error = str(e)

    raw_paragraphs = (
        raw_record.get("paragraphs")
        if isinstance(raw_record, dict) else None
    )

    stored_paragraphs = (
        payload.get("paragraphs")
        if isinstance(payload, dict) else None
    )

    raw_count = (
        len(raw_paragraphs)
        if isinstance(raw_paragraphs, list) else None
    )

    nonempty_count = (
        sum(1 for x in raw_paragraphs if has_content(x))
        if isinstance(raw_paragraphs, list) else None
    )

    stored_count = (
        len(stored_paragraphs)
        if isinstance(stored_paragraphs, list) else None
    )

    payload_match = (
        canonical(raw_record) == canonical(payload)
        if raw_record is not None else False
    )

    tvs = versions.get(oid, [])
    text_length = sum(
        len(x.get("text_content") or "") for x in tvs
    )

    if not file_exists:
        status = "RAW_SOURCE_FILE_MISSING"
    elif raw_record is None:
        status = "RAW_SOURCE_RECORD_NOT_FOUND"
    elif not payload_match:
        status = "SOURCE_PAYLOAD_MISMATCH_REVIEW"
    elif not isinstance(raw_paragraphs, list):
        status = "RAW_PARAGRAPHS_FIELD_INVALID"
    elif raw_count == 0 and text_length == 0:
        status = "SOURCE_EMPTY_CONFIRMED"
    elif nonempty_count and text_length == 0:
        status = "IMPORT_EXTRACTION_GAP"
    elif raw_count == 0 and text_length > 0:
        status = "TEXT_LAYER_CONFLICT"
    else:
        status = "MANUAL_REVIEW_REQUIRED"

    results.append({
        "title": c.get("title"),
        "author": c.get("author"),
        "dataset": c.get("dataset"),
        "source_occurrence_id": oid,
        "source_record_id": rid,
        "raw_file": str(raw_path) if raw_path else "",
        "raw_file_exists": file_exists,
        "raw_record_found": raw_record is not None,
        "raw_payload_matches_v1": payload_match,
        "raw_paragraph_count": raw_count,
        "raw_nonempty_paragraph_count": nonempty_count,
        "v1_payload_paragraph_count": stored_count,
        "text_version_count": len(tvs),
        "text_length": text_length,
        "status": status,
        "error": error
    })

now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

json_path = REPORT_DIR / f"m3_2_4_p0_source_verification_{stamp}.json"
csv_path = REPORT_DIR / f"m3_2_4_p0_source_verification_{stamp}.csv"
md_path = REPORT_DIR / f"m3_2_4_p0_source_verification_{stamp}.md"

counts = Counter(x["status"] for x in results)

report = {
    "report_type": "TangPoetry-RAG M3.2.4 P0 Source Verification",
    "generated_at": now.isoformat(),
    "p0_count": len(results),
    "status_counts": dict(counts),
    "source_data_modified": False,
    "results": results
}

json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

fields = list(results[0].keys())

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

lines = [
    "# M3.2.4 P0 Source Verification",
    "",
    f"Generated: {now.isoformat()}",
    f"Total P0 cases: {len(results)}",
    "",
    "## Results",
    ""
]

for x in results:
    lines.extend([
        f"### {x['title']}",
        f"- Author: {x['author']}",
        f"- Dataset: {x['dataset']}",
        f"- Raw file exists: {x['raw_file_exists']}",
        f"- Raw paragraphs: {x['raw_paragraph_count']}",
        f"- Nonempty paragraphs: {x['raw_nonempty_paragraph_count']}",
        f"- V1 payload matches: {x['raw_payload_matches_v1']}",
        f"- Text length: {x['text_length']}",
        f"- Status: {x['status']}",
        ""
    ])

lines.extend([
    "## Status Counts",
    "",
    *[f"- {k}: {v}" for k, v in counts.items()],
    "",
    "Original V1.0/V1.1 JSONL: NOT MODIFIED"
])

md_path.write_text("\n".join(lines), encoding="utf-8")

print("=" * 65)
print("M3.2.4 P0 SOURCE VERIFICATION")
print("=" * 65)

for x in results:
    print(
        x["title"],
        "|", x["raw_paragraph_count"],
        "|", x["raw_nonempty_paragraph_count"],
        "|", x["status"]
    )

print("\nStatus counts:", dict(counts))
print("\nJSON:", json_path)
print("CSV:", csv_path)
print("Markdown:", md_path)
print("\nOriginal JSONL: NOT MODIFIED")
print("=" * 65)
