import json
import re
from pathlib import Path

ROOT = Path.cwd()
V1 = ROOT / "data/processed/v1"
V11 = ROOT / "data/processed/v1_1"

def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

print("\n========== 1. SEGMENTATION SCHEMAS ==========")

for name in [
    "text_segments.schema.json",
    "segmentation_decisions.schema.json"
]:
    path = ROOT / "schemas/v1.1_v0.2" / name
    schema = json.loads(path.read_text(encoding="utf-8-sig"))

    print("\nSCHEMA:", name)
    print("Required:", schema.get("required", []))
    print("AdditionalProperties:",
          schema.get("additionalProperties"))

    for key, value in schema.get("properties", {}).items():
        print(
            key,
            "| type:", value.get("type"),
            "| ref:", value.get("$ref"),
            "| description:", value.get("description", "")[:160]
        )

print("\n========== 2. SOURCE DATA MAP ==========")

records = {
    x["source_record_id"]: x
    for x in read_jsonl(V1 / "source_records.jsonl")
}

occurrences = list(read_jsonl(V1 / "source_occurrences.jsonl"))
occ_map = {
    x["source_occurrence_id"]: x
    for x in occurrences
}

def author_of(rec):
    ex = rec.get("extracted_fields", {})
    a = ex.get("author_name_as_recorded")
    if not a:
        a = (rec.get("source_payload") or {}).get("author")
    if isinstance(a, dict):
        return a.get("recorded") or a.get("canonical") or ""
    return str(a or "")

pattern = re.compile(
    r"百首|三百首|二百首|五十首|古風|古风|宮詞|宫词|"
    r"詩三百|诗三百|組詩|组诗"
)

suspects = []
empty = []

for tv in read_jsonl(V1 / "text_versions.jsonl"):
    if tv.get("version_kind") != "source_verbatim":
        continue

    oid = tv.get("source_occurrence_id")
    occ = occ_map.get(oid)
    if not occ:
        continue

    rec = records.get(occ.get("source_record_id"), {})
    text = tv.get("text_content") or ""
    segments = tv.get("text_segments") or []
    title = occ.get("title_as_recorded") or ""

    if not text.strip():
        empty.append({
            "occurrence_id": oid,
            "dataset": rec.get("source_dataset_id"),
            "title": title
        })

    matched = bool(pattern.search(title))

    if len(text) >= 1000 or len(segments) >= 50 or matched:
        suspects.append({
            "title": title,
            "author": author_of(rec),
            "dataset": rec.get("source_dataset_id"),
            "length": len(text),
            "segments": len(segments),
            "collection_title_match": matched,
            "occurrence_kind": occ.get("occurrence_kind"),
            "segmentation_status": occ.get("segmentation_status"),
            "occurrence_id": oid,
            "locator": occ.get("occurrence_locator"),
            "segment_samples": [
                str(x)[:100] for x in segments[:5]
            ]
        })

suspects.sort(
    key=lambda x: (
        x["collection_title_match"],
        x["length"],
        x["segments"]
    ),
    reverse=True
)

print("\nEmpty source texts:", len(empty))
print(json.dumps(empty, ensure_ascii=False, indent=2))

print("\nSuspicious long/collection records:", len(suspects))

for item in suspects[:40]:
    print(json.dumps(item, ensure_ascii=False))

print("\n========== INSPECTION COMPLETE ==========")
print("Source files: READ ONLY")
print("No JSONL files modified.")
