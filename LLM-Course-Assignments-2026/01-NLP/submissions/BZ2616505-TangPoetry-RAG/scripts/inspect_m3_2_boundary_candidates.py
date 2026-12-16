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

records = {
    x["source_record_id"]: x
    for x in read_jsonl(V1 / "source_records.jsonl")
}

occurrences = {
    x["source_occurrence_id"]: x
    for x in read_jsonl(V1 / "source_occurrences.jsonl")
}

def get_author(rec):
    ex = rec.get("extracted_fields", {})
    a = ex.get("author_name_as_recorded")
    if not a:
        a = (rec.get("source_payload") or {}).get("author")
    if isinstance(a, dict):
        return a.get("recorded") or a.get("canonical") or ""
    return str(a or "")

broad_pattern = re.compile(
    r"百首|三百首|二百首|五十首|古風|古风|宮詞|宫词|"
    r"詩三百|诗三百|組詩|组诗"
)

count_pattern = re.compile(
    r"三百三|三百|二百|一百|百|五十|四十|三十|二十|十|五|四|三|二"
    r"首"
)

series_pattern = re.compile(
    r"古風|古风|宮詞|宫词|詩三百|诗三百|組詩|组诗"
)

number_pattern = re.compile(
    r"(?:其|第)?[一二三四五六七八九十百千零〇0-9]+$"
)

candidates = []
total = 0

for tv in read_jsonl(V1 / "text_versions.jsonl"):

    if tv.get("version_kind") != "source_verbatim":
        continue

    total += 1

    oid = tv.get("source_occurrence_id")
    occ = occurrences.get(oid, {})

    rec = records.get(
        occ.get("source_record_id"), {}
    )

    title = occ.get("title_as_recorded") or ""
    text = tv.get("text_content") or ""
    segments = tv.get("text_segments") or []

    if not isinstance(segments, list):
        segments = []

    if not (
        len(text) >= 1000
        or len(segments) >= 50
        or broad_pattern.search(title)
    ):
        if text.strip():
            continue

    compact_title = re.sub(r"\s+", "", title)

    explicit_collection = bool(
        count_pattern.search(title)
    )

    numbered_member = bool(
        number_pattern.search(compact_title)
    )

    if not text.strip():
        category = "EMPTY_TEXT"
    elif explicit_collection and not numbered_member:
        category = "EXPLICIT_COLLECTION_CANDIDATE"
    elif series_pattern.search(title) and numbered_member:
        category = "NUMBERED_SERIES_MEMBER"
    elif len(text) >= 1000 or len(segments) >= 50:
        category = "LONG_OR_MANY_SEGMENTS"
    else:
        category = "TITLE_PATTERN_REVIEW"

    candidates.append({
        "category": category,
        "title": title,
        "author": get_author(rec),
        "dataset": rec.get("source_dataset_id"),
        "source_occurrence_id": oid,
        "source_record_id": occ.get("source_record_id"),
        "occurrence_kind": occ.get("occurrence_kind"),
        "segmentation_status": occ.get("segmentation_status"),
        "text_length": len(text),
        "segment_count": len(segments),
        "locator": occ.get("occurrence_locator"),
        "text_preview": text[:300],
        "first_segments": [
            str(x)[:150] for x in segments[:3]
        ],
        "last_segments": [
            str(x)[:150] for x in segments[-3:]
        ]
    })

candidates.sort(
    key=lambda x: (
        x["category"],
        -x["text_length"],
        -x["segment_count"]
    )
)

now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

json_path = REPORT_DIR / f"m3_2_boundary_review_{stamp}.json"
csv_path = REPORT_DIR / f"m3_2_boundary_review_{stamp}.csv"

counts = Counter(x["category"] for x in candidates)

report = {
    "report_type": "TangPoetry-RAG M3.2 Boundary Review",
    "generated_at": now.isoformat(),
    "source_records_read_only": True,
    "source_verbatim_count": total,
    "candidate_count": len(candidates),
    "category_counts": dict(counts),
    "candidates": candidates
}

json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

fields = [
    "category", "title", "author", "dataset",
    "source_occurrence_id", "source_record_id",
    "occurrence_kind", "segmentation_status",
    "text_length", "segment_count", "locator",
    "text_preview", "first_segments", "last_segments"
]

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for item in candidates:
        row = item.copy()
        for key in [
            "locator", "first_segments",
            "last_segments"
        ]:
            row[key] = json.dumps(
                row[key], ensure_ascii=False
            )
        writer.writerow(row)

print("=" * 65)
print("M3.2 Boundary Review Completed")
print("=" * 65)
print("Generated:", now.isoformat())
print("Source verbatim:", total)
print("Review candidates:", len(candidates))
print("\nCategory counts:")

for key, value in counts.most_common():
    print(f"{key}: {value}")

print("\nTop 15 candidates:")

for item in sorted(
    candidates,
    key=lambda x: x["text_length"],
    reverse=True
)[:15]:
    print(
        item["category"],
        "|", item["title"],
        "|", item["author"],
        "|", item["text_length"],
        "|", item["segment_count"]
    )

print("\nJSON:", json_path)
print("CSV:", csv_path)
print("Original JSONL: NOT MODIFIED")
print("=" * 65)
