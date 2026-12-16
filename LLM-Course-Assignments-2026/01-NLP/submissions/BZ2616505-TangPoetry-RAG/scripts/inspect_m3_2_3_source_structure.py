import json
import csv
import re
import hashlib
import unicodedata
import statistics

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

ROOT = Path.cwd()
V1 = ROOT / "data/processed/v1"
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

triage_files = sorted(
    REPORT_DIR.glob("m3_2_2_triage_*.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not triage_files:
    raise FileNotFoundError("M3.2.2 report missing.")

triage_path = triage_files[0]
triage = json.loads(
    triage_path.read_text(encoding="utf-8-sig")
)

all_candidates = triage["candidates"]

focus = [
    x for x in all_candidates
    if x["review_priority"] in ("P0", "P1")
]

wanted = {
    x["source_occurrence_id"]
    for x in focus
}

print("M3.2.3 source structure analysis")
print("Total candidates:", len(all_candidates))
print("P0/P1 focus:", len(focus))

# --------------------------------------------------
# 1. Load original occurrence records
# --------------------------------------------------

occurrences = {}

for x in read_jsonl(V1 / "source_occurrences.jsonl"):
    oid = x.get("source_occurrence_id")
    if oid in wanted:
        occurrences[oid] = x

record_ids = {
    x.get("source_record_id")
    for x in occurrences.values()
    if x.get("source_record_id")
}

# --------------------------------------------------
# 2. Load original source records
# --------------------------------------------------

records = {}

for x in read_jsonl(V1 / "source_records.jsonl"):
    rid = x.get("source_record_id")
    if rid in record_ids:
        records[rid] = x

# --------------------------------------------------
# 3. Load original verbatim text versions
# --------------------------------------------------

versions = defaultdict(list)

for x in read_jsonl(V1 / "text_versions.jsonl"):

    oid = x.get("source_occurrence_id")

    if (
        oid in wanted
        and x.get("version_kind") == "source_verbatim"
    ):
        versions[oid].append(x)

# --------------------------------------------------
# 4. Group statistics
# --------------------------------------------------

def clean_title(value):
    return re.sub(r"\s+", "", str(value or ""))

suffix_pattern = re.compile(
    r"(?:其|第)?[一二三四五六七八九十百千零〇0-9]+$"
)

def base_title(value):
    return suffix_pattern.sub("", clean_title(value))

exact_groups = Counter()
base_groups = Counter()
dataset_title_authors = defaultdict(set)
author_title_groups = Counter()

for x in all_candidates:

    dataset = str(x.get("dataset") or "")
    author = str(x.get("author") or "")
    title = clean_title(x.get("title"))

    exact_groups[(dataset, author, title)] += 1

    base = base_title(title)
    base_groups[(dataset, author, base)] += 1

    dataset_title_authors[(dataset, title)].add(author)

    author_title_groups[(author, title)] += 1

# --------------------------------------------------
# 5. Original source structural analysis
# --------------------------------------------------

def get_author(rec):

    ex = rec.get("extracted_fields") or {}

    a = ex.get("author_name_as_recorded")

    if not a:
        a = (rec.get("source_payload") or {}).get("author")

    if isinstance(a, dict):
        return a.get("recorded") or a.get("canonical") or ""

    return str(a or "")


def payload_summary(payload):

    if not isinstance(payload, dict):
        return {
            "payload_type": type(payload).__name__,
            "payload_keys": []
        }

    result = {
        "payload_type": "dict",
        "payload_keys": sorted(payload.keys()),
        "content_fields": {}
    }

    for key in ("paragraphs", "poem", "content", "text", "body"):

        if key not in payload:
            continue

        value = payload[key]

        if isinstance(value, list):
            result["content_fields"][key] = {
                "type": "list",
                "count": len(value),
                "first_items": [
                    str(v)[:120] for v in value[:3]
                ]
            }

        elif isinstance(value, str):
            result["content_fields"][key] = {
                "type": "string",
                "length": len(value),
                "preview": value[:300]
            }

    return result


details = []

for c in focus:

    oid = c["source_occurrence_id"]

    occ = occurrences.get(oid, {})

    rid = (
        occ.get("source_record_id")
        or c.get("source_record_id")
    )

    rec = records.get(rid, {})

    tvs = versions.get(oid, [])

    tv = tvs[0] if tvs else {}

    text = tv.get("text_content") or ""

    segments = tv.get("text_segments") or []

    if not isinstance(segments, list):
        segments = []

    segment_strings = [
        str(s) for s in segments
        if s is not None
    ]

    nonempty = [
        s for s in segment_strings
        if s.strip()
    ]

    lengths = [len(s) for s in nonempty]

    locator = (
        occ.get("occurrence_locator")
        or c.get("locator")
        or {}
    )

    if not isinstance(locator, dict):
        locator = {}

    dataset = str(c.get("dataset") or "")
    author = str(c.get("author") or get_author(rec))
    title = clean_title(c.get("title"))

    compact = unicodedata.normalize(
        "NFC",
        re.sub(r"\s+", "", text)
    )

    text_hash = (
        hashlib.sha256(compact.encode("utf-8")).hexdigest()
        if compact else ""
    )

    if not text.strip():
        shape = "EMPTY_OR_MISSING"

    elif len(text) <= 300 and len(nonempty) <= 2:
        shape = "SHORT_NATIVE_RECORD"

    elif len(text) >= 1000 or len(nonempty) >= 50:
        shape = "LONG_OR_MULTI_SEGMENT"

    elif len(nonempty) >= 10:
        shape = "MULTI_SEGMENT"

    else:
        shape = "NORMAL_RECORD"

    payload = rec.get("source_payload") or {}

    item = {

        "review_priority": c["review_priority"],
        "review_type": c["review_type"],

        "dataset": dataset,
        "author": author,
        "title": title,
        "base_title": base_title(title),

        "source_occurrence_id": oid,
        "source_record_id": rid,

        "occurrence_kind": occ.get("occurrence_kind"),
        "segmentation_status": occ.get("segmentation_status"),

        "source_sequence_label": locator.get(
            "source_sequence_label"
        ),

        "json_pointer": locator.get("json_pointer"),

        "source_record_match": bool(rec),
        "source_occurrence_match": bool(occ),
        "source_text_version_count": len(tvs),

        "source_payload": payload_summary(payload),

        "text_length": len(text),
        "segment_count": len(segments),
        "nonempty_segment_count": len(nonempty),

        "segment_length_min": min(lengths) if lengths else 0,
        "segment_length_median": (
            statistics.median(lengths) if lengths else 0
        ),
        "segment_length_max": max(lengths) if lengths else 0,

        "text_hash_sha256": text_hash,

        "exact_dataset_author_title_group_count":
            exact_groups[(dataset, author, title)],

        "base_title_group_count":
            base_groups[(dataset, author, base_title(title))],

        "same_dataset_title_distinct_author_count":
            len(dataset_title_authors[(dataset, title)]),

        "cross_dataset_author_title_candidate_count":
            author_title_groups[(author, title)],

        "structure_hint": shape,

        "text_preview": text[:500],

        "first_segments": segment_strings[:5],
        "last_segments": segment_strings[-5:]
    }

    details.append(item)

# --------------------------------------------------
# 6. Repeated series groups
# --------------------------------------------------

groups = defaultdict(list)

for x in all_candidates:

    key = (
        str(x.get("dataset") or ""),
        str(x.get("author") or ""),
        base_title(x.get("title"))
    )

    groups[key].append(x)

group_reports = []

for key, items in groups.items():

    if len(items) < 3:
        continue

    group_reports.append({

        "dataset": key[0],
        "author": key[1],
        "base_title": key[2],

        "candidate_count": len(items),

        "priority_counts": dict(
            Counter(
                x["review_priority"] for x in items
            )
        ),

        "source_occurrence_samples": [
            x["source_occurrence_id"]
            for x in items[:5]
        ],

        "title_samples": list(dict.fromkeys(
            x["title"] for x in items[:5]
        ))
    })

group_reports.sort(
    key=lambda x: x["candidate_count"],
    reverse=True
)

# --------------------------------------------------
# 7. Cross-source exact text duplicates
# --------------------------------------------------

hash_groups = defaultdict(list)

for x in details:

    if x["text_hash_sha256"]:
        hash_groups[x["text_hash_sha256"]].append(x)

duplicates = []

for h, items in hash_groups.items():

    datasets = sorted(set(
        x["dataset"] for x in items
    ))

    if len(items) >= 2 and len(datasets) >= 2:

        duplicates.append({

            "text_hash_sha256": h,
            "record_count": len(items),
            "datasets": datasets,

            "author": items[0]["author"],
            "title": items[0]["title"],

            "source_occurrence_ids": [
                x["source_occurrence_id"]
                for x in items[:10]
            ]
        })

# --------------------------------------------------
# 8. Reports
# --------------------------------------------------

now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

json_path = REPORT_DIR / f"m3_2_3_source_structure_{stamp}.json"
csv_path = REPORT_DIR / f"m3_2_3_source_structure_{stamp}.csv"
md_path = REPORT_DIR / f"m3_2_3_source_structure_{stamp}.md"

shape_counts = Counter(
    x["structure_hint"] for x in details
)

match_counts = Counter(
    "MATCHED" if x["source_text_version_count"] else "MISSING"
    for x in details
)

report = {

    "report_type": "TangPoetry-RAG M3.2.3 Source Structure Audit",

    "generated_at": now.isoformat(),

    "source_triage_report": str(triage_path),

    "all_candidates": len(all_candidates),
    "focus_candidates": len(focus),

    "loaded_occurrences": len(occurrences),
    "loaded_source_records": len(records),

    "source_structure_match_counts": dict(match_counts),

    "structure_hint_counts": dict(shape_counts),

    "repeated_series_group_count": len(group_reports),

    "cross_source_exact_duplicate_group_count": len(duplicates),

    "source_data_modified": False,
    "automatic_segmentation_decisions": False,

    "repeated_series_groups": group_reports,

    "cross_source_exact_duplicates": duplicates,

    "records": details
}

json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

fields = [
    "review_priority",
    "review_type",
    "dataset",
    "author",
    "title",
    "base_title",
    "structure_hint",
    "text_length",
    "segment_count",
    "nonempty_segment_count",
    "segment_length_median",
    "exact_dataset_author_title_group_count",
    "base_title_group_count",
    "same_dataset_title_distinct_author_count",
    "source_sequence_label",
    "source_occurrence_id",
    "source_record_id",
    "text_hash_sha256"
]

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for x in details:
        writer.writerow({
            k: x.get(k, "") for k in fields
        })

lines = [
    "# M3.2.3 Source Structure Audit",
    "",
    f"Generated: {now.isoformat()}",
    f"Focus candidates: {len(focus)}",
    "",
    "## Structural classification hints",
    ""
]

for k, v in shape_counts.most_common():
    lines.append(f"- {k}: {v}")

lines.extend([
    "",
    "## Top repeated series groups",
    ""
])

for x in group_reports[:30]:

    lines.append(
        f"- {x['dataset']} | {x['author']} | "
        f"{x['base_title']} | {x['candidate_count']}"
    )

lines.extend([
    "",
    "## Cross-source exact text duplicates",
    ""
])

for x in duplicates[:30]:

    lines.append(
        f"- {x['author']} | {x['title']} | "
        f"{x['record_count']} | {x['datasets']}"
    )

md_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("=" * 65)
print("M3.2.3 SOURCE STRUCTURE AUDIT COMPLETED")
print("=" * 65)

print("P0/P1 candidates:", len(focus))
print("Occurrences loaded:", len(occurrences))
print("Source records loaded:", len(records))
print("Structure hints:", dict(shape_counts))
print("Repeated series groups:", len(group_reports))
print("Cross-source exact duplicate groups:", len(duplicates))

print("\nTOP 20 SERIES GROUPS:")

for x in group_reports[:20]:

    print(
        x["dataset"],
        "|", x["author"],
        "|", x["base_title"],
        "|", x["candidate_count"]
    )

print("\nJSON:", json_path)
print("CSV:", csv_path)
print("Markdown:", md_path)

print("\nOriginal V1.0 JSONL: NOT MODIFIED")
print("V1.1 JSONL: NOT MODIFIED")
print("Automatic segmentation decisions: NONE")

print("=" * 65)
