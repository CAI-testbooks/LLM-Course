import json
import csv
import re
from pathlib import Path
from collections import Counter
from datetime import datetime

ROOT = Path.cwd()
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

sources = sorted(
    REPORT_DIR.glob("m3_2_boundary_review_*.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not sources:
    raise FileNotFoundError("M3.2.1 boundary report not found.")

source_path = sources[0]
source = json.loads(source_path.read_text(encoding="utf-8-sig"))
candidates = source["candidates"]

if len(candidates) != source["candidate_count"]:
    raise RuntimeError("Candidate count mismatch.")

COUNT_PATTERN = re.compile(
    r"(?:三百三|三百|二百|一百|百|五十|四十|三十|"
    r"二十|十|五|四|三|二)[首篇闋阕]"
)

NUMBER_PATTERN = re.compile(
    r"(?:其|第)?[一二三四五六七八九十百千零〇0-9]+$"
)

SEGMENT_MARKER = re.compile(
    r"^\s*(?:其[一二三四五六七八九十百千]+|"
    r"第[一二三四五六七八九十百千]+|"
    r"[一二三四五六七八九十]+[、.．])"
)

def clean_title(value):
    return re.sub(r"\s+", "", str(value or ""))

title_counts = Counter()
dataset_title_counts = Counter()

for item in candidates:
    title = clean_title(item.get("title"))
    dataset = str(item.get("dataset") or "")
    title_counts[title] += 1
    dataset_title_counts[(dataset, title)] += 1

def classify(item):

    original = item["category"]
    title = clean_title(item.get("title"))
    first = item.get("first_segments") or []
    last = item.get("last_segments") or []

    samples = [str(x).strip() for x in first + last]

    numbered_segments = [
        x for x in samples
        if SEGMENT_MARKER.search(x)
    ]

    flags = []

    if COUNT_PATTERN.search(title):
        flags.append("TITLE_HAS_TOTAL_COUNT")

    if NUMBER_PATTERN.search(title):
        flags.append("TITLE_HAS_NUMERIC_SUFFIX")

    if numbered_segments:
        flags.append("SAMPLED_SEGMENTS_HAVE_NUMBER_MARKERS")

    if len(samples) >= 2:
        flags.append("MULTIPLE_NATIVE_SEGMENTS")

    if original == "EMPTY_TEXT":

        priority = "P0"
        review_type = "EMPTY_SOURCE_RECOVERY"

        action = (
            "检查原始source_record及数据源；"
            "无法恢复时隔离记录，不生成空文本分段。"
        )

    elif original == "EXPLICIT_COLLECTION_CANDIDATE":

        priority = "P1"
        review_type = "COLLECTION_BOUNDARY_REVIEW"

        action = (
            "检查总标题、作品数量和原始段落边界；"
            "能够识别子作品时建立父子作品关系，"
            "不能识别时保留整体并标记待审核。"
        )

    elif original == "LONG_OR_MANY_SEGMENTS":

        priority = "P1"
        review_type = "LONG_WORK_OR_COLLECTION_REVIEW"

        action = (
            "判断属于长篇单首还是作品集合；"
            "长篇按原始诗节边界分段，"
            "集合则识别独立作品边界。"
        )

    elif original == "NUMBERED_SERIES_MEMBER":

        priority = "P2"
        review_type = "NUMBERED_MEMBER_REVIEW"

        action = (
            "核对编号是否属于单篇作品标题；"
            "确认后保留独立作品，不因编号再次拆分。"
        )

    else:

        priority = "P2"
        review_type = "TITLE_SEMANTIC_REVIEW"

        action = (
            "结合标题、作者和原始段落判断作品类型，"
            "不根据标题关键词直接自动拆分。"
        )

    dataset = str(item.get("dataset") or "")

    return {
        **item,
        "review_priority": priority,
        "review_type": review_type,
        "suggested_action": action,
        "evidence_flags": flags,
        "sample_numbered_segment_count": len(numbered_segments),
        "same_title_candidate_count": title_counts[title],
        "same_dataset_title_count": dataset_title_counts[
            (dataset, title)
        ],
        "decision_status": "UNREVIEWED"
    }

results = [classify(x) for x in candidates]

results.sort(
    key=lambda x: (
        x["review_priority"],
        -x["text_length"],
        -x["segment_count"]
    )
)

now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

json_path = REPORT_DIR / f"m3_2_2_triage_{stamp}.json"
csv_path = REPORT_DIR / f"m3_2_2_triage_{stamp}.csv"
md_path = REPORT_DIR / f"m3_2_2_triage_{stamp}.md"

priority_counts = Counter(
    x["review_priority"] for x in results
)

type_counts = Counter(
    x["review_type"] for x in results
)

report = {
    "report_type": "TangPoetry-RAG M3.2.2 Boundary Triage",
    "generated_at": now.isoformat(),
    "source_report": str(source_path),
    "source_candidate_count": len(candidates),
    "priority_counts": dict(priority_counts),
    "review_type_counts": dict(type_counts),
    "decision_policy": "SUGGESTION_ONLY_NO_AUTOMATIC_DECISIONS",
    "source_data_modified": False,
    "candidates": results
}

json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

fields = [
    "review_priority",
    "review_type",
    "decision_status",
    "title",
    "author",
    "dataset",
    "source_occurrence_id",
    "source_record_id",
    "text_length",
    "segment_count",
    "same_title_candidate_count",
    "same_dataset_title_count",
    "sample_numbered_segment_count",
    "evidence_flags",
    "suggested_action",
    "text_preview",
    "first_segments",
    "last_segments"
]

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for item in results:

        row = item.copy()

        for key in [
            "evidence_flags",
            "first_segments",
            "last_segments"
        ]:
            row[key] = json.dumps(
                row[key], ensure_ascii=False
            )

        writer.writerow({
            key: row.get(key, "")
            for key in fields
        })

lines = [
    "# TangPoetry-RAG M3.2.2 Boundary Triage",
    "",
    f"Generated: {now.isoformat()}",
    f"Source candidates: {len(candidates)}",
    "",
    "## Priority summary",
    ""
]

for key, value in sorted(priority_counts.items()):
    lines.append(f"- {key}: {value}")

lines.extend(["", "## Review type summary", ""])

for key, value in type_counts.most_common():
    lines.append(f"- {key}: {value}")

lines.extend(["", "## P0/P1 priority records", ""])

for item in results:

    if item["review_priority"] not in ("P0", "P1"):
        continue

    lines.extend([
        f"### {item['title']} — {item['author']}",
        f"- Priority: {item['review_priority']}",
        f"- Type: {item['review_type']}",
        f"- Dataset: {item['dataset']}",
        f"- Occurrence: {item['source_occurrence_id']}",
        f"- Characters: {item['text_length']}",
        f"- Native segments: {item['segment_count']}",
        f"- Evidence: {item['evidence_flags']}",
        f"- First segments: {item['first_segments']}",
        f"- Last segments: {item['last_segments']}",
        f"- Suggested action: {item['suggested_action']}",
        ""
    ])

md_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("=" * 65)
print("TangPoetry-RAG M3.2.2 TRIAGE COMPLETE")
print("=" * 65)

print("Source:", source_path)
print("Total candidates:", len(results))

print("\nPriority counts:")
for key, value in sorted(priority_counts.items()):
    print(f"{key}: {value}")

print("\nReview types:")
for key, value in type_counts.most_common():
    print(f"{key}: {value}")

print("\nP0/P1 TOP 20:")

for item in [
    x for x in results
    if x["review_priority"] in ("P0", "P1")
][:20]:

    print(
        item["review_priority"],
        "|", item["title"],
        "|", item["author"],
        "|", item["text_length"],
        "|", item["segment_count"],
        "|", item["dataset"]
    )

print("\nJSON:", json_path)
print("CSV:", csv_path)
print("Markdown:", md_path)
print("\nSource JSONL: NOT MODIFIED")
print("Automatic segmentation decisions: NONE")
print("=" * 65)
