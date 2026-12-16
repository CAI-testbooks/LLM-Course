import json
import re
import csv
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

ROOT = Path.cwd()
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

def latest(pattern):
    files = sorted(
        REPORT_DIR.glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )
    if not files:
        raise FileNotFoundError(pattern)
    return files[0]

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

triage_path = latest("m3_2_2_triage_*.json")
structure_path = latest("m3_2_3_source_structure_*.json")
p0_path = latest("m3_2_4_p0_source_verification_*.json")

triage = load(triage_path)
structure = load(structure_path)
p0_report = load(p0_path)

candidates = triage["candidates"]
details = structure["records"]

assert len(candidates) == 2349
assert structure["repeated_series_group_count"] == 21
assert structure["cross_source_exact_duplicate_group_count"] == 70

p0_results = p0_report["results"]

assert len(p0_results) == 4
assert all(
    x["status"] == "SOURCE_EMPTY_CONFIRMED"
    for x in p0_results
)

# 与M3.2.3保持完全一致的标题处理规则
def clean_title(value):
    return re.sub(r"\s+", "", str(value or ""))

suffix_pattern = re.compile(
    r"(?:其|第)?[一二三四五六七八九十百千零〇0-9]+$"
)

def base_title(value):
    return suffix_pattern.sub("", clean_title(value))

# 1. 全量重建21组系列成员
groups = defaultdict(list)

for x in candidates:
    key = (
        str(x.get("dataset") or ""),
        str(x.get("author") or ""),
        base_title(x.get("title"))
    )
    groups[key].append(x)

groups = {
    k: v for k, v in groups.items()
    if len(v) >= 3
}

source_groups = structure["repeated_series_groups"]

assert len(groups) == len(source_groups) == 21

series_reports = []
series_rows = []

for i, source_group in enumerate(source_groups, 1):
    key = (
        source_group["dataset"],
        source_group["author"],
        source_group["base_title"]
    )

    members = groups[key]

    assert len(members) == source_group["candidate_count"]

    priority_counts = Counter(
        x["review_priority"] for x in members
    )

    group_id = f"SG{i:03d}"

    group = {
        "group_id": group_id,
        "dataset": key[0],
        "author": key[1],
        "base_title": key[2],
        "member_count": len(members),
        "priority_counts": dict(priority_counts),
        "decision_status": "UNREVIEWED",
        "members": []
    }

    for x in members:
        item = {
            "review_priority": x.get("review_priority"),
            "review_type": x.get("review_type"),
            "title": x.get("title"),
            "author": x.get("author"),
            "dataset": x.get("dataset"),
            "source_occurrence_id": x.get("source_occurrence_id"),
            "source_record_id": x.get("source_record_id"),
            "text_length": x.get("text_length"),
            "segment_count": x.get("segment_count"),
            "evidence_flags": x.get("evidence_flags", []),
            "suggested_action": x.get("suggested_action"),
            "decision_status": x.get("decision_status")
        }

        group["members"].append(item)

        series_rows.append({
            "group_id": group_id,
            "dataset": key[0],
            "author": key[1],
            "base_title": key[2],
            **item
        })

    series_reports.append(group)

# 2. 重建70组跨数据源相同文本
hash_groups = defaultdict(list)

for x in details:
    h = x.get("text_hash_sha256")
    if h:
        hash_groups[h].append(x)

duplicates = []

for h, members in hash_groups.items():
    datasets = sorted({
        x.get("dataset") for x in members
    })

    if len(members) >= 2 and len(datasets) >= 2:
        duplicates.append({
            "text_hash_sha256": h,
            "members": members,
            "datasets": datasets
        })

duplicates.sort(
    key=lambda x: (-len(x["members"]), x["text_hash_sha256"])
)

assert len(duplicates) == 70

source_hashes = {
    x["text_hash_sha256"]
    for x in structure["cross_source_exact_duplicates"]
}

assert {x["text_hash_sha256"] for x in duplicates} == source_hashes

duplicate_reports = []
duplicate_rows = []

for i, group in enumerate(duplicates, 1):
    members = group["members"]

    authors = sorted({
        str(x.get("author") or "") for x in members
    })

    titles = sorted({
        str(x.get("title") or "") for x in members
    })

    group_id = f"DG{i:03d}"

    duplicate_reports.append({
        "group_id": group_id,
        "text_hash_sha256": group["text_hash_sha256"],
        "member_count": len(members),
        "datasets": group["datasets"],
        "authors": authors,
        "titles": titles,
        "author_conflict": len(authors) > 1,
        "title_conflict": len(titles) > 1,
        "decision_status": "UNREVIEWED",
        "members": members
    })

    for x in members:
        duplicate_rows.append({
            "group_id": group_id,
            "text_hash_sha256": group["text_hash_sha256"],
            "member_count": len(members),
            "datasets": json.dumps(
                group["datasets"], ensure_ascii=False
            ),
            "authors": json.dumps(
                authors, ensure_ascii=False
            ),
            "titles": json.dumps(
                titles, ensure_ascii=False
            ),
            "author_conflict": len(authors) > 1,
            "title_conflict": len(titles) > 1,
            "source_occurrence_id": x.get("source_occurrence_id"),
            "dataset": x.get("dataset"),
            "author": x.get("author"),
            "title": x.get("title"),
            "text_length": x.get("text_length"),
            "segment_count": x.get("segment_count"),
            "structure_hint": x.get("structure_hint"),
            "text_preview": x.get("text_preview")
        })

# 3. 统计
priority_counts = Counter(
    x["review_priority"] for x in candidates
)

series_member_counts = Counter(
    x["review_priority"]
    for g in series_reports
    for x in g["members"]
)

author_conflicts = sum(
    x["author_conflict"] for x in duplicate_reports
)

title_conflicts = sum(
    x["title_conflict"] for x in duplicate_reports
)

now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

json_path = REPORT_DIR / f"m3_2_5_group_review_{stamp}.json"
series_csv = REPORT_DIR / f"m3_2_5_series_members_{stamp}.csv"
duplicate_csv = REPORT_DIR / f"m3_2_5_duplicate_members_{stamp}.csv"
md_path = REPORT_DIR / f"m3_2_5_group_review_{stamp}.md"

report = {
    "report_type": "TangPoetry-RAG M3.2.5 Group Review",
    "generated_at": now.isoformat(),
    "source_reports": {
        "triage": str(triage_path),
        "structure": str(structure_path),
        "p0_verification": str(p0_path)
    },
    "candidate_count": len(candidates),
    "p0_resolution": p0_results,
    "priority_counts": dict(priority_counts),
    "series_group_count": len(series_reports),
    "series_member_count": sum(
        x["member_count"] for x in series_reports
    ),
    "series_member_priority_counts": dict(series_member_counts),
    "duplicate_group_count": len(duplicate_reports),
    "duplicate_member_count": len(duplicate_rows),
    "duplicate_author_conflict_groups": author_conflicts,
    "duplicate_title_conflict_groups": title_conflicts,
    "series_groups": series_reports,
    "cross_source_duplicate_groups": duplicate_reports,
    "automatic_decisions": False,
    "source_jsonl_modified": False
}

json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

write_csv(series_csv, series_rows)
write_csv(duplicate_csv, duplicate_rows)

lines = [
    "# M3.2.5 Group Review",
    "",
    f"Generated: {now.isoformat()}",
    "",
    "## Overall",
    f"- Total candidates: {len(candidates)}",
    f"- P0 source-empty confirmed: {len(p0_results)}",
    f"- Series groups: {len(series_reports)}",
    f"- Series members: {len(series_rows)}",
    f"- Cross-source normalized-text duplicate groups: {len(duplicate_reports)}",
    f"- Duplicate members: {len(duplicate_rows)}",
    f"- Duplicate author conflict groups: {author_conflicts}",
    f"- Duplicate title conflict groups: {title_conflicts}",
    "",
    "## Series Groups",
    ""
]

for x in series_reports:
    lines.append(
        f"- {x['group_id']} | {x['dataset']} | "
        f"{x['author']} | {x['base_title']} | "
        f"{x['member_count']} | {x['priority_counts']}"
    )

lines.extend(["", "## Duplicate Groups", ""])

for x in duplicate_reports:
    lines.append(
        f"- {x['group_id']} | {x['authors']} | "
        f"{x['titles']} | {x['datasets']} | "
        f"members={x['member_count']} | "
        f"author_conflict={x['author_conflict']} | "
        f"title_conflict={x['title_conflict']}"
    )

lines.extend([
    "",
    "## Governance Rules",
    "- No automatic work merging.",
    "- No automatic source deletion.",
    "- Original source text remains unchanged.",
    "- All decisions remain UNREVIEWED.",
    "- This report is read-only analysis.",
    ""
])

md_path.write_text("\n".join(lines), encoding="utf-8")

print("=" * 65)
print("M3.2.5 GROUP REVIEW COMPLETED")
print("=" * 65)
print("Candidates:", len(candidates))
print("P0 verified:", len(p0_results))
print("P1/P2:", priority_counts)
print("Series groups:", len(series_reports))
print("Series members:", len(series_rows))
print("Duplicate groups:", len(duplicate_reports))
print("Duplicate members:", len(duplicate_rows))
print("Author conflict groups:", author_conflicts)
print("Title conflict groups:", title_conflicts)
print()
print("JSON:", json_path)
print("Series CSV:", series_csv)
print("Duplicate CSV:", duplicate_csv)
print("Markdown:", md_path)
print()
print("Original V1.0/V1.1 JSONL: NOT MODIFIED")
print("Automatic decisions: NONE")
print("=" * 65)
