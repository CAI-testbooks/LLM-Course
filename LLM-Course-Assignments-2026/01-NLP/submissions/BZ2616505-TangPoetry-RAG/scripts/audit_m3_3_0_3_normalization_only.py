import json
import csv
import re
from pathlib import Path
from collections import Counter
from datetime import datetime

ROOT = Path.cwd()
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

candidate_file = ROOT / "data/processed/v1_1/candidates/candidate_memberships.jsonl"
normalization_file = ROOT / "data/processed/v1_1/normalization/normalization_results.jsonl"

def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise RuntimeError(f"{path}:{line_no}: {e}")
    return rows

def namespace(sid):
    return sid.split("@", 1)[0] if "@" in sid else "UNKNOWN"

def source_path(sid):
    m = re.search(r":(data/raw/.*?)(?:#|::|$)", sid)
    return m.group(1) if m else "UNRESOLVED_PATH"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("M3.3.0.3 NORMALIZATION-ONLY RECORD AUDIT")
print("=" * 70)

candidate = load_jsonl(candidate_file)
normalization = load_jsonl(normalization_file)

candidate_ids = {
    x["source_occurrence_id"]
    for x in candidate
}

normalization_ids = {
    x["source_occurrence_id"]
    for x in normalization
}

if len(candidate_ids) != len(candidate):
    raise RuntimeError("Candidate source occurrence duplicates detected.")

if len(normalization_ids) != len(normalization):
    raise RuntimeError("Normalization source occurrence duplicates detected.")

extra = [
    x for x in normalization
    if x["source_occurrence_id"] not in candidate_ids
]

candidate_only = candidate_ids - normalization_ids

print("Candidate records:", len(candidate))
print("Normalization records:", len(normalization))
print("Normalization-only:", len(extra))
print("Candidate-only:", len(candidate_only))

groups = Counter(
    namespace(x["source_occurrence_id"]) for x in extra
)

paths = Counter(
    source_path(x["source_occurrence_id"]) for x in extra
)

print("\n========== SOURCE DATASET DISTRIBUTION ==========")
for name, count in groups.most_common():
    print(f"{name}: {count}")

print("\n========== SOURCE FILE DISTRIBUTION ==========")
for name, count in paths.most_common():
    print(f"{count:5}  {name}")

output = []

for x in extra:
    sid = x["source_occurrence_id"]

    output.append({
        "normalization_result_id": x.get("normalization_result_id"),
        "text_version_id": x.get("text_version_id"),
        "source_occurrence_id": sid,
        "source_namespace": namespace(sid),
        "source_path": source_path(sid),
        "profile_id": x.get("profile_id"),
        "input_text_sha256": x.get("input_text_sha256"),
        "output_text_sha256": x.get("output_text_sha256"),
        "normalized_text": x.get("normalized_text"),
        "transformation_summary": x.get("transformation_summary")
    })

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

json_path = REPORT_DIR / f"m3_3_0_3_normalization_only_{timestamp}.json"
csv_path = REPORT_DIR / f"m3_3_0_3_normalization_only_{timestamp}.csv"
md_path = REPORT_DIR / f"m3_3_0_3_normalization_only_{timestamp}.md"

json_path.write_text(
    json.dumps({
        "report_type": "M3.3.0.3",
        "generated_at": datetime.now().astimezone().isoformat(),
        "candidate_records": len(candidate),
        "normalization_records": len(normalization),
        "normalization_only_records": len(extra),
        "candidate_only_records": len(candidate_only),
        "dataset_distribution": dict(groups),
        "file_distribution": dict(paths),
        "records": output,
        "automatic_decisions": False,
        "source_files_modified": False
    }, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

columns = [
    "normalization_result_id",
    "text_version_id",
    "source_occurrence_id",
    "source_namespace",
    "source_path",
    "profile_id",
    "input_text_sha256",
    "output_text_sha256",
    "normalized_text",
    "transformation_summary"
]

with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

    for row in output:
        row = row.copy()
        row["transformation_summary"] = json.dumps(
            row["transformation_summary"],
            ensure_ascii=False
        )
        writer.writerow(row)

md = [
    "# M3.3.0.3 Normalization-only Record Audit",
    "",
    f"Generated: {datetime.now().astimezone().isoformat()}",
    "",
    f"- Candidate records: {len(candidate)}",
    f"- Normalization records: {len(normalization)}",
    f"- Normalization-only records: {len(extra)}",
    f"- Candidate-only records: {len(candidate_only)}",
    "",
    "## Dataset distribution",
    ""
]

for name, count in groups.most_common():
    md.append(f"- {name}: {count}")

md += ["", "## Source file distribution", ""]

for name, count in paths.most_common():
    md.append(f"- {count}: `{name}`")

md += [
    "",
    "## Decision policy",
    "",
    "- No automatic deletion.",
    "- No automatic candidate membership creation.",
    "- No automatic work merging.",
    "- Original normalization data preserved."
]

md_path.write_text("\n".join(md), encoding="utf-8")

print("\n========== OUTPUT ==========")
print("JSON:", json_path)
print("CSV:", csv_path)
print("Markdown:", md_path)

print("\nSource data modified: NO")
print("Automatic decisions: NONE")
print("=" * 70)
