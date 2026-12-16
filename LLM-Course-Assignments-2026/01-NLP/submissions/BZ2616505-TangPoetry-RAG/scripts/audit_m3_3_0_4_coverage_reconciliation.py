import json, re
from pathlib import Path
from collections import defaultdict
from datetime import datetime

ROOT = Path.cwd()
BASE = ROOT / "data/processed/v1_1"
REPORT = BASE / "reports"

reports = sorted(
    REPORT.glob("m3_3_0_3_normalization_only_*.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)
if not reports:
    raise RuntimeError("M3.3.0.3 report missing")

data = json.loads(reports[0].read_text(encoding="utf-8"))
records = data["records"]

targets = {
    x["source_occurrence_id"]: x
    for x in records
}
target_ids = set(targets)

print("=" * 65)
print("M3.3.0.4 COVERAGE RECONCILIATION")
print("=" * 65)
print("Target records:", len(targets))

# 1. 原始文件核查
source_groups = defaultdict(list)
for sid, item in targets.items():
    source_groups[item["source_path"]].append(sid)

print("\n[1] RAW SOURCE FILE CHECK")

raw_results = {}
for rel, ids in sorted(source_groups.items()):
    p = ROOT / rel
    indexes = [
        int(m.group(1))
        for sid in ids
        if (m := re.search(r"@index:(\d+)", sid))
    ]

    result = {
        "exists": p.exists(),
        "records": len(ids),
        "file_size": p.stat().st_size if p.exists() else None,
        "min_index": min(indexes) if indexes else None,
        "max_index": max(indexes) if indexes else None
    }

    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(raw, list):
                result["raw_array_length"] = len(raw)
                result["valid_indexes"] = sum(
                    0 <= i < len(raw) for i in indexes
                )
                result["invalid_indexes"] = sum(
                    not (0 <= i < len(raw)) for i in indexes
                )
            else:
                result["raw_root_type"] = type(raw).__name__
        except Exception as e:
            result["raw_read_error"] = str(e)

    raw_results[rel] = result
    print(rel, json.dumps(result, ensure_ascii=False))

# 2. 全部V1.1 JSONL关联扫描
print("\n[2] V1.1 DATA RELATIONSHIP SCAN")

hits = {}
errors = {}

def walk(obj, path, found):
    if isinstance(obj, str):
        if obj in target_ids:
            found[obj].append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, path + "." + k, found)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk(v, path + f"[{i}]", found)

jsonl_files = list(BASE.rglob("*.jsonl"))

for p in jsonl_files:
    found = defaultdict(list)
    bad = 0

    try:
        with p.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    walk(obj, "$", found)
                except Exception:
                    bad += 1

        if found:
            hits[str(p.relative_to(ROOT))] = {
                "unique_target_ids": len(found),
                "fields": dict(
                    (sid, paths)
                    for sid, paths in found.items()
                )
            }

        if bad:
            errors[str(p.relative_to(ROOT))] = bad

    except Exception as e:
        errors[str(p.relative_to(ROOT))] = str(e)

for name, result in hits.items():
    print(name, "=>", result["unique_target_ids"], "unique records")

# 3. 汇总
all_hits = set()
for result in hits.values():
    all_hits.update(result["fields"])

summary = {
    "target_records": len(targets),
    "raw_source_files": len(source_groups),
    "raw_source_files_existing": sum(
        x["exists"] for x in raw_results.values()
    ),
    "jsonl_files_scanned": len(jsonl_files),
    "jsonl_files_with_hits": len(hits),
    "target_ids_found_in_processed_tables": len(all_hits),
    "target_ids_not_found_in_processed_tables": len(
        target_ids - all_hits
    ),
    "raw_source_results": raw_results,
    "processed_table_hits": hits,
    "scan_errors": errors,
    "automatic_data_changes": False
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out = REPORT / f"m3_3_0_4_coverage_reconciliation_{stamp}.json"

out.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print(json.dumps({
    k: v for k, v in summary.items()
    if k not in ("raw_source_results", "processed_table_hits")
}, ensure_ascii=False, indent=2))
print("JSON:", out)
print("SOURCE DATA MODIFIED: NO")
print("AUTOMATIC DECISIONS: NONE")
