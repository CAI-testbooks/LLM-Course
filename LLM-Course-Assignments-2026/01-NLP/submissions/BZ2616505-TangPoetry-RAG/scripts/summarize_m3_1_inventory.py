import json
from pathlib import Path

directory = Path("data/processed/v1_1/reports")
files = sorted(
    directory.glob("m3_1_source_inventory_*.json"),
    key=lambda p: p.stat().st_mtime
)

if not files:
    raise SystemExit("Inventory report not found.")

path = files[-1]
data = json.loads(path.read_text(encoding="utf-8"))

print("=" * 70)
print("M3.1 DATA ANALYSIS EXTRACT")
print("Report:", path)
print("=" * 70)

print("\n1. SOURCE DISTRIBUTION")
print(json.dumps(
    data["source_distribution"],
    ensure_ascii=False, indent=2
))

for name in [
    "source_datasets",
    "source_records",
    "source_occurrences",
    "text_versions",
    "work_candidates"
]:
    item = data["files"][name]

    print("\n" + "=" * 65)
    print("2. DATA OBJECT:", name)
    print("Records:", item["records"])

    print("\nCATEGORY DISTRIBUTIONS")
    for key, values in item["category_distributions"].items():
        print(key, json.dumps(
            values, ensure_ascii=False
        ))

    print("\nARRAY LENGTHS")
    print(json.dumps(
        item["array_lengths"],
        ensure_ascii=False, indent=2
    ))

    print("\nTEXT STATISTICS")
    for key, stat in item["text_statistics"].items():
        print(json.dumps({
            "field": key,
            "count": stat["count"],
            "min": stat["min"],
            "max": stat["max"],
            "average": round(
                stat["chars"] / stat["count"], 2
            ) if stat["count"] else 0,
            "samples": stat["samples"]
        }, ensure_ascii=False))

    print("\nSAMPLE RECORDS")
    limit = 3 if name in (
        "source_occurrences", "text_versions"
    ) else 2

    print(json.dumps(
        item["samples"][:limit],
        ensure_ascii=False, indent=2
    ))

print("\n" + "=" * 70)
print("M3.1 EXTRACT COMPLETE")
print("=" * 70)
