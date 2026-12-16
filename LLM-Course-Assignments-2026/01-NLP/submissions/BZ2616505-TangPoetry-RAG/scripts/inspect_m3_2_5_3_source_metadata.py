import json
from pathlib import Path

ROOT = Path.cwd()
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

audit_path = REPORT_DIR / "m3_2_5_2_unique_audit_20261214_195809.json"
source_path = REPORT_DIR / "m3_2_5_1_three_source_v2_20261214_193121.json"

for p in [audit_path, source_path]:
    if not p.exists():
        raise FileNotFoundError(f"Required report missing: {p}")

def load(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)

audit = load(audit_path)
source = load(source_path)

print("=" * 70)
print("M3.2.5.3 SOURCE METADATA PREFLIGHT")
print("=" * 70)

print("\n[1] SOURCE REPORT TOP LEVEL")

if isinstance(source, dict):
    print("Keys:", list(source.keys()))
else:
    print("Root type:", type(source).__name__)

print("\n[2] SOURCE REPORT STRUCTURE")

arrays = []

def walk(obj, path="$", depth=0):
    if depth > 8:
        return

    if isinstance(obj, dict):
        for key, value in obj.items():
            walk(value, f"{path}.{key}", depth + 1)

    elif isinstance(obj, list):
        if obj and isinstance(obj[0], dict):
            keys = list(obj[0].keys())

            relevant = {
                "poem_no", "text", "text_content",
                "source_record_id", "source_occurrence_id",
                "author", "title", "dataset",
                "source", "record_id", "id"
            }

            if relevant.intersection(keys):
                arrays.append((path, obj))

        for i, item in enumerate(obj[:5]):
            walk(item, f"{path}[{i}]", depth + 1)

walk(source)

for path, items in arrays:
    print("\nARRAY:", path)
    print("Count:", len(items))
    print("Fields:", list(items[0].keys()))

    for item in items[:2]:
        print("Record:")
        for key, value in item.items():
            if isinstance(value, str) and len(value) > 180:
                value = value[:180] + "..."
            print(f"  {key}: {value}")

print("\n[3] NEAR MATCH CANDIDATE STRUCTURE")

candidates = audit.get("near_match_candidates", [])

print("Candidate count:", len(candidates))

for item in candidates[:5]:
    print(json.dumps(item, ensure_ascii=False, indent=2))

print("\n[4] REQUIRED METADATA CHECK")

required = [
    "source_record_id",
    "source_occurrence_id",
    "author",
    "title",
    "poem_no",
    "text"
]

for path, items in arrays:
    fields = set(items[0].keys())
    found = [x for x in required if x in fields]
    print(path, "=>", found)

print("\n[5] SUMMARY")

print("Source arrays discovered:", len(arrays))
print("Near-match candidates:", len(candidates))
print("Source report:", source_path.name)
print("Audit report:", audit_path.name)
print("Original source JSONL: NOT MODIFIED")
print("No automatic merging or author decisions.")
print("=" * 70)
