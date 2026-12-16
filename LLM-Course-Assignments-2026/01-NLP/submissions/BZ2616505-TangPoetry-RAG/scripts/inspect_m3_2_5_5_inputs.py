import json
import subprocess
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()
REPORTS = ROOT / "data/processed/v1_1/reports"

FILES = {
    "M3.2.5.1": "m3_2_5_1_three_source_v2_20261214_193121.json",
    "M3.2.5.2": "m3_2_5_2_unique_audit_20261214_195809.json",
    "M3.2.5.3": "m3_2_5_3_source_linked_review_20261214_231855_122062.json",
    "M3.2.5.4": "m3_2_5_4_preliminary_evidence_review_20261215_153506.json",
}

loaded = {}

print("=" * 70)
print("M3.2.5.5 INPUT PREFLIGHT")
print("=" * 70)

for name, filename in FILES.items():
    path = REPORTS / filename
    print(f"\n[{name}] {filename}")

    if not path.exists():
        raise FileNotFoundError(path)

    data = json.loads(path.read_text(encoding="utf-8-sig"))
    loaded[name] = data

    print("File: PASS")
    print("Top-level keys:", list(data.keys()))

print("\n" + "=" * 70)
print("[1] THREE-SOURCE COMPARISON STRUCTURE")
print("=" * 70)

source = loaded["M3.2.5.1"]
print("Collection counts:", source.get("collection_counts"))
comparisons = source.get("comparisons", {})

for name, comp in comparisons.items():
    print(f"\nComparison: {name}")

    for key, value in comp.items():
        if isinstance(value, list):
            print(f"  {key}: {len(value)}")

            if value:
                sample = dict(value[0])
                for text_key in ("text", "text_a", "text_b"):
                    if text_key in sample:
                        sample[text_key] = str(sample[text_key])[:100]
                print("  Sample fields:", list(value[0].keys()))
                print("  Sample:", sample)

print("\n" + "=" * 70)
print("[2] UNIQUE MATCH AUDIT")
print("=" * 70)

unique = loaded["M3.2.5.2"]
print("Top-level keys:", list(unique.keys()))

for key, value in unique.items():
    if isinstance(value, dict):
        print(key, ":", value)

print("\n" + "=" * 70)
print("[3] SOURCE-LINKED METADATA")
print("=" * 70)

linked = loaded["M3.2.5.3"]
candidates = linked.get("candidates", [])

print("Candidates:", len(candidates))

if candidates:
    print("Candidate fields:", list(candidates[0].keys()))

for side in ("source_a", "source_b"):
    sides = [
        x.get(side) or {}
        for x in candidates
    ]

    print(f"\n{side}:")

    for field in (
        "source_key",
        "source_dataset_id",
        "source_file_path"
    ):
        values = Counter(
            str(x.get(field))
            for x in sides
            if x.get(field) is not None
        )
        print(field, dict(values))

    paths = sorted(set(
        str(x.get("source_file_path"))
        for x in sides
        if x.get("source_file_path")
    ))

    for raw in paths:
        p = Path(raw)
        if not p.is_absolute():
            p = ROOT / p
        print("SOURCE PATH:", raw, "| EXISTS:", p.exists())

print("\n" + "=" * 70)
print("[4] PRELIMINARY REVIEW")
print("=" * 70)

review = loaded["M3.2.5.4"]

print("Global findings:")
print(json.dumps(
    review.get("global_findings", {}),
    ensure_ascii=False,
    indent=2
))

print("Source integrity:")
print(review.get("source_integrity"))

print("Candidate fields:",
      list(review["candidates"][0].keys())
      if review.get("candidates") else [])

print("\n" + "=" * 70)
print("[5] V1.0 SOURCE DATA")
print("=" * 70)

v1 = ROOT / "data/processed/v1"

for filename in (
    "source_datasets.jsonl",
    "source_records.jsonl",
    "source_occurrences.jsonl",
    "text_versions.jsonl",
):
    path = v1 / filename
    print(f"\n{filename}: EXISTS={path.exists()}")

    if not path.exists():
        continue

    with path.open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            print("Fields:", list(obj.keys()))
            print("Sample:", json.dumps(
                obj, ensure_ascii=False
            )[:700])
            if i >= 1:
                break

print("\n" + "=" * 70)
print("[6] GIT STATE")
print("=" * 70)

for args in (
    ["branch", "--show-current"],
    ["log", "-1", "--date=iso-strict",
     "--pretty=format:%h %ad %s"],
    ["status", "--short"],
):
    result = subprocess.run(
        ["git"] + args,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    print("\n$", "git", " ".join(args))
    print(result.stdout[:5000] or "(empty)")
    if result.returncode != 0:
        print("Git command warning:", result.stderr[:500])

print("\n" + "=" * 70)
print("PREFLIGHT COMPLETED")
print("All source data: READ ONLY")
print("No automatic matching or merging performed.")
print("=" * 70)
