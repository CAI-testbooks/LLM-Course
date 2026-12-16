import json
from pathlib import Path
from collections import Counter
from datetime import datetime

ROOT = Path.cwd()
DIR_A = ROOT / "schemas/v1.1"
DIR_B = ROOT / "schemas/v1.1_v0.2"
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

lines = []

def out(s=""):
    lines.append(str(s))

def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)

def compact(x, limit=250):
    s = canonical(x)
    return s if len(s) <= limit else s[:limit] + "..."

def deep_diff(a, b, path="$", result=None):
    if result is None:
        result = []

    if type(a) != type(b):
        result.append((path, a, b))
        return result

    if isinstance(a, dict):
        keys = sorted(set(a) | set(b))
        for k in keys:
            p = path + "." + str(k)
            if k not in a:
                result.append((p, "<MISSING>", b[k]))
            elif k not in b:
                result.append((p, a[k], "<MISSING>"))
            else:
                deep_diff(a[k], b[k], p, result)

    elif isinstance(a, list):
        if len(a) != len(b):
            result.append((path + ".length", len(a), len(b)))

        for i in range(min(len(a), len(b))):
            deep_diff(a[i], b[i], f"{path}[{i}]", result)

    elif a != b:
        result.append((path, a, b))

    return result

def schema_load(directory):
    result = {}
    for p in directory.glob("*.schema.json"):
        result[p.name] = json.loads(
            p.read_text(encoding="utf-8-sig")
        )
    return result

def inspect_jsonl(path, id_field, fields):
    result = {
        "records": 0,
        "invalid_json": 0,
        "duplicate_id_records": 0,
        "missing": Counter(),
        "distinct": {f: set() for f in fields},
        "id_counts": Counter(),
        "occurrences": set(),
        "samples": []
    }

    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue

            try:
                obj = json.loads(line)
            except Exception:
                result["invalid_json"] += 1
                continue

            result["records"] += 1

            if len(result["samples"]) < 2:
                result["samples"].append(obj)

            if obj.get(id_field) is not None:
                result["id_counts"][canonical(obj[id_field])] += 1

            for field in fields:
                value = obj.get(field)

                if field not in obj or value is None:
                    result["missing"][field] += 1
                else:
                    result["distinct"][field].add(canonical(value))

            value = obj.get("source_occurrence_id")
            if value is not None:
                result["occurrences"].add(canonical(value))

    result["duplicate_id_records"] = sum(
        n - 1 for n in result["id_counts"].values() if n > 1
    )

    return result

def show_profile(name, result):
    out()
    out("--- " + name + " ---")
    out("Records: " + str(result["records"]))
    out("Invalid JSON: " + str(result["invalid_json"]))
    out("Duplicate ID records: " + str(result["duplicate_id_records"]))

    out("Distinct field counts:")
    for field, values in result["distinct"].items():
        out(f"  {field}: {len(values)}")

    out("Missing/null fields:")
    for field, count in result["missing"].items():
        if count:
            out(f"  {field}: {count}")

    out("Sample records:")
    for sample in result["samples"]:
        out(compact(sample, 1200))

out("=" * 75)
out("M3.3.0.2 SCHEMA AND DATA RELATIONSHIP AUDIT")
out("=" * 75)

# 1. Exact schema differences
A = schema_load(DIR_A)
B = schema_load(DIR_B)

out()
out("[1] EXACT SCHEMA DIFFERENCES")
out(f"v1.1: {len(A)}")
out(f"v1.1_v0.2: {len(B)}")

all_names = sorted(set(A) | set(B))

for name in all_names:
    if name not in A:
        out(f"\n{name}: ONLY_IN_V1.1_V0.2")
        continue

    if name not in B:
        out(f"\n{name}: ONLY_IN_V1.1")
        continue

    differences = deep_diff(A[name], B[name])

    if not differences:
        out(f"\n{name}: IDENTICAL")
        continue

    out(f"\n{name}: {len(differences)} DIFFERENCES")

    for path, va, vb in differences[:25]:
        out(f"  PATH: {path}")
        out(f"    v1.1: {compact(va)}")
        out(f"    v0.2: {compact(vb)}")

    if len(differences) > 25:
        out(f"  Remaining differences: {len(differences)-25}")

# 2. Validator configuration
out()
out("[2] SCHEMA PATH REFERENCES IN SCRIPTS")

scripts_dir = ROOT / "scripts"

for p in sorted(scripts_dir.glob("*.py")):
    try:
        content = p.read_text(encoding="utf-8-sig").splitlines()
    except Exception:
        continue

    matches = [
        (i + 1, line.strip())
        for i, line in enumerate(content)
        if "v1.1_v0.2" in line
        or "schemas/v1.1" in line
        or "schemas\\v1.1" in line
    ]

    if matches:
        out(f"\n{p.name}")
        for number, line in matches[:12]:
            out(f"  L{number}: {line[:250]}")

# 3. Candidate membership data
out()
out("[3] CANDIDATE MEMBERSHIP PROFILE")

candidate_path = (
    ROOT / "data/processed/v1_1/candidates/"
    "candidate_memberships.jsonl"
)

candidate = inspect_jsonl(
    candidate_path,
    "candidate_membership_id",
    [
        "candidate_work_id",
        "source_occurrence_id",
        "membership_basis",
        "membership_status",
        "normalization_profile_id",
        "decision_id"
    ]
)

show_profile("candidate_memberships", candidate)

# 4. Normalization results
out()
out("[4] NORMALIZATION RESULT PROFILE")

normalization_path = (
    ROOT / "data/processed/v1_1/normalization/"
    "normalization_results.jsonl"
)

normalization = inspect_jsonl(
    normalization_path,
    "normalization_result_id",
    [
        "text_version_id",
        "source_occurrence_id",
        "profile_id",
        "input_text_sha256",
        "output_text_sha256"
    ]
)

show_profile("normalization_results", normalization)

# 5. Relationship reconciliation
out()
out("[5] SOURCE OCCURRENCE RELATIONSHIP")

a = candidate["occurrences"]
b = normalization["occurrences"]

out(f"Candidate unique source occurrences: {len(a)}")
out(f"Normalization unique source occurrences: {len(b)}")
out(f"Common occurrences: {len(a & b)}")
out(f"Candidate only: {len(a - b)}")
out(f"Normalization only: {len(b - a)}")

out()
out("[6] FINAL SUMMARY")
out("Schema files compared: " + str(len(all_names)))
out("Candidate records: " + str(candidate["records"]))
out("Normalization records: " + str(normalization["records"]))
out("Record count difference: " + str(
    normalization["records"] - candidate["records"]
))
out("Source data modified: NO")
out("Schema files modified: NO")
out("Automatic decisions: NONE")
out("Generated: " + datetime.now().astimezone().isoformat())

REPORT_DIR.mkdir(parents=True, exist_ok=True)

report = REPORT_DIR / "m3_3_0_2_schema_data_audit.txt"
report.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print("\nREPORT:", report)
