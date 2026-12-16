import ast
import json
import re
from pathlib import Path

ROOT = Path.cwd()
REPORT = ROOT / "data/processed/v1_1/reports/normalization_segmentation_preflight_v2.txt"

SCHEMAS = [
    "normalization_profiles.schema.json",
    "normalization_rules.schema.json",
    "normalization_results.schema.json",
    "text_segments.schema.json",
    "segmentation_decisions.schema.json",
]

DATA_FILES = [
    "data/processed/v1/source_occurrences.jsonl",
    "data/processed/v1/source_records.jsonl",
    "data/processed/v1/text_versions.jsonl",
    "data/processed/v1/work_candidates.jsonl",
    "data/processed/v1_1/candidates/candidate_memberships.jsonl",
]

SCRIPTS = [
    "scripts/build_poetry_corpus.py",
    "scripts/prepare_chinese_poetry.py",
    "scripts/analyze_tang_poetry_structure.py",
    "scripts/migrate_v1_1_candidate_memberships.py",
]

lines = []

def section(title):
    lines.extend(["", "=" * 80, title, "=" * 80])

def add(text=""):
    lines.append(str(text))

def clipped(obj, limit=1000):
    if isinstance(obj, str):
        return obj if len(obj) <= limit else obj[:limit] + "...[TRUNCATED]"
    if isinstance(obj, list):
        return [clipped(x, limit) for x in obj]
    if isinstance(obj, dict):
        return {k: clipped(v, limit) for k, v in obj.items()}
    return obj

# 1. Schemas
section("1. COMPLETE V1.1 SCHEMAS")

for name in SCHEMAS:
    path = ROOT / "schemas/v1.1_v0.2" / name
    section(name)

    if not path.exists():
        add("ERROR: SCHEMA NOT FOUND")
        continue

    try:
        schema = json.loads(path.read_text(encoding="utf-8-sig"))
        add(json.dumps(schema, ensure_ascii=False, indent=2))
    except Exception as exc:
        add(f"SCHEMA PARSE ERROR: {exc}")

# 2. Actual JSONL records
section("2. V1.0 AND V1.1 JSONL DATA INSPECTION")

for filename in DATA_FILES:
    path = ROOT / filename
    section(filename)

    if not path.exists():
        add("FILE NOT FOUND")
        continue

    add(f"File size: {path.stat().st_size:,} bytes")

    valid = 0
    invalid = 0

    try:
        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, raw in enumerate(f, 1):
                if not raw.strip():
                    continue

                try:
                    obj = json.loads(raw)
                    valid += 1

                    if valid <= 2:
                        add(f"--- VALID SAMPLE {valid}, LINE {line_no} ---")
                        add(json.dumps(
                            clipped(obj),
                            ensure_ascii=False,
                            indent=2
                        ))

                except json.JSONDecodeError as exc:
                    invalid += 1
                    if invalid <= 10:
                        add(
                            f"JSON ERROR line={line_no}, "
                            f"column={exc.colno}, "
                            f"message={exc.msg}"
                        )
                        add(f"Position: {exc.pos}")
                        add(repr(raw[max(0,exc.pos-100):exc.pos+150]))

        add(f"Valid records inspected: {valid}")
        add(f"Invalid records inspected: {invalid}")

    except Exception as exc:
        add(f"FILE READ ERROR: {repr(exc)}")

# 3. Manifest
section("3. V1.1 BASE MANIFEST")

manifest = ROOT / "data/processed/v1_1/v1_1_base_manifest.json"

if manifest.exists():
    try:
        obj = json.loads(manifest.read_text(encoding="utf-8-sig"))
        add(json.dumps(obj, ensure_ascii=False, indent=2))
    except Exception as exc:
        add(f"MANIFEST ERROR: {exc}")
else:
    add("MANIFEST NOT FOUND")

# 4. Existing Python scripts
section("4. EXISTING PIPELINE SCRIPT ANALYSIS")

for filename in SCRIPTS:
    path = ROOT / filename
    section(filename)

    if not path.exists():
        add("SCRIPT NOT FOUND")
        continue

    source = path.read_text(encoding="utf-8-sig")
    add(f"File size: {path.stat().st_size:,} bytes")

    try:
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(
                    f"FUNCTION line {node.lineno}: "
                    f"{ast.unparse(node.args)}"
                )
                add(f"    name={node.name}")

    except SyntaxError as exc:
        add(f"AST ERROR: {exc}")

    add("--- CLI ARGUMENT DEFINITIONS ---")

    for line_no, line in enumerate(source.splitlines(), 1):
        if "add_argument(" in line:
            add(f"Line {line_no}: {line.strip()}")

# 5. Data inventory
section("5. V1.1 DIRECTORY INVENTORY")

directory = ROOT / "data/processed/v1_1"

if directory.exists():
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            add(f"{path.relative_to(ROOT)} | {path.stat().st_size:,} bytes")

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(lines), encoding="utf-8")

print("=" * 65)
print("TangPoetry-RAG Preflight V2 completed")
print("=" * 65)
print(f"Report: {REPORT}")
print(f"Report size: {REPORT.stat().st_size:,} bytes")
print("JSONL errors, if any, are recorded individually.")
print("No source data was modified.")
