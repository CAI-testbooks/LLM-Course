import json
import hashlib
from pathlib import Path
from datetime import datetime

ROOT = Path.cwd()

DIRS = {
    "v1.1": ROOT / "schemas/v1.1",
    "v1.1_v0.2": ROOT / "schemas/v1.1_v0.2",
}

DATA = ROOT / "data/processed/v1_1"

TARGETS = [
    "text_segments",
    "segmentation_decisions",
    "candidate_decisions",
    "candidate_memberships",
    "candidate_relations",
    "work_entities",
    "work_versions",
    "work_version_text_links",
    "collection_memberships",
    "work_relations",
    "author_entities",
    "author_names",
    "author_name_entity_links",
    "attribution_assertions",
    "title_assertions",
    "evidence",
    "normalization_profiles",
    "normalization_rules",
    "normalization_results",
]

lines = []

def add(s=""):
    lines.append(str(s))

def section(s):
    add()
    add("=" * 75)
    add(s)
    add("=" * 75)

def type_desc(obj):
    if not isinstance(obj, dict):
        return str(obj)

    result = obj.get("type", "object")

    if isinstance(result, list):
        result = "|".join(result)

    if "$ref" in obj:
        result += " REF=" + obj["$ref"]

    if "enum" in obj:
        result += " ENUM=" + str(obj["enum"])

    if "items" in obj:
        result += " ITEMS=" + type_desc(obj["items"])

    return result

schemas = {}

section("1. SCHEMA DIRECTORY COMPARISON")

for version, directory in DIRS.items():
    schemas[version] = {}

    if not directory.exists():
        add(f"{version}: DIRECTORY MISSING")
        continue

    for path in sorted(directory.glob("*.schema.json")):
        try:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
            schemas[version][path.name] = obj
        except Exception as exc:
            add(f"PARSE ERROR: {path.name}: {exc}")

all_names = sorted(
    set(schemas["v1.1"]) |
    set(schemas["v1.1_v0.2"])
)

for name in all_names:
    a = schemas["v1.1"].get(name)
    b = schemas["v1.1_v0.2"].get(name)

    if a is None:
        status = "ONLY_IN_V1.1_V0.2"
    elif b is None:
        status = "ONLY_IN_V1.1"
    else:
        same = json.dumps(
            a, sort_keys=True, ensure_ascii=False
        ) == json.dumps(
            b, sort_keys=True, ensure_ascii=False
        )
        status = "IDENTICAL" if same else "DIFFERENT"

    add(f"{name}: {status}")

section("2. IMPORTANT SCHEMA FIELD DEFINITIONS")

for name in TARGETS:
    filename = name + ".schema.json"

    add()
    add("--- " + filename + " ---")

    for version in ("v1.1", "v1.1_v0.2"):
        obj = schemas[version].get(filename)

        if obj is None:
            add(f"[{version}] NOT FOUND")
            continue

        add(f"[{version}]")
        add("title: " + str(obj.get("title", "")))
        add("schema_version: " + str(obj.get("schema_version", "")))
        add("type: " + str(obj.get("type", "")))
        add("required: " + json.dumps(
            obj.get("required", []), ensure_ascii=False
        ))

        props = obj.get("properties", {})

        for key, value in props.items():
            desc = type_desc(value)
            description = value.get("description", "")

            if description:
                desc += " | " + str(description)[:100]

            add(f"  {key}: {desc}")

        add("additionalProperties: " + str(
            obj.get("additionalProperties", "UNSPECIFIED")
        ))

        defs = obj.get("$defs", obj.get("definitions", {}))
        if defs:
            add("definitions: " + ", ".join(defs.keys()))

section("3. CURRENT V1.1 DATA INVENTORY")

for name in TARGETS:
    filename = name + ".jsonl"
    matches = list(DATA.rglob(filename))

    if not matches:
        add(f"{filename}: NOT GENERATED")
        continue

    for path in matches:
        count = 0
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    count += 1

        add(
            f"{path.relative_to(ROOT)} | "
            f"records={count} | "
            f"bytes={path.stat().st_size}"
        )

section("4. FINAL SUMMARY")

add("v1.1 schema count: " + str(len(schemas["v1.1"])))
add("v1.1_v0.2 schema count: " + str(len(schemas["v1.1_v0.2"])))
add("Compared schemas: " + str(len(all_names)))
add("Targeted schemas: " + str(len(TARGETS)))
add("Generated at: " + datetime.now().astimezone().isoformat())
add("READ ONLY: True")

report_dir = DATA / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

report = report_dir / "m3_3_schema_preflight.txt"
report.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print("\nREPORT:", report)
print("SOURCE DATA MODIFIED: NO")
print("SCHEMAS MODIFIED: NO")
