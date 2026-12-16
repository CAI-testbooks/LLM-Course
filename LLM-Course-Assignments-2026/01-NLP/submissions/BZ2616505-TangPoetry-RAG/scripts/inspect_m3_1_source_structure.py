import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path.cwd()
OUT = ROOT / "data/processed/v1_1/reports"

FILES = {
    "source_datasets": "data/processed/v1/source_datasets.jsonl",
    "source_records": "data/processed/v1/source_records.jsonl",
    "source_occurrences": "data/processed/v1/source_occurrences.jsonl",
    "text_versions": "data/processed/v1/text_versions.jsonl",
    "work_candidates": "data/processed/v1/work_candidates.jsonl",
}

CATEGORY_KEYS = {
    "schema_version", "occurrence_kind", "segmentation_status",
    "version_kind", "record_type", "source_format",
    "language", "period", "collection_type", "source_type"
}

TEXT_TERMS = (
    "text", "content", "poem", "body", "preface",
    "note", "comment", "paragraph", "title",
    "author", "translation"
)

def clip(obj):
    if isinstance(obj, str):
        return obj[:300] + ("..." if len(obj) > 300 else "")
    if isinstance(obj, list):
        return [clip(x) for x in obj[:4]]
    if isinstance(obj, dict):
        return {k: clip(v) for k, v in list(obj.items())[:40]}
    return obj

def kind(v):
    if v is None: return "null"
    if isinstance(v, bool): return "boolean"
    if isinstance(v, int): return "integer"
    if isinstance(v, float): return "number"
    if isinstance(v, str): return "string"
    if isinstance(v, list): return "array"
    if isinstance(v, dict): return "object"
    return type(v).__name__

def new_stats():
    return {
        "records": 0,
        "invalid": [],
        "fields": Counter(),
        "types": defaultdict(Counter),
        "categories": defaultdict(Counter),
        "arrays": defaultdict(list),
        "texts": defaultdict(lambda: {
            "count": 0, "chars": 0,
            "min": None, "max": 0, "samples": []
        }),
        "samples": []
    }

reports = {}
record_to_dataset = {}
occurrence_to_record = {}
dataset_names = {}

def scan(logical, relative):
    path = ROOT / relative
    s = new_stats()

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, raw in enumerate(f, 1):
            if not raw.strip():
                continue

            try:
                obj = json.loads(raw)
            except Exception as exc:
                s["invalid"].append({
                    "line": line_no,
                    "error": str(exc)
                })
                continue

            s["records"] += 1

            if len(s["samples"]) < 3:
                s["samples"].append(clip(obj))

            if logical == "source_datasets":
                dsid = obj.get("source_dataset_id")
                if dsid:
                    for key in ("dataset_name", "name", "title",
                                "source_name", "source_label"):
                        if obj.get(key):
                            dataset_names[dsid] = str(obj[key])
                            break

            if logical == "source_records":
                rid = obj.get("source_record_id")
                dsid = obj.get("source_dataset_id")
                if rid and dsid:
                    record_to_dataset[rid] = dsid

            if logical == "source_occurrences":
                oid = obj.get("source_occurrence_id")
                rid = obj.get("source_record_id")
                if oid and rid:
                    occurrence_to_record[oid] = rid

            def walk(value, prefix=""):
                key = prefix.rsplit(".", 1)[-1].replace("[]", "")
                s["fields"][prefix] += 1
                t = kind(value)
                s["types"][prefix][t] += 1

                if isinstance(value, dict):
                    for k, v in value.items():
                        walk(v, f"{prefix}.{k}" if prefix else k)

                elif isinstance(value, list):
                    s["arrays"][prefix].append(len(value))
                    for item in value:
                        if isinstance(item, (dict, list)):
                            walk(item, prefix + "[]")
                        else:
                            s["types"][prefix + "[]"][kind(item)] += 1

                elif isinstance(value, str):
                    if key.lower() in CATEGORY_KEYS:
                        s["categories"][prefix][value[:120]] += 1

                    if any(term in key.lower() for term in TEXT_TERMS):
                        stat = s["texts"][prefix]
                        n = len(value)
                        stat["count"] += 1
                        stat["chars"] += n
                        stat["min"] = n if stat["min"] is None else min(stat["min"], n)
                        stat["max"] = max(stat["max"], n)
                        if n and len(stat["samples"]) < 3:
                            stat["samples"].append(value[:180])

            walk(obj)

    reports[logical] = s

    print(f"{logical:22} records={s['records']:,} "
          f"invalid={len(s['invalid'])}")

for logical, relative in FILES.items():
    scan(logical, relative)

# Cross-file source distribution
source_distribution = defaultdict(Counter)

for rid, dsid in record_to_dataset.items():
    source_distribution[dsid]["source_records"] += 1

for oid, rid in occurrence_to_record.items():
    dsid = record_to_dataset.get(rid)
    if dsid:
        source_distribution[dsid]["source_occurrences"] += 1

text_file = ROOT / FILES["text_versions"]
with text_file.open("r", encoding="utf-8-sig") as f:
    for raw in f:
        if not raw.strip():
            continue
        obj = json.loads(raw)
        rid = occurrence_to_record.get(obj.get("source_occurrence_id"))
        dsid = record_to_dataset.get(rid)
        if dsid:
            source_distribution[dsid]["text_versions"] += 1

result = {
    "project": "TangPoetry-RAG",
    "stage": "M3.1 Source Structure Inventory",
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "read_only": True,
    "files": {},
    "source_distribution": {},
}

for logical, s in reports.items():
    result["files"][logical] = {
        "records": s["records"],
        "invalid_json": s["invalid"],
        "field_occurrence_counts": dict(s["fields"]),
        "field_types": {
            k: dict(v) for k, v in s["types"].items()
        },
        "category_distributions": {
            k: dict(v.most_common(30))
            for k, v in s["categories"].items()
        },
        "array_lengths": {
            k: {
                "count": len(v),
                "min": min(v) if v else 0,
                "max": max(v) if v else 0,
                "avg": round(sum(v)/len(v), 2) if v else 0
            }
            for k, v in s["arrays"].items()
        },
        "text_statistics": {
            k: v for k, v in s["texts"].items()
        },
        "samples": s["samples"]
    }

for dsid, counts in source_distribution.items():
    result["source_distribution"][dsid] = {
        "name": dataset_names.get(dsid, "UNKNOWN"),
        **dict(counts)
    }

OUT.mkdir(parents=True, exist_ok=True)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
json_path = OUT / f"m3_1_source_inventory_{stamp}.json"
md_path = OUT / f"m3_1_source_inventory_{stamp}.md"

json_path.write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

lines = [
    "# TangPoetry-RAG M3.1 Source Structure Inventory",
    "",
    f"Generated: {result['generated_at']}",
    "",
    "## 1. File Summary",
    "",
    "| File | Records | Invalid JSON |",
    "|---|---:|---:|"
]

for name, s in reports.items():
    lines.append(
        f"| {name} | {s['records']:,} | {len(s['invalid'])} |"
    )

lines += [
    "",
    "## 2. Source Distribution",
    "",
    "| Dataset ID | Dataset Name | Records | Occurrences | Text Versions |",
    "|---|---|---:|---:|---:|"
]

for dsid, counts in source_distribution.items():
    lines.append(
        f"| {dsid} | {dataset_names.get(dsid, 'UNKNOWN')} "
        f"| {counts['source_records']:,} "
        f"| {counts['source_occurrences']:,} "
        f"| {counts['text_versions']:,} |"
    )

for name, s in reports.items():
    lines += ["", f"## 3. {name}", "", "### Field Types", ""]
    lines.append("| Field | Types |")
    lines.append("|---|---|")
    for field, types in sorted(s["types"].items()):
        lines.append(
            f"| `{field}` | "
            f"{', '.join(f'{k}:{v}' for k,v in types.items())} |"
        )

    lines += ["", "### Category Distributions", ""]
    for field, values in s["categories"].items():
        lines.append(f"**{field}**")
        for value, count in values.most_common(20):
            lines.append(f"- {value}: {count:,}")

    lines += ["", "### Text Length Statistics", ""]
    for field, stat in s["texts"].items():
        lines.append(
            f"- `{field}`: count={stat['count']:,}, "
            f"min={stat['min']}, max={stat['max']}, "
            f"average={stat['chars']/stat['count']:.1f}"
            if stat["count"] else f"- `{field}`: 0"
        )

    lines += ["", "### Sample Records", ""]
    for i, sample in enumerate(s["samples"], 1):
        lines += [
            f"#### Sample {i}",
            "",
            "```json",
            json.dumps(sample, ensure_ascii=False, indent=2),
            "```",
            ""
        ]

md_path.write_text("\n".join(lines), encoding="utf-8")

total_invalid = sum(len(s["invalid"]) for s in reports.values())

print("\n" + "=" * 65)
print("M3.1 SOURCE INVENTORY COMPLETED")
print("=" * 65)
print(f"Total source records inspected: "
      f"{sum(s['records'] for s in reports.values()):,}")
print(f"JSON errors: {total_invalid}")
print(f"Markdown: {md_path}")
print(f"JSON: {json_path}")
print("Source data: READ-ONLY")
print("=" * 65)

if total_invalid:
    raise SystemExit(2)
