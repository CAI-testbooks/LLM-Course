import json
import csv
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

root = Path.cwd()
report_dir = root / "data/processed/v1_1/reports"

files = sorted(
    report_dir.glob("m3_2_5_5_trisource_crosswalk_*.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not files:
    raise FileNotFoundError("M3.2.5.5 report not found.")

source_file = files[0]
r = json.loads(source_file.read_text(encoding="utf-8-sig"))

errors = []
warnings = []

sources = ["239", "712", "OpenQTS"]
components = r["components"]
edges = r["pairwise_edges"]

# 1. Component validation
coverage = defaultdict(list)
text_relations = Counter()
author_patterns = Counter()
review_rows = []

for c in components:

    members = c["members"]
    member_sources = [x["source"] for x in members]

    if len(members) != 3:
        errors.append(
            f"{c['group_id']}: member count != 3"
        )

    if sorted(member_sources) != sorted(sources):
        errors.append(
            f"{c['group_id']}: source membership incorrect"
        )

    text_relations[c["text_relation"]] += 1

    authors = c.get("recorded_authors", [])
    author_patterns[" / ".join(authors)] += 1

    row = {
        "group_id": c["group_id"],
        "status": c["status"],
        "text_relation": c["text_relation"],
        "author_attribution_disputed":
            c["author_attribution_disputed"],
        "text_review_required":
            c["text_relation"] !=
            "IDENTICAL_AFTER_NFC_WHITESPACE",
        "source_integrity_errors":
            len(c.get("source_text_integrity_errors", [])),
        "recorded_authors": " / ".join(authors),
    }

    for src in sources:

        items = c["source_items"].get(src, [])

        if len(items) != 1:
            errors.append(
                f"{c['group_id']}: {src} count != 1"
            )
            continue

        item = items[0]
        p = int(item["poem_no"])

        coverage[src].append(p)

        if item["text_integrity"] != "PASS":
            errors.append(
                f"{c['group_id']}: {src} text integrity failed"
            )

        if not item["text"].strip():
            errors.append(
                f"{c['group_id']}: {src} text empty"
            )

        row[src + "_poem_no"] = p
        row[src + "_author"] = item["author_as_recorded"]
        row[src + "_text"] = item["text"]

    review_rows.append(row)

# 2. Source coverage
for src in sources:
    actual = sorted(coverage[src])
    expected = list(range(1, 101))

    if actual != expected:
        errors.append(
            f"{src}: source coverage is not 1..100"
        )

# 3. Rebuild pairwise maps independently
pair_maps = defaultdict(dict)
pair_counts = Counter()

for e in edges:

    comp = e["comparison"]
    a, b = comp.split("_vs_")

    pa = int(e["poem_no_a"])
    pb = int(e["poem_no_b"])

    if pa in pair_maps[comp]:
        errors.append(f"{comp}: duplicate left endpoint {pa}")

    pair_maps[comp][pa] = pb
    pair_counts[comp] += 1

for comp in [
    "239_vs_712",
    "239_vs_OpenQTS",
    "712_vs_OpenQTS"
]:
    mapping = pair_maps[comp]

    if len(mapping) != 100:
        errors.append(f"{comp}: edge count != 100")

    if len(set(mapping.values())) != 100:
        errors.append(f"{comp}: duplicate right endpoint")

# 4. Recompute three-source cycles
cycle_conflicts = []

m1 = pair_maps["239_vs_712"]
m2 = pair_maps["712_vs_OpenQTS"]
m3 = pair_maps["239_vs_OpenQTS"]

for p239, p712 in m1.items():

    indirect = m2.get(p712)
    direct = m3.get(p239)

    if indirect != direct:
        cycle_conflicts.append({
            "239": p239,
            "712": p712,
            "indirect_OpenQTS": indirect,
            "direct_OpenQTS": direct
        })

if cycle_conflicts:
    errors.append("Three-source cycle conflicts detected.")

# 5. Component and edge counts
if len(components) != 100:
    errors.append("Component count != 100")

if len(edges) != 300:
    errors.append("Edge count != 300")

if any(
    c["status"] != "PROVISIONAL_TRI_SOURCE_ALIGNMENT"
    for c in components
):
    warnings.append("Some components require structural review.")

# 6. Build reports
now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

prefix = "m3_2_5_6_independent_audit_" + stamp

json_path = report_dir / (prefix + ".json")
csv_path = report_dir / (prefix + "_review_queue.csv")
md_path = report_dir / (prefix + ".md")

text_review_count = sum(
    x["text_review_required"] for x in review_rows
)

author_review_count = sum(
    x["author_attribution_disputed"] for x in review_rows
)

summary = {
    "source_report": source_file.name,
    "generated_at": now.isoformat(),
    "components": len(components),
    "edges": len(edges),
    "source_coverage": {
        src: len(coverage[src]) for src in sources
    },
    "pairwise_edges": dict(pair_counts),
    "cycle_conflicts": len(cycle_conflicts),
    "text_relation_distribution": dict(text_relations),
    "author_pattern_distribution": dict(author_patterns),
    "text_review_required": text_review_count,
    "author_review_required": author_review_count,
    "errors": len(errors),
    "warnings": len(warnings),
    "status": "PASSED" if not errors else "FAILED",
    "original_source_files_modified": False,
    "automatic_author_decisions": False,
    "automatic_work_merging": False
}

result = {
    "report_type": "M3.2.5.6 Independent Crosswalk Audit",
    "summary": summary,
    "errors": errors,
    "warnings": warnings,
    "cycle_conflicts": cycle_conflicts,
    "components": components
}

json_path.write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

fields = list(review_rows[0].keys()) if review_rows else []

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(review_rows)

md = [
    "# M3.2.5.6 Independent Crosswalk Audit",
    "",
    f"- Status: {summary['status']}",
    f"- Components: {summary['components']}",
    f"- Edges: {summary['edges']}",
    f"- Cycle conflicts: {summary['cycle_conflicts']}",
    f"- Text review required: {text_review_count}",
    f"- Author review required: {author_review_count}",
    f"- Errors: {len(errors)}",
    f"- Warnings: {len(warnings)}",
    "",
    "## Text relation distribution",
]

for k, v in text_relations.items():
    md.append(f"- {k}: {v}")

md += ["", "## Author distribution"]

for k, v in author_patterns.items():
    md.append(f"- {k}: {v}")

md += ["", "## Errors"]

md.extend([f"- {x}" for x in errors] or ["- None"])

md += ["", "## Warnings"]
md.extend([f"- {x}" for x in warnings] or ["- None"])

md_path.write_text("\n".join(md), encoding="utf-8")

print("=" * 65)
print("M3.2.5.6 INDEPENDENT AUDIT")
print("=" * 65)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\nJSON:", json_path)
print("CSV:", csv_path)
print("Markdown:", md_path)
print("\nErrors:")
for x in errors:
    print("-", x)
print("=" * 65)

if errors:
    raise SystemExit(1)
