import json
import csv
import re
import unicodedata
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

ROOT = Path.cwd()
REPORTS = ROOT / "data/processed/v1_1/reports"
REPORTS.mkdir(parents=True, exist_ok=True)

INPUT = {
    "source": REPORTS / "m3_2_5_1_three_source_v2_20261214_193121.json",
    "review": REPORTS / "m3_2_5_4_preliminary_evidence_review_20261215_153506.json",
}

for name, path in INPUT.items():
    if not path.exists():
        raise FileNotFoundError(f"{name}: {path}")

source_report = json.loads(
    INPUT["source"].read_text(encoding="utf-8-sig")
)
review_report = json.loads(
    INPUT["review"].read_text(encoding="utf-8-sig")
)

SOURCE_ORDER = ["239", "712", "OpenQTS"]

EXPECTED = [
    "239_vs_712",
    "239_vs_OpenQTS",
    "712_vs_OpenQTS",
]

comparisons = source_report["comparisons"]
collection_meta = source_report["collection_counts"]

def nfc_compact(text):
    return unicodedata.normalize(
        "NFC", "".join(str(text).split())
    )

def nfkc_compact(text):
    return unicodedata.normalize(
        "NFKC", "".join(str(text).split())
    )

def node(source, poem_no):
    return (source, int(poem_no))

# --------------------------------------------------
# 1. Prepare review lookup
# --------------------------------------------------

review_lookup = {}

for item in review_report.get("candidates", []):
    key = (
        item.get("comparison"),
        int(item["poem_no_a"]),
        int(item["poem_no_b"])
    )
    review_lookup[key] = item

# --------------------------------------------------
# 2. Prepare graph and source text inventory
# --------------------------------------------------

parent = {}
source_texts = defaultdict(list)
edges = []
pairwise_checks = {}
pairwise_maps = {}

def find(x):
    if x not in parent:
        parent[x] = x
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

def add_text(n, text, origin):
    if text is None:
        return

    item = {
        "text": str(text),
        "origin": origin
    }

    if item not in source_texts[n]:
        source_texts[n].append(item)

# --------------------------------------------------
# 3. Process all three pairwise comparisons
# --------------------------------------------------

for comparison in EXPECTED:

    if comparison not in comparisons:
        raise KeyError(f"Missing comparison: {comparison}")

    comp = comparisons[comparison]
    source_a, source_b = comparison.split("_vs_")

    # Positional data are used only to inventory
    # source records, NOT to establish work identity.

    positional = comp.get("positional", [])

    for item in positional:
        p = int(item["poem_no"])

        na = node(source_a, p)
        nb = node(source_b, p)

        find(na)
        find(nb)

        add_text(na, item.get("text_a"),
                 comparison + ".positional")

        add_text(nb, item.get("text_b"),
                 comparison + ".positional")

    pair_edges = []

    for match_kind, field in [
        ("STRICT_MATCH", "strict_matches"),
        ("NEAR_MATCH", "near_matches"),
    ]:

        for item in comp.get(field, []):

            pa = int(item["poem_no_a"])
            pb = int(item["poem_no_b"])

            na = node(source_a, pa)
            nb = node(source_b, pb)

            find(na)
            find(nb)

            add_text(
                na, item.get("text_a"),
                comparison + "." + match_kind
            )

            add_text(
                nb, item.get("text_b"),
                comparison + "." + match_kind
            )

            review = review_lookup.get(
                (comparison, pa, pb), {}
            )

            edge = {
                "comparison": comparison,
                "match_kind": match_kind,
                "poem_no_a": pa,
                "poem_no_b": pb,
                "similarity": item.get("similarity"),
                "same_sequence": item.get("same_sequence"),
                "text_a": item.get("text_a"),
                "text_b": item.get("text_b"),
                "review_id": review.get("review_id"),
                "text_variation_screen": review.get(
                    "text_variation_screen"
                ),
                "author_attribution_screen": review.get(
                    "author_attribution_screen"
                ),
            }

            edges.append(edge)
            pair_edges.append(edge)

            union(na, nb)

    left = [e["poem_no_a"] for e in pair_edges]
    right = [e["poem_no_b"] for e in pair_edges]

    pairwise_checks[comparison] = {
        "strict_matches": len(comp.get("strict_matches", [])),
        "near_matches": len(comp.get("near_matches", [])),
        "total_edges": len(pair_edges),
        "unique_left": len(set(left)),
        "unique_right": len(set(right)),
        "left_duplicates": [
            k for k, v in Counter(left).items() if v > 1
        ],
        "right_duplicates": [
            k for k, v in Counter(right).items() if v > 1
        ],
        "positional_count": len(positional),
    }

    pairwise_maps[comparison] = {
        a: b
        for a, b in zip(left, right)
    }

# --------------------------------------------------
# 4. Validate pairwise mappings
# --------------------------------------------------

for comparison, check in pairwise_checks.items():

    check["bijective"] = (
        check["total_edges"] == 100
        and check["unique_left"] == 100
        and check["unique_right"] == 100
        and not check["left_duplicates"]
        and not check["right_duplicates"]
    )

# --------------------------------------------------
# 5. Check three-source cycle consistency
# --------------------------------------------------

m1 = pairwise_maps["239_vs_712"]
m2 = pairwise_maps["712_vs_OpenQTS"]
m3 = pairwise_maps["239_vs_OpenQTS"]

cycle_conflicts = []

if all(x["bijective"] for x in pairwise_checks.values()):

    for p239, p712 in m1.items():

        via_712 = m2.get(p712)
        direct = m3.get(p239)

        if via_712 != direct:

            cycle_conflicts.append({
                "poem_239": p239,
                "poem_712": p712,
                "openqts_via_712": via_712,
                "openqts_direct": direct
            })

# --------------------------------------------------
# 6. Build connected components
# --------------------------------------------------

groups = defaultdict(list)

for n in list(parent):
    groups[find(n)].append(n)

components = []

for members in groups.values():

    by_source = defaultdict(list)

    for src, p in members:
        by_source[src].append(p)

    source_collision = any(
        len(by_source[src]) > 1
        for src in SOURCE_ORDER
    )

    missing_sources = [
        src for src in SOURCE_ORDER
        if not by_source[src]
    ]

    cycle_nodes = set()

    for conflict in cycle_conflicts:
        cycle_nodes.update([
            ("239", conflict["poem_239"]),
            ("712", conflict["poem_712"]),
        ])

        if conflict["openqts_direct"] is not None:
            cycle_nodes.add(
                ("OpenQTS", conflict["openqts_direct"])
            )

        if conflict["openqts_via_712"] is not None:
            cycle_nodes.add(
                ("OpenQTS", conflict["openqts_via_712"])
            )

    has_cycle_conflict = any(
        n in cycle_nodes for n in members
    )

    source_items = {}
    integrity_errors = []

    for src in SOURCE_ORDER:

        numbers = sorted(by_source[src])

        values = []

        for p in numbers:

            n = node(src, p)
            variants = source_texts.get(n, [])

            unique_texts = sorted(set(
                nfc_compact(x["text"])
                for x in variants
            ))

            integrity = (
                "PASS" if len(unique_texts) <= 1
                else "MISMATCH"
            )

            if integrity == "MISMATCH":
                integrity_errors.append({
                    "source": src,
                    "poem_no": p,
                    "variants": variants
                })

            raw_text = (
                variants[0]["text"]
                if variants else ""
            )

            meta = collection_meta.get(src, {})

            values.append({
                "poem_no": p,
                "author_as_recorded": meta.get("author"),
                "source_file": meta.get("source"),
                "source_dataset_id": (
                    "openqts" if src == "OpenQTS"
                    else "chinese_poetry_b2"
                ),
                "text": raw_text,
                "text_integrity": integrity,
                "text_context_count": len(variants),
                "text_variants": variants
            })

        source_items[src] = values

    texts = [
        source_items[src][0]["text"]
        for src in SOURCE_ORDER
        if len(source_items[src]) == 1
        and source_items[src][0]["text"]
    ]

    if len(texts) == 3:

        nfc_equal = (
            len({nfc_compact(x) for x in texts}) == 1
        )

        nfkc_equal = (
            len({nfkc_compact(x) for x in texts}) == 1
        )

        if nfc_equal:
            text_relation = "IDENTICAL_AFTER_NFC_WHITESPACE"
        elif nfkc_equal:
            text_relation = "NFKC_ONLY_EQUAL"
        else:
            text_relation = "TEXT_VARIANT_UNRESOLVED"

    else:
        nfc_equal = False
        nfkc_equal = False
        text_relation = "INCOMPLETE_TEXT"

    authors = sorted(set(
        collection_meta.get(src, {}).get("author", "")
        for src in SOURCE_ORDER
    ))

    if source_collision:
        status = "SOURCE_COLLISION"
    elif missing_sources:
        status = "INCOMPLETE_COMPONENT"
    elif has_cycle_conflict:
        status = "PAIRWISE_CYCLE_CONFLICT"
    elif integrity_errors:
        status = "SOURCE_TEXT_CONTEXT_MISMATCH"
    else:
        status = "PROVISIONAL_TRI_SOURCE_ALIGNMENT"

    components.append({
        "status": status,
        "members": [
            {"source": src, "poem_no": p}
            for src, p in sorted(members)
        ],
        "source_items": source_items,
        "missing_sources": missing_sources,
        "source_collision": source_collision,
        "cycle_conflict": has_cycle_conflict,
        "source_text_integrity_errors": integrity_errors,
        "text_relation": text_relation,
        "nfc_equal": nfc_equal,
        "nfkc_equal": nfkc_equal,
        "recorded_authors": authors,
        "author_attribution_disputed": len(authors) > 1,
    })

components.sort(
    key=lambda x: (
        min(
            [
                y["poem_no"]
                for y in x["source_items"]["239"]
            ] or [999999]
        ),
        str(x["members"])
    )
)

for i, item in enumerate(components, 1):
    item["group_id"] = f"M3255-{i:03d}"

# --------------------------------------------------
# 7. Global summary
# --------------------------------------------------

source_node_counts = {
    src: len({
        n for n in parent if n[0] == src
    })
    for src in SOURCE_ORDER
}

status_counts = Counter(
    x["status"] for x in components
)

pairwise_pass = all(
    x["bijective"] for x in pairwise_checks.values()
)

structural_pass = (
    pairwise_pass
    and len(cycle_conflicts) == 0
    and len(components) == 100
    and all(
        x["status"] == "PROVISIONAL_TRI_SOURCE_ALIGNMENT"
        for x in components
    )
    and all(v == 100 for v in source_node_counts.values())
)

now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

prefix = "m3_2_5_5_trisource_crosswalk_" + stamp

json_path = REPORTS / (prefix + ".json")
csv_path = REPORTS / (prefix + ".csv")
edge_path = REPORTS / (prefix + "_edges.csv")
md_path = REPORTS / (prefix + ".md")

report = {
    "report_type": "M3.2.5.5 Three-source Provisional Crosswalk",
    "generated_at": now.isoformat(),
    "input_report": str(INPUT["source"]),
    "review_report": str(INPUT["review"]),
    "source_instances": collection_meta,
    "source_independence": "NOT_ESTABLISHED",
    "simplified_traditional_conversion_applied": False,
    "original_source_texts_preserved": True,
    "automatic_author_decisions": False,
    "automatic_work_merging": False,
    "human_review_completed": False,
    "structural_status": (
        "STRUCTURAL_CROSSWALK_PASS"
        if structural_pass else "REVIEW_REQUIRED"
    ),
    "source_node_counts": source_node_counts,
    "pairwise_checks": pairwise_checks,
    "cycle_conflicts": cycle_conflicts,
    "component_status_counts": dict(status_counts),
    "component_count": len(components),
    "pairwise_edge_count": len(edges),
    "components": components,
    "pairwise_edges": edges,
}

json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

# --------------------------------------------------
# 8. Export full crosswalk CSV
# --------------------------------------------------

fields = [
    "group_id", "status",
    "239_poem_no", "239_author", "239_text",
    "712_poem_no", "712_author", "712_text",
    "OpenQTS_poem_no", "OpenQTS_author", "OpenQTS_text",
    "text_relation", "nfc_equal", "nfkc_equal",
    "author_attribution_disputed",
    "missing_sources", "source_collision",
    "cycle_conflict",
]

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for item in components:

        row = {
            "group_id": item["group_id"],
            "status": item["status"],
            "text_relation": item["text_relation"],
            "nfc_equal": item["nfc_equal"],
            "nfkc_equal": item["nfkc_equal"],
            "author_attribution_disputed":
                item["author_attribution_disputed"],
            "missing_sources": json.dumps(
                item["missing_sources"],
                ensure_ascii=False
            ),
            "source_collision": item["source_collision"],
            "cycle_conflict": item["cycle_conflict"],
        }

        for src in SOURCE_ORDER:

            values = item["source_items"][src]

            if len(values) == 1:
                value = values[0]
                row[src + "_poem_no"] = value["poem_no"]
                row[src + "_author"] = value["author_as_recorded"]
                row[src + "_text"] = value["text"]
            else:
                row[src + "_poem_no"] = json.dumps(
                    [x["poem_no"] for x in values]
                )

        writer.writerow(row)

# --------------------------------------------------
# 9. Export pairwise evidence CSV
# --------------------------------------------------

edge_fields = [
    "comparison", "match_kind",
    "poem_no_a", "poem_no_b",
    "similarity", "same_sequence",
    "review_id", "text_variation_screen",
    "author_attribution_screen",
    "text_a", "text_b",
]

with edge_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=edge_fields
    )
    writer.writeheader()
    writer.writerows(edges)

# --------------------------------------------------
# 10. Markdown report
# --------------------------------------------------

lines = [
    "# M3.2.5.5 Three-source Provisional Crosswalk",
    "",
    f"- Generated: {now.isoformat()}",
    f"- Structural status: {report['structural_status']}",
    f"- Components: {len(components)}",
    f"- Pairwise edges: {len(edges)}",
    f"- Source independence: NOT ESTABLISHED",
    f"- Automatic work merging: NONE",
    f"- Automatic author decisions: NONE",
    f"- Original source text modification: NONE",
    "",
    "## 1. Source inventory",
    "",
    "| Source | Author recorded | Dataset | Source count |",
    "|---|---|---|---:|",
]

for src in SOURCE_ORDER:
    meta = collection_meta.get(src, {})
    dataset = (
        "openqts" if src == "OpenQTS"
        else "chinese_poetry_b2"
    )
    lines.append(
        f"| {src} | {meta.get('author')} | "
        f"{dataset} | {source_node_counts[src]} |"
    )

lines += [
    "",
    "## 2. Pairwise checks",
    "",
    "| Comparison | Strict | Near | Edges | Unique A | Unique B | Bijective |",
    "|---|---:|---:|---:|---:|---:|---|",
]

for name, check in pairwise_checks.items():
    lines.append(
        f"| {name} | {check['strict_matches']} | "
        f"{check['near_matches']} | {check['total_edges']} | "
        f"{check['unique_left']} | {check['unique_right']} | "
        f"{check['bijective']} |"
    )

lines += [
    "",
    "## 3. Component distribution",
    "",
]

for name, count in status_counts.items():
    lines.append(f"- {name}: {count}")

lines += [
    "",
    f"## 4. Three-source cycle conflicts: {len(cycle_conflicts)}",
    "",
]

for item in cycle_conflicts[:30]:
    lines.append(
        f"- 239#{item['poem_239']} -> "
        f"712#{item['poem_712']} -> "
        f"OpenQTS#{item['openqts_via_712']}; "
        f"direct={item['openqts_direct']}"
    )

lines += [
    "",
    "## 5. Interpretation and restrictions",
    "",
    "- Components are provisional correspondence groups, not confirmed work identities.",
    "- Source order is not used as an automatic work-matching rule.",
    "- NFC/NFKC are not simplified-traditional conversion.",
    "- All source-verbatim texts are preserved.",
    "- Author attribution remains unresolved.",
    "- No automatic merging or canonical author assignment.",
    "- Human evidence review remains required.",
    "",
]

md_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

# --------------------------------------------------
# 11. Console summary
# --------------------------------------------------

print("=" * 70)
print("M3.2.5.5 THREE-SOURCE CROSSWALK COMPLETED")
print("=" * 70)

print("Source nodes:", source_node_counts)
print("Pairwise edges:", len(edges))
print("Connected components:", len(components))
print("Pairwise checks:")

for name, check in pairwise_checks.items():
    print(name, json.dumps(check, ensure_ascii=False))

print("Cycle conflicts:", len(cycle_conflicts))
print("Component status:", dict(status_counts))
print("Structural status:", report["structural_status"])

print("\nOUTPUT FILES")
print("JSON:", json_path)
print("CSV:", csv_path)
print("Edges CSV:", edge_path)
print("Markdown:", md_path)

print("\nOriginal V1.0/V1.1 source files: NOT MODIFIED")
print("Automatic author decisions: NONE")
print("Automatic work merging: NONE")
print("Simplified/traditional conversion: NONE")
print("=" * 70)
