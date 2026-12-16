"""Read-only structure analysis for extracted Tang poetry datasets.

Run: python scripts\analyze_tang_poetry_structure.py

A paragraphs item is a text segment/stanza, not automatically a separate poem.
Group-title matches are candidates only; this script never splits or edits records.
"""
import json
import re
from collections import Counter
from pathlib import Path

B1 = Path("data/raw/chinese-poetry/全唐诗")
B2 = Path("data/raw/chinese-poetry/御定全唐詩/json")
OUT = Path("data/processed/tang_poetry_structure_analysis.json")
GROUP_RE = re.compile(r"[零〇一二两三四五六七八九十百千]+首")
PART_RE = re.compile(r"\s+([一二三四五六七八九十]+)$")


def load(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def clean(value):
    return " ".join(str(value or "").split())


def paras(record):
    value = record.get("paragraphs")
    if isinstance(value, list):
        return [clean(x) for x in value]
    return [clean(value)] if isinstance(value, str) and value.strip() else []


def main():
    b1_files = sorted(B1.glob("poet.tang.*.json"),
                      key=lambda p: int(re.search(r"\.(\d+)\.json$", p.name).group(1)))
    b2_files = sorted(B2.glob("[0-9][0-9][0-9].json"))
    if not b1_files or not b2_files:
        raise SystemExit("Extracted B1/B2 directories not found. Check data/raw/chinese-poetry.")

    b1_chunks, b1_missing_title, b1_empty = [], [], 0
    b1_group_bases = Counter()
    for path in b1_files:
        rows = load(path)
        b1_chunks.append({"file": path.name, "record_count": len(rows)})
        for i, row in enumerate(rows):
            title = clean(row.get("title"))
            if not title:
                b1_missing_title.append({"file": path.name, "index": i,
                                         "id": row.get("id"), "author": row.get("author")})
            if not paras(row):
                b1_empty += 1
            m = PART_RE.search(title)
            if m and GROUP_RE.search(title[:m.start()]):
                b1_group_bases[title[:m.start()].strip()] += 1

    b2_count = 0
    b2_authors = set()
    paragraph_dist = Counter()
    paragraph_items = 0
    multi_para = 0
    group_candidates = []
    missing_fields = Counter()
    empty_text = 0
    per_volume = []

    for path in b2_files:
        rows = load(path)
        per_volume.append({"file": path.name, "records": len(rows)})
        for i, row in enumerate(rows):
            b2_count += 1
            author = clean(row.get("author"))
            if author:
                b2_authors.add(author)
            for field in ("title", "author", "paragraphs", "volume", "no#"):
                v = row.get(field)
                if v is None or v == "" or v == []:
                    missing_fields[field] += 1
            p = paras(row)
            paragraph_dist[len(p)] += 1
            paragraph_items += len(p)
            multi_para += len(p) > 1
            empty_text += not bool(p)
            title = clean(row.get("title"))
            if GROUP_RE.search(title):
                group_candidates.append({
                    "volume_file": path.name, "record_index": i,
                    "volume": row.get("volume"), "no#": row.get("no#"),
                    "title": title, "author": author,
                    "paragraph_count": len(p), "notes": row.get("notes"),
                    "paragraph_preview": p[:5],
                    "paragraph_last": p[-1] if p else ""
                })

    b1_titles = {x["title"] for x in group_candidates}
    cross_matches = [
        {"title": title, "b1_split_records": b1_group_bases[title]}
        for title in sorted(b1_titles) if b1_group_bases[title]
    ]

    report = {
        "read_only": True,
        "note": "paragraphs items are text segments/stanzas, not automatically independent poems; group-title patterns are candidates only.",
        "b1": {
            "file_count": len(b1_files),
            "record_count": sum(x["record_count"] for x in b1_chunks),
            "non_1000_chunks": [x for x in b1_chunks if x["record_count"] != 1000],
            "nonfinal_excess_over_1000": sum(max(0, x["record_count"]-1000) for x in b1_chunks[:-1]),
            "nonfinal_shortfall_from_1000": sum(max(0, 1000-x["record_count"]) for x in b1_chunks[:-1]),
            "last_chunk_count": b1_chunks[-1]["record_count"],
            "missing_title_count": len(b1_missing_title),
            "missing_title_samples": b1_missing_title[:100],
            "empty_text_count": b1_empty,
            "chunk_counts": b1_chunks
        },
        "b2": {
            "volume_file_count": len(b2_files), "record_count": b2_count,
            "distinct_author_names": len(b2_authors),
            "paragraph_array_items": paragraph_items,
            "records_with_multiple_paragraph_items": multi_para,
            "paragraph_item_count_distribution": dict(sorted(paragraph_dist.items())),
            "missing_or_empty_fields": dict(missing_fields),
            "empty_text_count": empty_text,
            "group_title_candidate_count": len(group_candidates),
            "group_title_candidates": group_candidates,
            "per_volume_record_counts": per_volume
        },
        "cross_source_group_title_clues": cross_matches
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Read-only structure analysis completed.")
    print(f"B1 files/records: {len(b1_files)}/{report['b1']['record_count']:,}")
    print(f"B1 non-1000 chunks: {len(report['b1']['non_1000_chunks'])}")
    print(f"B1 missing titles/empty text: {len(b1_missing_title)}/{b1_empty}")
    print(f"B2 volumes/records: {len(b2_files)}/{b2_count:,}")
    print(f"B2 paragraph array items: {paragraph_items:,}")
    print(f"B2 multi-paragraph records: {multi_para:,}")
    print(f"B2 group-title candidates: {len(group_candidates)}")
    print(f"Cross-source group-title clues: {len(cross_matches)}")
    print(f"Report: {OUT}")
    print("No source files were changed.")


if __name__ == "__main__":
    main()
