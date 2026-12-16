"""Create a read-only manual-review queue for unusual B2 Tang-poetry records.

Run from repository root:
    python scripts\inspect_tang_poetry_candidates.py

No source JSON is changed. The output is a review aid, not an automatic classifier.
"""
import json
import re
from pathlib import Path

SOURCE_DIR = Path("data/raw/chinese-poetry/御定全唐詩/json")
ANALYSIS_FILE = Path("data/processed/tang_poetry_structure_analysis.json")
OUT_JSON = Path("data/processed/tang_poetry_manual_review.json")
OUT_MD = Path("data/processed/tang_poetry_manual_review.md")

GROUP_RE = re.compile(r"[零〇一二两三四五六七八九十百千]+首")


def clean(value):
    return " ".join(str(value or "").split())


def short(value, limit=180):
    value = clean(value)
    return value if len(value) <= limit else value[:limit] + "…"


def main():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"B2 source directory not found: {SOURCE_DIR}")

    files = sorted(SOURCE_DIR.glob("[0-9][0-9][0-9].json"))
    if len(files) != 900:
        print(f"WARNING: expected 900 volume files, found {len(files)}")

    long_records = []
    extreme_records = []
    group_candidates = []
    total_records = 0
    paragraph_distribution = {}

    for path in files:
        with path.open("r", encoding="utf-8-sig") as f:
            rows = json.load(f)
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            total_records += 1
            value = row.get("paragraphs")
            paragraphs = value if isinstance(value, list) else (
                [value] if isinstance(value, str) and value.strip() else []
            )
            count = len(paragraphs)
            paragraph_distribution[count] = paragraph_distribution.get(count, 0) + 1

            item = {
                "volume_file": path.name,
                "record_index": index,
                "volume": row.get("volume"),
                "no#": row.get("no#"),
                "title": row.get("title"),
                "author": row.get("author"),
                "paragraph_count": count,
                "first_paragraphs": [short(x) for x in paragraphs[:3]],
                "last_paragraphs": [short(x) for x in paragraphs[-2:]],
                "notes_count": len(row.get("notes", []))
                    if isinstance(row.get("notes"), list) else None,
                "biography_length": len(clean(row.get("biography"))),
                "review_status": "unreviewed; do not infer poem count from paragraph count"
            }

            if count >= 20:
                long_records.append(item)
            if count >= 50:
                extreme_records.append(item)
            if GROUP_RE.search(clean(row.get("title"))):
                group_candidates.append(item)

    long_records.sort(key=lambda x: x["paragraph_count"], reverse=True)
    extreme_records.sort(key=lambda x: x["paragraph_count"], reverse=True)
    group_candidates.sort(key=lambda x: x["paragraph_count"], reverse=True)

    cross_source = []
    if ANALYSIS_FILE.exists():
        with ANALYSIS_FILE.open("r", encoding="utf-8-sig") as f:
            analysis = json.load(f)
        cross_source = analysis.get("cross_source_group_title_clues", [])

    report = {
        "read_only": True,
        "source_dir": str(SOURCE_DIR).replace("\\", "/"),
        "volume_file_count": len(files),
        "record_count": total_records,
        "paragraph_item_count_distribution": {
            str(k): v for k, v in sorted(paragraph_distribution.items())
        },
        "records_with_20_or_more_paragraph_items": len(long_records),
        "records_with_50_or_more_paragraph_items": len(extreme_records),
        "records_with_100_or_more_paragraph_items": sum(
            1 for x in extreme_records if x["paragraph_count"] >= 100
        ),
        "long_records_top_100": long_records[:100],
        "extreme_records_all": extreme_records,
        "group_title_candidate_count": len(group_candidates),
        "group_title_candidates_top_100_by_paragraph_count": group_candidates[:100],
        "cross_source_group_title_clues": cross_source,
        "interpretation_warning": (
            "Paragraph array elements are source text segments, not independent poems. "
            "Long records and group-title patterns are manual-review candidates only."
        )
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    lines = [
        "# B2唐诗结构异常与组诗候选人工核验清单",
        "",
        f"- 卷次文件：{len(files):,}",
        f"- 记录数：{total_records:,}",
        f"- 正文元素数分布：{json.dumps(report['paragraph_item_count_distribution'], ensure_ascii=False)}",
        f"- 正文元素不少于20个的记录：{len(long_records):,}",
        f"- 正文元素不少于50个的记录：{len(extreme_records):,}",
        f"- 正文元素不少于100个的记录：{report['records_with_100_or_more_paragraph_items']:,}",
        f"- 题名组诗候选：{len(group_candidates):,}",
        f"- 跨源组诗题名线索：{len(cross_source):,}",
        "",
        "## 正文元素不少于50个的记录",
        "",
    ]
    for x in extreme_records:
        lines.extend([
            f"### {x['title']}（{x['author']}）",
            f"- 来源：{x['volume_file']}，{x['volume']}，no#={x['no#']}，记录索引={x['record_index']}",
            f"- 正文元素数：{x['paragraph_count']}",
            f"- 开头样本：{' / '.join(x['first_paragraphs'])}",
            f"- 结尾样本：{' / '.join(x['last_paragraphs'])}",
            ""
        ])
    lines.extend([
        "## 核验原则",
        "",
        "- 正文数组元素不等于独立诗歌。",
        "- 题名中的“二首”“十首”等只构成组诗候选，不自动拆分。",
        "- 所有候选均需结合原始卷次、编号、题名、作者、注释及权威底本核验。",
        "- 本程序只读源数据，不修改、不删除、不合并任何原始记录。",
        ""
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("B2 manual-review candidate extraction completed (read-only).")
    print(f"Volume files / records: {len(files)} / {total_records:,}")
    print(f"Records with >=20 paragraph items: {len(long_records)}")
    print(f"Records with >=50 paragraph items: {len(extreme_records)}")
    print(f"Records with >=100 paragraph items: {report['records_with_100_or_more_paragraph_items']}")
    print(f"Group-title candidates: {len(group_candidates)}")
    print(f"Cross-source title clues: {len(cross_source)}")
    print("\nTop 20 longest records:")
    for x in extreme_records[:20]:
        print(
            f"- {x['paragraph_count']:>4} | {x['volume_file']} | "
            f"{x['title']} | {x['author']} | no#={x['no#']}"
        )
    print(f"\nJSON: {OUT_JSON}")
    print(f"Markdown: {OUT_MD}")
    print("No source files were changed.")


if __name__ == "__main__":
    main()
