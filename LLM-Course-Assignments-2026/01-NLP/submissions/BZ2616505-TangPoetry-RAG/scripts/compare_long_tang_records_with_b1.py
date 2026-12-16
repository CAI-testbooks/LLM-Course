"""Find exact-text links between B1 poems and long B2 records.

Run from repository root:
    python scripts\compare_long_tang_records_with_b1.py

This is a read-only candidate matcher. It does not merge, deduplicate, split,
or modify source records. A text match is evidence for manual review, not proof
that two records are the same canonical work.
"""
import json
import re
import unicodedata
from pathlib import Path

B1_DIR = Path("data/raw/chinese-poetry/全唐诗")
B2_DIR = Path("data/raw/chinese-poetry/御定全唐詩/json")
OUT_JSON = Path("data/processed/tang_b1_b2_long_record_matches.json")
OUT_MD = Path("data/processed/tang_b1_b2_long_record_matches.md")
B2_MIN_PARAGRAPHS = 50
MIN_NORMALIZED_LENGTH = 24


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def as_text(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return "".join(as_text(x) for x in value)
    return str(value)


def normalize(value):
    value = unicodedata.normalize("NFKC", as_text(value))
    return "".join(
        ch for ch in value
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def get_paragraphs(record):
    value = record.get("paragraphs")
    if isinstance(value, list):
        return [as_text(x) for x in value]
    if isinstance(value, str) and value.strip():
        return [value]
    return []


def segment_offsets(paragraphs):
    offsets = []
    cursor = 0
    normalized_parts = []
    for index, paragraph in enumerate(paragraphs):
        part = normalize(paragraph)
        start = cursor
        end = start + len(part)
        offsets.append({"index": index, "start": start, "end": end})
        normalized_parts.append(part)
        cursor = end
    return "".join(normalized_parts), offsets


def overlapping_segment_range(start, end, offsets):
    hits = [
        x["index"] for x in offsets
        if x["end"] > start and x["start"] < end
    ]
    if not hits:
        return None, None
    return hits[0] + 1, hits[-1] + 1


def main():
    if not B1_DIR.exists():
        raise FileNotFoundError(f"B1 directory not found: {B1_DIR}")
    if not B2_DIR.exists():
        raise FileNotFoundError(f"B2 directory not found: {B2_DIR}")

    b1_files = sorted(
        B1_DIR.glob("poet.tang.*.json"),
        key=lambda p: int(re.search(r"\.(\d+)\.json$", p.name).group(1))
    )
    b2_files = sorted(B2_DIR.glob("[0-9][0-9][0-9].json"))
    if not b1_files or not b2_files:
        raise RuntimeError("B1/B2 JSON files not found; check extraction paths.")

    b1_records = []
    for path in b1_files:
        rows = load_json(path)
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            paragraphs = get_paragraphs(row)
            normalized = normalize(paragraphs)
            if len(normalized) < MIN_NORMALIZED_LENGTH:
                continue
            b1_records.append({
                "file": path.name,
                "record_index": index,
                "id": row.get("id"),
                "title": row.get("title"),
                "author": row.get("author"),
                "paragraph_count": len(paragraphs),
                "normalized_text": normalized,
                "normalized_length": len(normalized),
            })

    matches = []
    b2_candidates = []
    for path in b2_files:
        rows = load_json(path)
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            paragraphs = get_paragraphs(row)
            if len(paragraphs) < B2_MIN_PARAGRAPHS:
                continue

            haystack, offsets = segment_offsets(paragraphs)
            candidate = {
                "volume_file": path.name,
                "record_index": index,
                "volume": row.get("volume"),
                "no#": row.get("no#"),
                "title": row.get("title"),
                "author": row.get("author"),
                "paragraph_count": len(paragraphs),
                "normalized_length": len(haystack),
                "b1_exact_match_count": 0,
            }

            for b1 in b1_records:
                start = haystack.find(b1["normalized_text"])
                if start < 0:
                    continue
                end = start + b1["normalized_length"]
                first_segment, last_segment = overlapping_segment_range(
                    start, end, offsets
                )
                matches.append({
                    "match_type": "exact normalized text substring",
                    "b1_file": b1["file"],
                    "b1_record_index": b1["record_index"],
                    "b1_id": b1["id"],
                    "b1_title": b1["title"],
                    "b1_author": b1["author"],
                    "b1_paragraph_count": b1["paragraph_count"],
                    "b1_normalized_length": b1["normalized_length"],
                    "b2_volume_file": path.name,
                    "b2_record_index": index,
                    "b2_volume": row.get("volume"),
                    "b2_no#": row.get("no#"),
                    "b2_title": row.get("title"),
                    "b2_author": row.get("author"),
                    "b2_paragraph_count": len(paragraphs),
                    "b2_first_overlapping_segment_1based": first_segment,
                    "b2_last_overlapping_segment_1based": last_segment,
                    "manual_review_required": True,
                })
                candidate["b1_exact_match_count"] += 1

            b2_candidates.append(candidate)

    matches.sort(
        key=lambda x: (
            x["b2_volume_file"], x["b2_record_index"],
            -x["b1_normalized_length"], x["b1_title"] or ""
        )
    )
    matched_b1 = {(x["b1_file"], x["b1_record_index"]) for x in matches}
    matched_b2 = {
        (x["b2_volume_file"], x["b2_record_index"]) for x in matches
    }
    b2_candidates.sort(
        key=lambda x: (-x["b1_exact_match_count"], -x["paragraph_count"])
    )

    report = {
        "read_only": True,
        "method": (
            "Normalize Unicode NFKC, remove whitespace and punctuation, then "
            "search each B1 full record text as an exact substring in B2 records "
            "with at least 50 paragraphs."
        ),
        "warning": (
            "Exact text substring matches are candidate links only. They do not "
            "prove canonical identity, complete poem boundaries, or version equivalence."
        ),
        "b1_files": len(b1_files),
        "b1_records_eligible_for_matching": len(b1_records),
        "b2_files": len(b2_files),
        "b2_long_record_threshold": B2_MIN_PARAGRAPHS,
        "b2_long_records_checked": len(b2_candidates),
        "exact_match_count": len(matches),
        "unique_b1_records_matched": len(matched_b1),
        "unique_b2_records_with_matches": len(matched_b2),
        "b2_candidates": b2_candidates,
        "matches": matches,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    lines = [
        "# B1与B2长记录正文精确匹配候选报告",
        "",
        f"- B1文件数：{len(b1_files):,}",
        f"- 参与匹配的B1记录：{len(b1_records):,}",
        f"- B2卷次文件数：{len(b2_files):,}",
        f"- B2长记录阈值：正文数组不少于{B2_MIN_PARAGRAPHS}个元素",
        f"- 检查的B2长记录：{len(b2_candidates):,}",
        f"- 精确文本匹配数：{len(matches):,}",
        f"- 匹配到的不同B1记录：{len(matched_b1):,}",
        f"- 至少有一个匹配的B2记录：{len(matched_b2):,}",
        "",
        "## B2记录匹配汇总",
        "",
        "| B2卷次 | 题名 | 作者 | 正文元素数 | B1匹配数 |",
        "|---|---|---|---:|---:|",
    ]
    for x in b2_candidates:
        lines.append(
            f"| {x['volume_file']} | {x['title'] or ''} | "
            f"{x['author'] or ''} | {x['paragraph_count']} | "
            f"{x['b1_exact_match_count']} |"
        )
    lines.extend([
        "",
        "## 匹配记录（最多前200条）",
        "",
        "| B1题名 | B1作者 | B2题名 | B2作者 | B2正文段落范围 |",
        "|---|---|---|---|---|",
    ])
    for x in matches[:200]:
        span = (
            f"{x['b2_first_overlapping_segment_1based']}-"
            f"{x['b2_last_overlapping_segment_1based']}"
        )
        lines.append(
            f"| {x['b1_title'] or ''} | {x['b1_author'] or ''} | "
            f"{x['b2_title'] or ''} | {x['b2_author'] or ''} | {span} |"
        )
    lines.extend([
        "",
        "## 解释限制",
        "",
        "- 这是严格文本匹配，不包含繁简转换、异体字归一或模糊匹配。",
        "- 没有匹配不代表作品不存在对应版本。",
        "- 有匹配也不代表两个来源的题名、作者、版本和边界完全一致。",
        "- 本程序不修改、不删除、不合并、不拆分任何原始记录。",
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("B1/B2 long-record exact-text candidate matching completed.")
    print(f"B1 eligible records: {len(b1_records):,}")
    print(f"B2 long records checked: {len(b2_candidates):,}")
    print(f"Exact text matches: {len(matches):,}")
    print(f"Unique B1 records matched: {len(matched_b1):,}")
    print(f"Unique B2 records with matches: {len(matched_b2):,}")
    print("\nTop B2 records by B1 match count:")
    for x in b2_candidates[:20]:
        print(
            f"- {x['b1_exact_match_count']:>3} matches | "
            f"{x['volume_file']} | {x['title']} | {x['author']} | "
            f"paragraphs={x['paragraph_count']}"
        )
    print(f"\nJSON: {OUT_JSON}")
    print(f"Markdown: {OUT_MD}")
    print("No source records were changed.")


if __name__ == "__main__":
    main()
