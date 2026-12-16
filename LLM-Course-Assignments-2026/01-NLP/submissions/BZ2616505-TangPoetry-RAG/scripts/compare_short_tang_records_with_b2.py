"""Match short B1 Tang poem records against long B2 anthology records.

Run from repository root:
    python scripts\compare_short_tang_records_with_b2.py

This is a read-only candidate matcher. It includes B1 records whose normalized
text length is 12-23 characters. Short exact matches are NOT automatically
confirmed as the same work; title, author, sequence and source evidence require
manual review.
"""
import json
import re
import unicodedata
from pathlib import Path

B1_DIR = Path("data/raw/chinese-poetry/全唐诗")
B2_DIR = Path("data/raw/chinese-poetry/御定全唐詩/json")
OUT_JSON = Path("data/processed/tang_b1_b2_short_record_matches.json")
OUT_MD = Path("data/processed/tang_b1_b2_short_record_matches.md")

MIN_SHORT_LENGTH = 12
MAX_SHORT_LENGTH = 23
B2_MIN_SEGMENTS = 50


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
    parts = []
    cursor = 0
    for index, paragraph in enumerate(paragraphs):
        normalized = normalize(paragraph)
        start = cursor
        end = start + len(normalized)
        offsets.append({"index": index, "start": start, "end": end})
        parts.append(normalized)
        cursor = end
    return "".join(parts), offsets


def overlapping_segment_range(start, end, offsets):
    hits = [
        x["index"] for x in offsets
        if x["end"] > start and x["start"] < end
    ]
    if not hits:
        return None, None
    return hits[0] + 1, hits[-1] + 1


def title_related(b1_title, b2_title):
    a = normalize(b1_title)
    b = normalize(b2_title)
    return bool(a and b and (a.startswith(b) or b.startswith(a)))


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
            n = len(normalized)
            if MIN_SHORT_LENGTH <= n <= MAX_SHORT_LENGTH:
                b1_records.append({
                    "file": path.name,
                    "record_index": index,
                    "id": row.get("id"),
                    "title": row.get("title"),
                    "author": row.get("author"),
                    "normalized_text": normalized,
                    "normalized_length": n,
                    "text_sample": as_text(paragraphs)[:180],
                })

    matches = []
    b2_candidates = []
    for path in b2_files:
        rows = load_json(path)
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            paragraphs = get_paragraphs(row)
            if len(paragraphs) < B2_MIN_SEGMENTS:
                continue

            haystack, offsets = segment_offsets(paragraphs)
            candidate = {
                "volume_file": path.name,
                "record_index": index,
                "volume": row.get("volume"),
                "no#": row.get("no#"),
                "title": row.get("title"),
                "author": row.get("author"),
                "segment_count": len(paragraphs),
                "normalized_length": len(haystack),
                "short_b1_match_count": 0,
                "same_author_match_count": 0,
                "title_related_match_count": 0,
                "same_author_and_title_related_count": 0,
            }

            for b1 in b1_records:
                start = haystack.find(b1["normalized_text"])
                if start < 0:
                    continue
                end = start + b1["normalized_length"]
                first_segment, last_segment = overlapping_segment_range(
                    start, end, offsets
                )
                author_same = (
                    bool(b1["author"]) and b1["author"] == row.get("author")
                )
                title_same_family = title_related(b1["title"], row.get("title"))
                candidate["short_b1_match_count"] += 1
                if author_same:
                    candidate["same_author_match_count"] += 1
                if title_same_family:
                    candidate["title_related_match_count"] += 1
                if author_same and title_same_family:
                    candidate["same_author_and_title_related_count"] += 1

                if b1["normalized_length"] >= 20 and author_same and title_same_family:
                    priority = "high_priority_manual_review"
                elif b1["normalized_length"] >= 20 and (author_same or title_same_family):
                    priority = "medium_priority_manual_review"
                else:
                    priority = "low_priority_manual_review"

                matches.append({
                    "match_type": "exact normalized short-text substring",
                    "manual_review_required": True,
                    "review_priority": priority,
                    "b1_file": b1["file"],
                    "b1_record_index": b1["record_index"],
                    "b1_id": b1["id"],
                    "b1_title": b1["title"],
                    "b1_author": b1["author"],
                    "b1_normalized_length": b1["normalized_length"],
                    "b1_text_sample": b1["text_sample"],
                    "b2_volume_file": path.name,
                    "b2_record_index": index,
                    "b2_volume": row.get("volume"),
                    "b2_no#": row.get("no#"),
                    "b2_title": row.get("title"),
                    "b2_author": row.get("author"),
                    "b2_segment_count": len(paragraphs),
                    "b2_first_overlapping_segment_1based": first_segment,
                    "b2_last_overlapping_segment_1based": last_segment,
                    "author_exact_match": author_same,
                    "title_family_related": title_same_family,
                })

            b2_candidates.append(candidate)

    matches.sort(
        key=lambda x: (
            x["b2_volume_file"], x["b2_record_index"],
            x["review_priority"], -x["b1_normalized_length"],
            x["b1_title"] or ""
        )
    )
    matched_b1 = {(x["b1_file"], x["b1_record_index"]) for x in matches}
    matched_b2 = {
        (x["b2_volume_file"], x["b2_record_index"]) for x in matches
    }
    b2_candidates.sort(
        key=lambda x: (
            -x["same_author_and_title_related_count"],
            -x["short_b1_match_count"],
            x["volume_file"]
        )
    )

    priority_counts = {
        key: sum(1 for x in matches if x["review_priority"] == key)
        for key in [
            "high_priority_manual_review",
            "medium_priority_manual_review",
            "low_priority_manual_review",
        ]
    }
    report = {
        "read_only": True,
        "method": (
            "For B1 records with 12-23 normalized characters, remove Unicode "
            "whitespace and punctuation, then search exact substrings in B2 "
            "records containing at least 50 source segments."
        ),
        "warning": (
            "Short exact-text matches can be coincidental or reflect shared "
            "phrases. They are candidate links only, never automatic identity "
            "or authorship decisions."
        ),
        "b1_files": len(b1_files),
        "b1_short_records_checked": len(b1_records),
        "b1_length_range": [MIN_SHORT_LENGTH, MAX_SHORT_LENGTH],
        "b2_files": len(b2_files),
        "b2_long_record_threshold": B2_MIN_SEGMENTS,
        "b2_long_records_checked": len(b2_candidates),
        "exact_match_count": len(matches),
        "unique_b1_records_matched": len(matched_b1),
        "unique_b2_records_with_matches": len(matched_b2),
        "review_priority_counts": priority_counts,
        "b2_candidates": b2_candidates,
        "matches": matches,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    lines = [
        "# B1短文本与B2长记录正文匹配候选报告",
        "",
        f"- B1分片文件：{len(b1_files):,}",
        f"- 纳入匹配的B1短文本：{len(b1_records):,}",
        f"- B1正文长度范围：{MIN_SHORT_LENGTH}-{MAX_SHORT_LENGTH}",
        f"- B2卷次文件：{len(b2_files):,}",
        f"- 检查的B2长记录：{len(b2_candidates):,}",
        f"- 精确子串匹配次数：{len(matches):,}",
        f"- 匹配到的不同B1记录：{len(matched_b1):,}",
        f"- 至少有一个匹配的B2记录：{len(matched_b2):,}",
        "",
        "## 人工复核优先级",
        "",
        "| 优先级 | 匹配数 |",
        "|---|---:|",
    ]
    for key, label in [
        ("high_priority_manual_review", "高优先级：正文≥20且作者、题名组均对应"),
        ("medium_priority_manual_review", "中优先级：正文≥20且作者或题名组对应"),
        ("low_priority_manual_review", "低优先级：短文本或元数据关联不足"),
    ]:
        lines.append(f"| {label} | {priority_counts[key]:,} |")

    lines.extend([
        "",
        "## B2记录匹配汇总",
        "",
        "| B2卷次 | 题名 | 作者 | 正文元素数 | B1短文本匹配 | 同作者匹配 | 同题名组匹配 |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for x in b2_candidates:
        lines.append(
            f"| {x['volume_file']} | {x['title'] or ''} | "
            f"{x['author'] or ''} | {x['segment_count']} | "
            f"{x['short_b1_match_count']} | {x['same_author_match_count']} | "
            f"{x['title_related_match_count']} |"
        )

    lines.extend([
        "",
        "## 匹配明细（最多前300条）",
        "",
        "| B1题名 | B1作者 | B2题名 | B2作者 | B2正文段落 | 优先级 |",
        "|---|---|---|---|---:|---|",
    ])
    for x in matches[:300]:
        span = (
            f"{x['b2_first_overlapping_segment_1based']}-"
            f"{x['b2_last_overlapping_segment_1based']}"
        )
        lines.append(
            f"| {x['b1_title'] or ''} | {x['b1_author'] or ''} | "
            f"{x['b2_title'] or ''} | {x['b2_author'] or ''} | "
            f"{span} | {x['review_priority']} |"
        )

    lines.extend([
        "",
        "## 解释限制",
        "",
        "- 12-23字符的精确匹配仅作为候选，短文本更容易出现偶然重合。",
        "- 作者或题名相同不能单独证明作品身份；作者不同时也不能自动判定为错误。",
        "- 本报告不进行繁简转换、异体字归一、模糊匹配或作者归属裁决。",
        "- 本程序不修改、不删除、不合并、不拆分任何原始记录。",
        ""
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("B1 short-text / B2 long-record matching completed (read-only).")
    print(f"B1 short records checked: {len(b1_records):,}")
    print(f"B2 long records checked: {len(b2_candidates):,}")
    print(f"Exact matches: {len(matches):,}")
    print(f"Unique B1 records matched: {len(matched_b1):,}")
    print(f"Unique B2 records with matches: {len(matched_b2):,}")
    print("\nReview priorities:")
    for key, count in priority_counts.items():
        print(f"- {key}: {count:,}")
    print("\nTop B2 records by short-text match count:")
    for x in b2_candidates[:20]:
        print(
            f"- {x['short_b1_match_count']:>3} matches | "
            f"same author={x['same_author_match_count']:>3} | "
            f"same title family={x['title_related_match_count']:>3} | "
            f"{x['volume_file']} | {x['title']} | {x['author']}"
        )
    print(f"\nJSON: {OUT_JSON}")
    print(f"Markdown: {OUT_MD}")
    print("No source records were changed.")


if __name__ == "__main__":
    main()
