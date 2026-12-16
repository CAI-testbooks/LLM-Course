"""Audit B1 records excluded by the original >=24-character matcher threshold.

Run from repository root:
    python scripts\analyze_b1_short_texts.py

Read-only audit. It does not change the source files.
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

B1_DIR = Path("data/raw/chinese-poetry/全唐诗")
OUT_JSON = Path("data/processed/b1_short_text_audit.json")
OUT_MD = Path("data/processed/b1_short_text_audit.md")
ORIGINAL_THRESHOLD = 24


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


def length_bin(n):
    if n == 0:
        return "0（空正文）"
    if n <= 7:
        return "1-7"
    if n <= 11:
        return "8-11"
    if n <= 15:
        return "12-15"
    if n <= 19:
        return "16-19"
    if n <= 23:
        return "20-23"
    return "24及以上"


def main():
    if not B1_DIR.exists():
        raise FileNotFoundError(f"B1 directory not found: {B1_DIR}")

    files = sorted(
        B1_DIR.glob("poet.tang.*.json"),
        key=lambda p: int(re.search(r"\.(\d+)\.json$", p.name).group(1))
    )
    all_count = 0
    bins = Counter()
    short_records = []
    missing_title = 0
    empty_text = 0

    for path in files:
        rows = load_json(path)
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            all_count += 1
            paragraphs = row.get("paragraphs")
            normalized = normalize(paragraphs if isinstance(paragraphs, list) else as_text(paragraphs))
            n = len(normalized)
            bins[length_bin(n)] += 1

            title = row.get("title")
            author = row.get("author")
            if not str(title or "").strip():
                missing_title += 1
            if n == 0:
                empty_text += 1

            if 0 < n < ORIGINAL_THRESHOLD:
                short_records.append({
                    "file": path.name,
                    "record_index": index,
                    "id": row.get("id"),
                    "title": title,
                    "author": author,
                    "normalized_length": n,
                    "paragraph_count": len(paragraphs) if isinstance(paragraphs, list) else None,
                    "text_sample": as_text(paragraphs)[:180],
                    "review_note": "excluded by original 24-character threshold; may be a valid short poem"
                })

    short_records.sort(key=lambda x: (x["normalized_length"], x["file"], x["record_index"]))
    report = {
        "read_only": True,
        "b1_file_count": len(files),
        "b1_record_count": all_count,
        "original_matcher_min_normalized_length": ORIGINAL_THRESHOLD,
        "length_bin_counts": dict(bins),
        "records_with_normalized_length_1_to_23": len(short_records),
        "empty_text_records": empty_text,
        "missing_title_records": missing_title,
        "short_record_samples_first_200": short_records[:200],
        "interpretation_warning": (
            "Short records are not necessarily errors. For example, a five-character "
            "quatrain may contain only 20 Chinese characters and be excluded by a "
            "24-character threshold. These records need a separate matching policy."
        )
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    lines = [
        "# B1短文本记录审计报告",
        "",
        f"- B1分片文件：{len(files):,}",
        f"- B1原始记录：{all_count:,}",
        f"- 原匹配程序长度门槛：{ORIGINAL_THRESHOLD}个规范化字符",
        f"- 正文长度1—23的记录：{len(short_records):,}",
        f"- 空正文记录：{empty_text:,}",
        f"- 缺失题名记录：{missing_title:,}",
        "",
        "## 正文长度分布",
        "",
        "| 规范化正文长度 | 记录数 |",
        "|---|---:|",
    ]
    for key in ["0（空正文）", "1-7", "8-11", "12-15", "16-19", "20-23", "24及以上"]:
        lines.append(f"| {key} | {bins.get(key, 0):,} |")

    lines.extend([
        "",
        "## 被原匹配门槛排除的短文本样本（最多200条）",
        "",
        "| 长度 | 题名 | 作者 | 文件 | 正文样例 |",
        "|---:|---|---|---|---|",
    ])
    for x in short_records[:200]:
        sample = x["text_sample"].replace("|", "／").replace("\n", " ")
        lines.append(
            f"| {x['normalized_length']} | {x['title'] or ''} | "
            f"{x['author'] or ''} | {x['file']} | {sample} |"
        )

    lines.extend([
        "",
        "## 解释",
        "",
        "- 正文长度小于24不代表数据错误，也不代表作品不完整。",
        "- 五言绝句的正文可能只有20个汉字，可能被原匹配程序排除。",
        "- 短文本匹配更容易发生偶然重合，不能简单取消阈值后把所有命中都视为高置信度。",
        "- 后续应按文本长度分层：较长文本严格匹配；短文本匹配作为候选，并结合题名、作者别名、卷次和上下文人工核验。",
        "- 本程序只读源数据，不修改、不删除、不合并任何原始记录。",
        ""
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("B1 short-text audit completed (read-only).")
    print(f"B1 files / records: {len(files)} / {all_count:,}")
    print(f"Length 1-23 records excluded by original matcher: {len(short_records):,}")
    print(f"Empty text records: {empty_text:,}")
    print(f"Missing title records: {missing_title:,}")
    print("\nLength distribution:")
    for key in ["0（空正文）", "1-7", "8-11", "12-15", "16-19", "20-23", "24及以上"]:
        print(f"- {key}: {bins.get(key, 0):,}")
    print(f"\nJSON: {OUT_JSON}")
    print(f"Markdown: {OUT_MD}")
    print("No source files were changed.")


if __name__ == "__main__":
    main()
