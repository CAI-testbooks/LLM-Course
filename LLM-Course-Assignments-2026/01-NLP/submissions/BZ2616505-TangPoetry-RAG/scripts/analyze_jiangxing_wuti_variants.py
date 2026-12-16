"""Audit the four source versions of 江行無題一百首.

Run from the repository root:
    python scripts\analyze_jiangxing_wuti_variants.py

The script compares source texts only. It does not decide which author attribution
or textual variant is historically correct and does not modify source data.
"""
import json
import re
import unicodedata
from collections import defaultdict, Counter, deque
from pathlib import Path

B1_DIR = Path("data/raw/chinese-poetry/全唐诗")
B2_DIR = Path("data/raw/chinese-poetry/御定全唐詩/json")
OUT_JSON = Path("data/processed/jiangxing_wuti_four_source_comparison.json")
OUT_MD = Path("data/processed/jiangxing_wuti_four_source_comparison.md")

TITLE_PREFIX = "江行無題一百首"

CHINESE_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
CHINESE_UNITS = {"十": 10, "百": 100}


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def normalize(text):
    if isinstance(text, list):
        text = "".join(str(x or "") for x in text)
    text = unicodedata.normalize("NFKC", str(text or ""))
    return "".join(
        ch for ch in text
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def chinese_number(value):
    value = str(value or "").strip()
    if not value:
        return None
    if value == "一百":
        return 100
    total = 0
    current = 0
    for ch in value:
        if ch in CHINESE_DIGITS:
            current = CHINESE_DIGITS[ch]
        elif ch in CHINESE_UNITS:
            unit = CHINESE_UNITS[ch]
            if current == 0:
                current = 1
            total += current * unit
            current = 0
        else:
            return None
    return total + current


def sequence_from_title(title):
    title = str(title or "").strip()
    if not title.startswith(TITLE_PREFIX):
        return None
    suffix = title[len(TITLE_PREFIX):].strip()
    return chinese_number(suffix)


def b1_records(path, expected_author):
    rows = load_json(path)
    found = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        title = row.get("title")
        if not str(title or "").startswith(TITLE_PREFIX):
            continue
        if row.get("author") != expected_author:
            continue
        paragraphs = row.get("paragraphs") or []
        if not isinstance(paragraphs, list):
            paragraphs = [paragraphs]
        text = "".join(str(x or "") for x in paragraphs)
        found.append({
            "source": path.name,
            "source_type": "B1",
            "source_record_index_zero_based": index,
            "title": title,
            "author": row.get("author"),
            "sequence_no": sequence_from_title(title),
            "paragraphs": [str(x or "") for x in paragraphs],
            "text": text,
            "normalized_text": normalize(text),
        })
    return found


def b2_record(path, expected_author):
    rows = load_json(path)
    found = [
        row for row in rows
        if isinstance(row, dict)
        and row.get("title") == TITLE_PREFIX
        and row.get("author") == expected_author
    ]
    if len(found) != 1:
        raise RuntimeError(
            f"Expected one {TITLE_PREFIX} record by {expected_author} in "
            f"{path.name}; found {len(found)}"
        )
    row = found[0]
    paragraphs = row.get("paragraphs") or []
    result = []
    for index, text in enumerate(paragraphs):
        text = str(text or "")
        result.append({
            "source": path.name,
            "source_type": "B2",
            "source_record_index_zero_based": None,
            "title": f"{TITLE_PREFIX} {index + 1}",
            "author": row.get("author"),
            "sequence_no": index + 1,
            "paragraphs": [text],
            "text": text,
            "normalized_text": normalize(text),
            "volume": row.get("volume"),
            "volume_no": row.get("no#"),
        })
    return result


def exact_pair_matches(left, right):
    right_by_text = defaultdict(deque)
    for item in right:
        if item["normalized_text"]:
            right_by_text[item["normalized_text"]].append(item)

    matches = []
    for item in left:
        key = item["normalized_text"]
        if key and right_by_text[key]:
            other = right_by_text[key].popleft()
            matches.append({
                "left_source": item["source"],
                "left_author": item["author"],
                "left_title": item["title"],
                "left_sequence_no": item["sequence_no"],
                "right_source": other["source"],
                "right_author": other["author"],
                "right_title": other["title"],
                "right_sequence_no": other["sequence_no"],
                "same_author_metadata": item["author"] == other["author"],
                "same_sequence_number": item["sequence_no"] == other["sequence_no"],
                "normalized_text": key,
                "left_text": item["text"],
                "right_text": other["text"],
            })
    return matches


def source_summary(name, records):
    return {
        "source_id": name,
        "record_count": len(records),
        "sequence_numbers_present": sorted(
            x["sequence_no"] for x in records if x["sequence_no"] is not None
        ),
        "unique_normalized_text_count": len({
            x["normalized_text"] for x in records if x["normalized_text"]
        }),
        "records_missing_sequence_no": sum(
            1 for x in records if x["sequence_no"] is None
        ),
    }


def main():
    required = [
        B1_DIR / "poet.tang.12000.json",
        B1_DIR / "poet.tang.40000.json",
        B2_DIR / "239.json",
        B2_DIR / "712.json",
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                f"Required source file not found: {path}. "
                "Run the dataset preparation/extraction step first."
            )

    sources = {
        "B1_錢起_12000": b1_records(required[0], "錢起"),
        "B1_錢珝_40000": b1_records(required[1], "錢珝"),
        "B2_錢起_239": b2_record(required[2], "錢起"),
        "B2_錢珝_712": b2_record(required[3], "錢珝"),
    }

    for name, records in sources.items():
        if len(records) != 100:
            raise RuntimeError(
                f"{name} expected 100 poems, found {len(records)}. "
                "Do not continue with an incomplete or unexpected source set."
            )

    pairwise = []
    pair_matches = {}
    names = list(sources)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1:]:
            matches = exact_pair_matches(
                sources[left_name], sources[right_name]
            )
            pair_matches[f"{left_name}__{right_name}"] = matches
            pairwise.append({
                "left_source": left_name,
                "right_source": right_name,
                "exact_normalized_text_match_count": len(matches),
                "same_author_metadata_count": sum(
                    1 for x in matches if x["same_author_metadata"]
                ),
                "different_author_metadata_count": sum(
                    1 for x in matches if not x["same_author_metadata"]
                ),
                "same_sequence_number_count": sum(
                    1 for x in matches if x["same_sequence_number"]
                ),
            })

    # Group all four source records by normalized text. This records shared
    # text identity without collapsing or deleting any source record.
    groups = defaultdict(list)
    for source_name, records in sources.items():
        for item in records:
            if item["normalized_text"]:
                groups[item["normalized_text"]].append({
                    "source_id": source_name,
                    "source": item["source"],
                    "author": item["author"],
                    "title": item["title"],
                    "sequence_no": item["sequence_no"],
                    "text": item["text"],
                })
    shared_groups = [
        {"normalized_text": key, "occurrence_count": len(items), "records": items}
        for key, items in groups.items() if len(items) > 1
    ]
    shared_groups.sort(
        key=lambda x: (-x["occurrence_count"], x["normalized_text"])
    )

    # Same-number view is for comparison only; sequence numbers across editions
    # are not assumed to establish textual identity.
    by_sequence = []
    for number in range(1, 101):
        row = {"sequence_no": number, "sources": {}}
        for source_name, records in sources.items():
            item = next(
                (x for x in records if x["sequence_no"] == number), None
            )
            row["sources"][source_name] = (
                {
                    "author": item["author"],
                    "title": item["title"],
                    "text": item["text"],
                    "normalized_text": item["normalized_text"],
                } if item else None
            )
        norms = {
            v["normalized_text"]
            for v in row["sources"].values() if v is not None
        }
        row["distinct_text_versions_at_same_sequence"] = len(norms)
        by_sequence.append(row)

    report = {
        "read_only": True,
        "work_title": TITLE_PREFIX,
        "method": (
            "Compare each complete B1 poem (joined from its paragraph list) "
            "against each B2 poem paragraph. Normalize Unicode NFKC, whitespace "
            "and punctuation only. No simplified/traditional conversion, fuzzy "
            "matching, or author correction is performed."
        ),
        "warning": (
            "A text match establishes textual correspondence in these data "
            "sources only. It does not establish historically correct authorship, "
            "the authoritative edition, or the preferred reading."
        ),
        "sources": {
            name: source_summary(name, records)
            for name, records in sources.items()
        },
        "pairwise_exact_matches": pairwise,
        "shared_text_groups": shared_groups,
        "same_sequence_number_comparison": by_sequence,
        "pairwise_match_details": pair_matches,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    lines = [
        "# 《江行無題一百首》四套来源文本对照报告",
        "",
        "## 一、来源记录规模",
        "",
        "| 来源 | 作者字段 | 记录数 |",
        "|---|---|---:|",
    ]
    source_labels = {
        "B1_錢起_12000": "B1 poet.tang.12000.json",
        "B1_錢珝_40000": "B1 poet.tang.40000.json",
        "B2_錢起_239": "B2 239.json",
        "B2_錢珝_712": "B2 712.json",
    }
    for name, records in sources.items():
        lines.append(
            f"| {source_labels[name]} | {records[0]['author']} | "
            f"{len(records)} |"
        )

    lines.extend([
        "",
        "## 二、两两正文精确匹配",
        "",
        "| 来源A | 来源B | 匹配数 | 作者字段相同 | 作者字段不同 | 序号相同 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for x in pairwise:
        lines.append(
            f"| {x['left_source']} | {x['right_source']} | "
            f"{x['exact_normalized_text_match_count']} | "
            f"{x['same_author_metadata_count']} | "
            f"{x['different_author_metadata_count']} | "
            f"{x['same_sequence_number_count']} |"
        )

    lines.extend([
        "",
        "## 三、跨作者字段相同正文的记录",
        "",
        "| B1来源 | B1作者字段 | B1题名序号 | B2来源 | B2作者字段 | B2题名序号 |",
        "|---|---|---|---|---|---|",
    ])
    for matches in pair_matches.values():
        for x in matches:
            if not x["same_author_metadata"]:
                lines.append(
                    f"| {x['left_source']} | {x['left_author']} | "
                    f"{x['left_title']} | {x['right_source']} | "
                    f"{x['right_author']} | {x['right_title']} |"
                )

    lines.extend([
        "",
        "## 四、同序号文本差异",
        "",
        "| 序号 | B1钱起 | B1钱珝 | B2钱起 | B2钱珝 | 不同文本版本数 |",
        "|---:|---|---|---|---|---:|",
    ])
    for row in by_sequence:
        texts = []
        for name in names:
            item = row["sources"][name]
            texts.append(
                (item["text"].replace("|", "\\|").replace("\n", " ")
                 if item else "")
            )
        lines.append(
            f"| {row['sequence_no']} | " + " | ".join(texts)
            + f" | {row['distinct_text_versions_at_same_sequence']} |"
        )

    lines.extend([
        "",
        "## 五、完全相同正文分组",
        "",
        f"- 四套来源合计记录数：{sum(len(v) for v in sources.values())}",
        f"- 不同规范化正文数：{len(groups)}",
        f"- 至少在两个来源中出现的正文组数：{len(shared_groups)}",
        "",
        "## 六、解释限制",
        "",
        "- 作者字段是数据源的记录值，不是本程序作出的历史作者判断。",
        "- 规范化仅处理Unicode兼容形式、空白和标点，不做繁简转换。",
        "- 正文完全匹配不代表版本来源相同，也不代表作者归属已经解决。",
        "- 同序号仅用于观察编排差异，不代表不同来源的序号天然对应。",
        "- 不删除、不合并、不覆盖任何原始诗歌记录。",
        ""
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("Four-source Jiangxing Wuti comparison completed (read-only).")
    print("Source record counts:")
    for name, records in sources.items():
        print(f"- {name}: {len(records)}")
    print("\nPairwise exact normalized-text matches:")
    for x in pairwise:
        print(
            f"- {x['left_source']} <> {x['right_source']}: "
            f"{x['exact_normalized_text_match_count']} "
            f"(same author={x['same_author_metadata_count']}, "
            f"different author={x['different_author_metadata_count']})"
        )
    print(f"\nShared text groups: {len(shared_groups)}")
    print(f"Same-sequence rows: {len(by_sequence)}")
    print(f"\nJSON: {OUT_JSON}")
    print(f"Markdown: {OUT_MD}")
    print("No source records were changed.")


if __name__ == "__main__":
    main()
