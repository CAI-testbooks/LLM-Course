#!/usr/bin/env python3
r"""Extract and audit selected Tang-poetry data from a chinese-poetry ZIP.

Run from repository root:
    python scripts\prepare_chinese_poetry.py

Only the two Tang-poetry datasets and their source documentation/license are
extracted. The original ZIP is never modified. All source records are retained.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_ZIP = Path("downloads/chinese-poetry-master.zip")
DEFAULT_OUT = Path("data/raw/chinese-poetry")
DEFAULT_REPORT_JSON = Path("data/processed/chinese_poetry_audit.json")
DEFAULT_REPORT_MD = Path("data/processed/chinese_poetry_audit.md")
ZIP_ROOT = "chinese-poetry-master/"
B1_RE = re.compile(r"^chinese-poetry-master/全唐诗/poet\.tang\.(\d+)\.json$")
B2_RE = re.compile(r"^chinese-poetry-master/御定全唐詩/json/(\d{3})\.json$")

SELECTED_FIXED = [
    "chinese-poetry-master/README.md",
    "chinese-poetry-master/LICENSE",
    "chinese-poetry-master/全唐诗/README.md",
    "chinese-poetry-master/全唐诗/authors.tang.json",
    "chinese-poetry-master/御定全唐詩/README.md",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def chinese_volume_number(value: Any) -> int | None:
    """Parse a volume label such as 卷一, 卷十二, 卷二百三十 or 795."""
    text = norm(value)
    if text.startswith("卷"):
        text = text[1:]
    if not text:
        return None
    if text.isdigit():
        return int(text)
    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
              "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    units = {"十": 10, "百": 100, "千": 1000}
    total = 0
    section = 0
    number = 0
    for char in text:
        if char in digits:
            number = digits[char]
        elif char in units:
            unit = units[char]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
        else:
            return None
    return total + section + number


def poem_text(record: dict[str, Any]) -> str:
    paragraphs = record.get("paragraphs")
    if isinstance(paragraphs, list):
        return "".join("".join(str(x).split()) for x in paragraphs if x is not None)
    if isinstance(paragraphs, str):
        return "".join(paragraphs.split())
    return ""


def load_json_member(zf: zipfile.ZipFile, member: str) -> Any:
    import io
    with zf.open(member) as stream:
        return json.load(io.TextIOWrapper(stream, encoding="utf-8-sig"))


def copy_member(zf: zipfile.ZipFile, member: str, out_root: Path) -> int:
    relative = member[len(ZIP_ROOT):]
    target = out_root.joinpath(*PurePosixPath(relative).parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with zf.open(member) as source, target.open("wb") as destination:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            destination.write(chunk)
            total += len(chunk)
    return total


def inspect_dataset(
    zf: zipfile.ZipFile,
    members: list[str],
    dataset_name: str,
    expected_fields: tuple[str, ...],
) -> dict[str, Any]:
    total_records = 0
    malformed_files = []
    non_array_files = []
    per_file = []
    missing = collections.Counter()
    authors = set()
    ids = set()
    duplicate_ids = 0
    title_author = collections.Counter()
    exact_text = collections.Counter()
    empty_paragraphs = 0
    total_paragraphs = 0
    records_with_multi_paragraphs = 0
    volume_mismatches = []

    for member in members:
        try:
            data = load_json_member(zf, member)
        except Exception as exc:
            malformed_files.append({"file": member, "error": str(exc)})
            continue

        if not isinstance(data, list):
            non_array_files.append(member)
            continue

        file_count = 0
        match_b2 = B2_RE.fullmatch(member)
        expected_volume = int(match_b2.group(1)) if match_b2 else None

        for index, record in enumerate(data):
            if not isinstance(record, dict):
                malformed_files.append({
                    "file": member,
                    "record_index": index,
                    "error": "record is not a JSON object",
                })
                continue

            file_count += 1
            total_records += 1

            for field in expected_fields:
                value = record.get(field)
                if value is None or value == "" or value == []:
                    missing[field] += 1

            author = norm(record.get("author"))
            title = norm(record.get("title"))
            if author:
                authors.add(author)
            if author and title:
                title_author[(author, title)] += 1

            text = poem_text(record)
            if not text:
                empty_paragraphs += 1
            else:
                exact_text[text] += 1

            paragraphs = record.get("paragraphs")
            if isinstance(paragraphs, list):
                total_paragraphs += len(paragraphs)
                if len(paragraphs) > 1:
                    records_with_multi_paragraphs += 1
            elif isinstance(paragraphs, str) and paragraphs.strip():
                total_paragraphs += 1

            record_id = record.get("id")
            if record_id not in (None, ""):
                record_id = str(record_id)
                if record_id in ids:
                    duplicate_ids += 1
                ids.add(record_id)

            if expected_volume is not None:
                actual_volume = chinese_volume_number(record.get("volume"))
                if actual_volume is not None and actual_volume != expected_volume:
                    volume_mismatches.append({
                        "file": member,
                        "record_index": index,
                        "expected_volume": expected_volume,
                        "actual_volume": record.get("volume"),
                    })

        per_file.append({
            "file": member.split("/")[-1],
            "record_count": file_count,
        })

    return {
        "dataset": dataset_name,
        "file_count": len(members),
        "record_count": total_records,
        "distinct_author_names": len(authors),
        "distinct_nonempty_ids": len(ids),
        "duplicate_id_occurrences_after_first": duplicate_ids,
        "same_author_title_candidate_groups": sum(
            1 for count in title_author.values() if count > 1
        ),
        "exact_text_candidate_groups_ignoring_whitespace": sum(
            1 for count in exact_text.values() if count > 1
        ),
        "empty_poem_text_records": empty_paragraphs,
        "total_paragraph_items": total_paragraphs,
        "records_with_more_than_one_paragraph_item": records_with_multi_paragraphs,
        "missing_or_empty_field_counts": dict(missing),
        "non_array_json_files": non_array_files,
        "malformed_records_or_files": malformed_files,
        "volume_field_mismatches": volume_mismatches,
        "per_file_record_counts": per_file,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract and audit the two Tang-poetry datasets from chinese-poetry."
    )
    parser.add_argument("--zip", default=str(DEFAULT_ZIP))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--report-json", default=str(DEFAULT_REPORT_JSON))
    parser.add_argument("--report-md", default=str(DEFAULT_REPORT_MD))
    args = parser.parse_args()

    zip_path = Path(args.zip)
    out_root = Path(args.out)
    if not zip_path.exists():
        print(f"ERROR: ZIP not found: {zip_path}", file=sys.stderr)
        return 1

    zip_sha256 = sha256_file(zip_path)
    zip_bytes = zip_path.stat().st_size

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            b1_members = sorted(
                [name for name in names if B1_RE.fullmatch(name)],
                key=lambda name: int(B1_RE.fullmatch(name).group(1)),
            )
            b2_members = sorted(
                [name for name in names if B2_RE.fullmatch(name)],
                key=lambda name: int(B2_RE.fullmatch(name).group(1)),
            )
            fixed_members = [name for name in SELECTED_FIXED if name in names]

            b1_numbers = [int(B1_RE.fullmatch(name).group(1)) for name in b1_members]
            expected_b1_numbers = list(range(0, 58000, 1000))
            missing_b1_chunks = sorted(set(expected_b1_numbers) - set(b1_numbers))
            unexpected_b1_chunks = sorted(set(b1_numbers) - set(expected_b1_numbers))

            b2_numbers = [int(B2_RE.fullmatch(name).group(1)) for name in b2_members]
            expected_b2_numbers = list(range(1, 901))
            missing_b2_volumes = sorted(set(expected_b2_numbers) - set(b2_numbers))
            unexpected_b2_volumes = sorted(set(b2_numbers) - set(expected_b2_numbers))

            print("Extracting selected source files...")
            extracted_files = []
            extracted_bytes = 0
            for member in fixed_members + b1_members + b2_members:
                size = copy_member(zf, member, out_root)
                extracted_files.append(member[len(ZIP_ROOT):])
                extracted_bytes += size

            print("Auditing B1: 全唐诗...")
            b1 = inspect_dataset(
                zf, b1_members, "全唐诗（B1）",
                ("title", "author", "paragraphs", "id"),
            )
            b1_unexpected_record_counts = [
                item for item in b1["per_file_record_counts"]
                if item["record_count"] != 1000
            ]

            print("Auditing B2: 御定全唐詩...")
            b2 = inspect_dataset(
                zf, b2_members, "御定全唐詩（B2）",
                ("title", "author", "paragraphs", "volume", "no#"),
            )

            author_member = "chinese-poetry-master/全唐诗/authors.tang.json"
            author_stats = {"file_present": author_member in names}
            if author_member in names:
                author_data = load_json_member(zf, author_member)
                if isinstance(author_data, list):
                    author_names = [
                        norm(item.get("name")) for item in author_data
                        if isinstance(item, dict) and norm(item.get("name"))
                    ]
                    author_stats.update({
                        "record_count": len(author_data),
                        "distinct_nonempty_names": len(set(author_names)),
                        "records_missing_name": sum(
                            1 for item in author_data
                            if not isinstance(item, dict) or not norm(item.get("name"))
                        ),
                    })
                else:
                    author_stats["error"] = "authors.tang.json is not a JSON array"

    except zipfile.BadZipFile:
        print("ERROR: invalid ZIP archive.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: preparation failed: {exc}", file=sys.stderr)
        return 1

    report = {
        "source_repository": "https://github.com/chinese-poetry/chinese-poetry",
        "source_branch_at_download": "master",
        "source_archive_url": (
            "https://codeload.github.com/chinese-poetry/chinese-poetry/"
            "zip/refs/heads/master"
        ),
        "source_archive_path": str(zip_path).replace("\\", "/"),
        "source_archive_bytes": zip_bytes,
        "source_archive_sha256": zip_sha256,
        "extracted_root": str(out_root).replace("\\", "/"),
        "extracted_selected_file_count": len(extracted_files),
        "extracted_selected_bytes": extracted_bytes,
        "b1": b1,
        "b2": b2,
        "b1_chunk_numbers": b1_numbers,
        "b1_missing_chunks": missing_b1_chunks,
        "b1_unexpected_chunks": unexpected_b1_chunks,
        "b1_files_not_1000_records": b1_unexpected_record_counts,
        "b2_volume_numbers": b2_numbers,
        "b2_missing_volumes": missing_b2_volumes,
        "b2_unexpected_volumes": unexpected_b2_volumes,
        "tang_author_file": author_stats,
        "selected_files": extracted_files,
        "policy": [
            "All source records are retained; no deduplication or deletion is performed.",
            "B1 and B2 are audited separately because their record granularity differs.",
            "B2 may store a multi-part/group poem in one record with multiple paragraph items.",
            "The extracted source files are preserved unchanged; later normalization uses derived files.",
        ],
        "license_note": (
            "The repository README declares MIT. Preserve the repository LICENSE and source "
            "attribution; verify underlying source-text provenance before redistribution."
        ),
        "source_quality_note": (
            "The B1 README explicitly warns that the collection contains errors and is stored "
            "in traditional Chinese. The B2 README describes volume-level records and notes "
            "that some non-parenthetical notes were added by the repository maintainer."
        ),
    }

    report_json = Path(args.report_json)
    report_md = Path(args.report_md)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    md = [
        "# chinese-poetry 唐诗数据提取与审计报告",
        "",
        f"- 原始ZIP大小：{zip_bytes:,} bytes",
        f"- 原始ZIP SHA-256：{zip_sha256}",
        f"- 选定提取文件数：{len(extracted_files):,}",
        f"- 提取文件总大小：{extracted_bytes:,} bytes",
        "",
        "## B1：全唐诗",
        "",
        f"- JSON文件数：{b1['file_count']:,}",
        f"- 实际记录数：{b1['record_count']:,}",
        f"- 作者名称数：{b1['distinct_author_names']:,}",
        f"- 缺失分片：{missing_b1_chunks}",
        f"- 非1000条记录的分片：{b1_unexpected_record_counts}",
        f"- 缺失/空字段：{json.dumps(b1['missing_or_empty_field_counts'], ensure_ascii=False)}",
        "",
        "## B2：御定全唐詩",
        "",
        f"- 卷次JSON文件数：{b2['file_count']:,}",
        f"- 实际记录数：{b2['record_count']:,}",
        f"- 作者名称数：{b2['distinct_author_names']:,}",
        f"- 缺失卷次：{missing_b2_volumes}",
        f"- 缺失/空字段：{json.dumps(b2['missing_or_empty_field_counts'], ensure_ascii=False)}",
        "",
        "## 作者资料",
        "",
        f"- authors.tang.json：{json.dumps(author_stats, ensure_ascii=False)}",
        "",
        "## 处理原则与限制",
        "",
        "- B1与B2分别统计，不把文件数当作诗歌数。",
        "- B2按卷保存，组诗可能合并在同一条记录中，不能直接把一条JSON记录等同于一首独立诗。",
        "- 不自动去重、不删除来源记录；候选重复需后续复核。",
        "- 原始文件保持不变，后续清洗和统一建库均使用派生数据。",
        "- 仓库README提示B1数据存在错误；B2部分注释由仓库维护者添加，必须保留来源区分。",
        "",
    ]
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(md), encoding="utf-8")

    print("\nPreparation and audit completed.")
    print(f"ZIP SHA-256: {zip_sha256}")
    print(f"Selected files extracted: {len(extracted_files)}")
    print(f"Extracted bytes: {extracted_bytes:,}")
    print(f"B1 files / records: {b1['file_count']} / {b1['record_count']:,}")
    print(f"B1 missing chunks: {missing_b1_chunks}")
    print(f"B1 files not containing 1000 records: {len(b1_unexpected_record_counts)}")
    print(f"B2 volumes / records: {b2['file_count']} / {b2['record_count']:,}")
    print(f"B2 missing volumes: {missing_b2_volumes}")
    print(f"Tang author file: {author_stats}")
    print(f"JSON report: {report_json}")
    print(f"Markdown report: {report_md}")
    print("All source records retained; no deduplication performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
