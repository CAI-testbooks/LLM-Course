#!/usr/bin/env python3
r"""Audit OpenQTS records and volume files without modifying the source archive.

Run from the repository root:
    python scripts\audit_openqts_dataset.py
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
import zipfile
from pathlib import Path
from typing import Any

DEFAULT_ARCHIVE = Path("data/raw/OpenQTS/OpenQTS.zip")
REPORT_JSON = Path("data/processed/openqts_quality_report.json")
REPORT_MD = Path("data/processed/openqts_quality_report.md")


def read_json_member(archive: zipfile.ZipFile, name: str) -> Any:
    with archive.open(name) as stream:
        return json.loads(stream.read().decode("utf-8-sig"))


def extract_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for key in ("poems", "records", "data", "items"):
            candidate = value.get(key)
            if isinstance(candidate, list):
                return [item for item in candidate if isinstance(item, dict)]
        if value and all(isinstance(item, dict) for item in value.values()):
            return list(value.values())
    return []


def get_author_names(record: dict[str, Any]) -> tuple[str | None, str | None]:
    author = record.get("author")
    if isinstance(author, dict):
        canonical = author.get("canonical")
        recorded = author.get("recorded")
        return (
            str(canonical).strip() if canonical not in (None, "") else None,
            str(recorded).strip() if recorded not in (None, "") else None,
        )
    if isinstance(author, str) and author.strip():
        return author.strip(), author.strip()
    return None, None


def get_poem_lines(record: dict[str, Any]) -> list[str]:
    poem = record.get("poem")
    if isinstance(poem, list):
        return [str(line) for line in poem if line is not None and str(line).strip()]
    if isinstance(poem, str):
        return [line for line in poem.splitlines() if line.strip()]
    return []


def nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    return True


def compact_record(record: dict[str, Any]) -> dict[str, Any]:
    canonical, recorded = get_author_names(record)
    lines = get_poem_lines(record)
    result = {
        "uid": record.get("uid"),
        "volume": record.get("volume"),
        "title": record.get("title"),
        "author_canonical": canonical,
        "author_recorded": recorded,
        "line_count": len(lines),
        "poem_preview": lines[:4],
        "part_index": record.get("part_index"),
        "total_parts": record.get("total_parts"),
        "has_preface": nonempty(record.get("preface")),
        "notes_count": len(record.get("notes", [])) if isinstance(record.get("notes"), list) else int(nonempty(record.get("notes"))),
        "variant_like_fields": [
            key for key in record
            if "variant" in key.lower() or "異文" in key
        ],
    }
    return result


def summarize_auxiliary(value: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {"root_type": type(value).__name__}
    if isinstance(value, list):
        summary["item_count"] = len(value)
        if value and isinstance(value[0], dict):
            summary["sample_keys"] = sorted(value[0].keys())
    elif isinstance(value, dict):
        summary["top_level_keys"] = list(value.keys())[:100]
        for key, item in value.items():
            if isinstance(item, list):
                summary.setdefault("list_fields", {})[key] = len(item)
            elif isinstance(item, dict):
                summary.setdefault("object_fields", {})[key] = len(item)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit OpenQTS dataset records and volume files.")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE), help="Path to OpenQTS.zip.")
    parser.add_argument("--report-json", default=str(REPORT_JSON))
    parser.add_argument("--report-md", default=str(REPORT_MD))
    args = parser.parse_args()

    archive_path = Path(args.archive)
    if not archive_path.exists():
        print(f"ERROR: archive not found: {archive_path}", file=sys.stderr)
        return 1

    try:
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            all_poems_name = "output/all_poems.json"
            if all_poems_name not in names:
                print(f"ERROR: {all_poems_name} not found in archive.", file=sys.stderr)
                return 1

            records = extract_records(read_json_member(archive, all_poems_name))
            if not records:
                print("ERROR: Could not identify poem records in all_poems.json.", file=sys.stderr)
                return 1

            field_presence = collections.Counter()
            field_types: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
            uid_counts = collections.Counter()
            volume_counts = collections.Counter()
            author_counts = collections.Counter()
            title_author_counts = collections.Counter()
            exact_text_counts = collections.Counter()
            total_lines: list[int] = []
            total_chars: list[int] = []
            missing = collections.Counter()
            nonempty_fields = collections.Counter()
            multipart_records = 0
            part_index_records = 0
            part_index_without_total_parts = 0
            total_parts_counts = collections.Counter()
            preface_records = 0
            notes_records = 0
            variant_records = 0
            author_key_counts = collections.Counter()
            poem_value_types = collections.Counter()
            sample_by_condition: dict[str, dict[str, Any]] = {}

            for record in records:
                for key, value in record.items():
                    field_presence[key] += 1
                    field_types[key][type(value).__name__] += 1
                    if nonempty(value):
                        nonempty_fields[key] += 1

                uid = record.get("uid")
                if uid not in (None, ""):
                    uid_counts[str(uid)] += 1
                else:
                    missing["uid"] += 1

                volume = record.get("volume")
                if volume not in (None, ""):
                    volume_counts[str(volume)] += 1
                else:
                    missing["volume"] += 1

                canonical, recorded = get_author_names(record)
                if canonical:
                    author_counts[canonical] += 1
                else:
                    missing["author"] += 1

                title = record.get("title")
                if not nonempty(title):
                    missing["title"] += 1
                if canonical and nonempty(title):
                    title_author_counts[(str(title).strip(), canonical)] += 1

                poem = record.get("poem")
                poem_value_types[type(poem).__name__] += 1
                lines = get_poem_lines(record)
                if not lines:
                    missing["poem"] += 1
                total_lines.append(len(lines))
                char_count = sum(len(line) for line in lines)
                total_chars.append(char_count)
                if lines:
                    exact_text_counts["".join(line.strip() for line in lines)] += 1

                author_obj = record.get("author")
                if isinstance(author_obj, dict):
                    author_key_counts.update(author_obj.keys())

                part_index = record.get("part_index")
                total_parts = record.get("total_parts")
                if isinstance(total_parts, int):
                    total_parts_counts[str(total_parts)] += 1
                if part_index not in (None, ""):
                    part_index_records += 1
                    if not isinstance(total_parts, int):
                        part_index_without_total_parts += 1
                if isinstance(total_parts, int) and total_parts > 1:
                    multipart_records += 1

                if nonempty(record.get("preface")):
                    preface_records += 1
                if nonempty(record.get("notes")):
                    notes_records += 1
                variant_keys = [
                    key for key in record
                    if "variant" in key.lower() or "異文" in key
                ]
                has_variants = any(nonempty(record.get(key)) for key in variant_keys)
                if has_variants:
                    variant_records += 1

                compact = compact_record(record)
                if "first_record" not in sample_by_condition:
                    sample_by_condition["first_record"] = compact
                if compact["has_preface"] and "with_preface" not in sample_by_condition:
                    sample_by_condition["with_preface"] = compact
                if compact["notes_count"] and "with_notes" not in sample_by_condition:
                    sample_by_condition["with_notes"] = compact
                if isinstance(total_parts, int) and total_parts > 1 and "multipart" not in sample_by_condition:
                    sample_by_condition["multipart"] = compact
                if not canonical and "missing_author" not in sample_by_condition:
                    sample_by_condition["missing_author"] = compact
                if not nonempty(title) and "missing_title" not in sample_by_condition:
                    sample_by_condition["missing_title"] = compact
                if not lines and "missing_poem" not in sample_by_condition:
                    sample_by_condition["missing_poem"] = compact
                if has_variants and "with_variants" not in sample_by_condition:
                    sample_by_condition["with_variants"] = compact

            duplicate_uids = {key: count for key, count in uid_counts.items() if count > 1}
            duplicate_title_author = [
                {"title": title, "author": author, "count": count}
                for (title, author), count in title_author_counts.items() if count > 1
            ]
            duplicate_title_author.sort(key=lambda item: (-item["count"], item["title"], item["author"]))
            duplicate_texts = [
                {"normalized_text": text, "count": count}
                for text, count in exact_text_counts.items() if text and count > 1
            ]
            duplicate_texts.sort(key=lambda item: -item["count"])

            volume_file_names = [
                name for name in names
                if re.fullmatch(r"output/volume_\d{3}\.json", name)
            ]
            volume_file_counts: dict[str, int] = {}
            volume_file_errors: list[str] = []
            for name in volume_file_names:
                try:
                    volume_records = extract_records(read_json_member(archive, name))
                    volume_file_counts[name] = len(volume_records)
                except Exception as exc:
                    volume_file_errors.append(f"{name}: {exc}")

            all_poems_volume_counts = {str(k): v for k, v in volume_counts.items()}
            mismatches = []
            for name, count in volume_file_counts.items():
                match = re.search(r"volume_(\d{3})\.json$", name)
                if not match:
                    continue
                volume_id = match.group(1).lstrip("0") or "0"
                all_count = all_poems_volume_counts.get(volume_id, 0)
                if count != all_count:
                    mismatches.append({
                        "volume": int(volume_id),
                        "all_poems_count": all_count,
                        "volume_file_count": count,
                    })

            auxiliary = {}
            for name in ("output/authors.json", "output/dataset_stats.json"):
                if name in names:
                    auxiliary[name] = summarize_auxiliary(read_json_member(archive, name))

            uid_missing_count = missing["uid"]
            report = {
                "archive": str(archive_path).replace("\\", "/"),
                "archive_file_count": len([n for n in names if not n.endswith("/")]),
                "json_file_count": len([n for n in names if n.lower().endswith(".json")]),
                "volume_file_count": len(volume_file_names),
                "all_poems_record_count": len(records),
                "unique_uid_count": len(uid_counts),
                "duplicate_uid_group_count": len(duplicate_uids),
                "duplicate_uid_examples": dict(list(duplicate_uids.items())[:30]),
                "unique_author_canonical_count": len(author_counts),
                "author_record_count_distribution_top20": author_counts.most_common(20),
                "volume_count_in_all_poems": len(volume_counts),
                "volume_min": min((int(v) for v in volume_counts if str(v).isdigit()), default=None),
                "volume_max": max((int(v) for v in volume_counts if str(v).isdigit()), default=None),
                "volume_record_counts": dict(sorted(volume_counts.items(), key=lambda item: int(item[0]) if item[0].isdigit() else 10**9)),
                "missing_or_empty_counts": dict(missing),
                "field_presence_counts": dict(field_presence),
                "field_type_counts": {key: dict(value) for key, value in field_types.items()},
                "author_object_field_counts": dict(author_key_counts),
                "poem_value_types": dict(poem_value_types),
                "multipart_record_count_total_parts_gt_1": multipart_records,
                "part_index_present_record_count": part_index_records,
                "part_index_without_integer_total_parts_count": part_index_without_total_parts,
                "total_parts_value_counts": dict(total_parts_counts),
                "preface_record_count": preface_records,
                "notes_record_count": notes_records,
                "records_with_variant_like_fields": variant_records,
                "line_count": {
                    "min": min(total_lines),
                    "max": max(total_lines),
                    "mean": round(statistics.mean(total_lines), 3),
                    "median": statistics.median(total_lines),
                },
                "character_count_per_record": {
                    "min": min(total_chars),
                    "max": max(total_chars),
                    "mean": round(statistics.mean(total_chars), 3),
                    "median": statistics.median(total_chars),
                },
                "duplicate_title_author_group_count": len(duplicate_title_author),
                "duplicate_title_author_examples": duplicate_title_author[:50],
                "exact_duplicate_text_group_count": len(duplicate_texts),
                "exact_duplicate_text_examples": duplicate_texts[:30],
                "volume_file_record_count_mismatches": mismatches,
                "volume_file_read_errors": volume_file_errors,
                "auxiliary_files": auxiliary,
                "sample_records": sample_by_condition,
                "notes": [
                    "Counts describe source records, not a deduplicated count of distinct literary works.",
                    "Same-title/same-author and identical-text groups are review candidates, not automatic deletion instructions.",
                    "Original source data has not been modified.",
                ],
            }

            report_json = Path(args.report_json)
            report_md = Path(args.report_md)
            report_json.parent.mkdir(parents=True, exist_ok=True)
            report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            lines_md = [
                "# OpenQTS 数据质量审计报告",
                "",
                f"- 原始记录数：{len(records):,}",
                f"- 唯一 UID 数：{len(uid_counts):,}",
                f"- 作者规范名数量：{len(author_counts):,}",
                f"- 卷次文件数：{len(volume_file_names):,}",
                f"- total_parts > 1 的记录数：{multipart_records:,}",
                f"- 含 part_index 的记录数：{part_index_records:,}",
                f"- 含序文记录数：{preface_records:,}",
                f"- 含注释记录数：{notes_records:,}",
                f"- 含异文类字段的记录数：{variant_records:,}",
                "",
                "## 缺失或空值",
                "",
            ]
            if missing:
                lines_md.extend([f"- {key}: {value:,}" for key, value in missing.items()])
            else:
                lines_md.append("- 未发现缺失的关键字段。")
            lines_md.extend(["", "## 主要字段覆盖率", ""])
            for key, count in sorted(field_presence.items()):
                lines_md.append(f"- {key}: {count:,}/{len(records):,}")
            lines_md.extend(["", "## 卷次文件与 all_poems 对比", ""])
            if mismatches:
                lines_md.extend([
                    f"- 第 {item['volume']} 卷：all_poems={item['all_poems_count']}，volume文件={item['volume_file_count']}"
                    for item in mismatches
                ])
            else:
                lines_md.append("- 未发现卷次文件记录数不一致（需结合文件读取错误一起判断）。")
            lines_md.extend([
                "",
                "## 重复候选",
                "",
                f"- 重复 UID 组数：{len(duplicate_uids):,}",
                f"- 同名同作者候选组数：{len(duplicate_title_author):,}",
                f"- 完全相同正文候选组数：{len(duplicate_texts):,}",
                "",
                "## 解释",
                "",
                "- 本报告统计的是来源记录，不等于去重后的独立作品数。",
                "- 同名、同作者或正文相同仅构成复核候选，不会自动删除。",
                "- 本次审计只读 ZIP 原始文件，不会改写或解压覆盖原始数据。",
                "",
            ])
            report_md.write_text("\n".join(lines_md), encoding="utf-8")

            print("OpenQTS audit completed.")
            print(f"Source records: {len(records):,}")
            print(f"Unique UIDs: {len(uid_counts):,}")
            print(f"Canonical authors: {len(author_counts):,}")
            print(f"Volume JSON files: {len(volume_file_names):,}")
            print(f"Records with total_parts > 1: {multipart_records:,}")
            print(f"Records with part_index: {part_index_records:,}")
            print(f"Records with prefaces: {preface_records:,}")
            print(f"Records with notes: {notes_records:,}")
            print(f"Records with variant-like fields: {variant_records:,}")
            print(f"Duplicate UID groups: {len(duplicate_uids):,}")
            print(f"Same title/author candidate groups: {len(duplicate_title_author):,}")
            print(f"Exact duplicate text candidate groups: {len(duplicate_texts):,}")
            print(f"Missing/empty counts: {dict(missing)}")
            print(f"Volume count mismatches: {len(mismatches)}")
            print(f"JSON report: {report_json}")
            print(f"Markdown report: {report_md}")
            return 0

    except zipfile.BadZipFile:
        print("ERROR: invalid ZIP archive.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: audit failed: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
