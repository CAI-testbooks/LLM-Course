#!/usr/bin/env python3
r"""Build a source-preserving JSONL corpus and one TXT file per OpenQTS record.

Run from the repository root:
    python scripts\build_poetry_corpus.py

The original ZIP is never modified. All source records are retained. Duplicate
candidates are flagged for review, not deleted. Original Chinese characters
and line order are preserved; no conversion or textual emendation is applied.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

DEFAULT_ARCHIVE = Path("data/raw/OpenQTS/OpenQTS.zip")
DEFAULT_METADATA = Path("data/raw/OpenQTS/zenodo_record_metadata.json")
DEFAULT_JSONL = Path("data/processed/poems.jsonl")
DEFAULT_TXT_DIR = Path("data/txt")
DEFAULT_DUPLICATES = Path("data/processed/duplicate_candidates.json")
DEFAULT_REPORT_JSON = Path("data/processed/corpus_build_report.json")
DEFAULT_REPORT_MD = Path("data/processed/corpus_build_report.md")
SOURCE_JSON = "output/all_poems.json"
DOI = "10.5281/zenodo.21333337"


def load_json_member(archive: zipfile.ZipFile, name: str) -> Any:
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
    raise ValueError("Could not identify poem records in all_poems.json")


def text_value(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value)
    return value if value.strip() else None


def get_author(record: dict[str, Any]) -> tuple[str | None, str | None, dict[str, Any]]:
    author = record.get("author")
    if isinstance(author, dict):
        canonical = text_value(author.get("canonical"))
        recorded = text_value(author.get("recorded"))
        return canonical or recorded, recorded or canonical, author
    if isinstance(author, str):
        return text_value(author), text_value(author), {}
    return None, None, {}


def get_poem_lines(record: dict[str, Any]) -> list[str]:
    poem = record.get("poem")
    if isinstance(poem, list):
        return [str(line) for line in poem if line is not None and str(line).strip()]
    if isinstance(poem, str):
        return [line for line in poem.splitlines() if line.strip()]
    return []


def stable_text_key(value: str | None) -> str:
    if value is None:
        return ""
    return value.strip()


def exact_poem_key(lines: list[str]) -> str:
    # Ignore whitespace and line-break differences only; preserve punctuation and characters.
    return "".join(line.strip() for line in lines)


def safe_filename(value: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    cleaned = cleaned.strip(" .")
    return cleaned or "record"


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def format_notes(notes: Any) -> str:
    if notes is None or notes == [] or notes == "":
        return ""
    if isinstance(notes, list):
        blocks = []
        for index, item in enumerate(notes, start=1):
            if isinstance(item, dict):
                header = f"注释 {index}"
                if item.get("content"):
                    header += f"：{item['content']}"
                details = []
                if item.get("context"):
                    details.append(f"上下文：{item['context']}")
                if item.get("original_title"):
                    details.append(f"原始题名：{item['original_title']}")
                if details:
                    header += "\n" + "\n".join(details)
                blocks.append(header)
            else:
                blocks.append(f"注释 {index}：{item}")
        return "\n\n".join(blocks)
    return json_text(notes)


def format_variants(record: dict[str, Any]) -> str:
    fields = {
        key: value for key, value in record.items()
        if "variant" in key.lower() or "異文" in key
    }
    return json_text(fields) if fields else ""


def get_license_label(metadata: dict[str, Any]) -> str:
    value = metadata.get("license")
    if isinstance(value, dict):
        return str(value.get("id") or value.get("title") or "unknown")
    if isinstance(value, str) and value:
        return value
    return "cc-by-sa-4.0"


def write_txt(path: Path, record: dict[str, Any], poem_id: str,
              source_version: str, license_label: str,
              quality_flags: list[str]) -> None:
    canonical, recorded, _ = get_author(record)
    title = text_value(record.get("title"))
    volume = record.get("volume")
    poem_lines = get_poem_lines(record)
    part_index = record.get("part_index")
    total_parts = record.get("total_parts")

    sections = [
        "唐诗原文记录",
        "=" * 32,
        f"诗名：{title or '（来源记录未提供题名）'}",
        f"作者：{recorded or '（来源记录未提供作者）'}",
    ]
    if canonical and recorded and canonical != recorded:
        sections.append(f"规范作者名称：{canonical}")
    sections.extend([
        f"《全唐诗》卷次（来源字段）：{volume if volume is not None else '未提供'}",
        f"来源记录 UID：{record.get('uid') or '未提供'}",
        f"项目记录 ID：{poem_id}",
    ])
    if part_index is not None or total_parts is not None:
        sections.append(
            f"组诗分篇信息：第{part_index if part_index is not None else '未提供'}篇 / "
            f"共{total_parts if total_parts is not None else '未提供'}篇"
        )
    sections.extend(["", "【原始诗文】", "\n".join(poem_lines) if poem_lines else "（来源记录未提供正文）"])

    preface = record.get("preface")
    if preface not in (None, ""):
        sections.extend(["", "【序文】", str(preface)])

    notes = format_notes(record.get("notes"))
    if notes:
        sections.extend(["", "【注释及相关记录】", notes])

    variants = format_variants(record)
    if variants:
        sections.extend(["", "【异文相关字段（保留来源原始结构）】", variants])

    sections.extend([
        "",
        "【来源与处理说明】",
        "数据集：OpenQTS",
        f"数据发布 DOI：{DOI}",
        f"数据集版本标识：{source_version}",
        f"来源文件：{SOURCE_JSON}",
        f"数据许可：{license_label}",
        "原始诗文字形及行序按来源记录保留；本文件未进行简繁转换、标点改写或文本校勘。",
        "卷次是来源数据提供的定位字段，不代表本项目已逐条完成独立底本校勘。",
    ])
    if quality_flags:
        sections.extend(["", "【数据质量提示】", *[f"- {flag}" for flag in quality_flags]])
    sections.append("")
    path.write_text("\n".join(sections), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build normalized JSONL and per-record TXT files from OpenQTS.")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--jsonl", default=str(DEFAULT_JSONL))
    parser.add_argument("--txt-dir", default=str(DEFAULT_TXT_DIR))
    parser.add_argument("--duplicates", default=str(DEFAULT_DUPLICATES))
    parser.add_argument("--report-json", default=str(DEFAULT_REPORT_JSON))
    parser.add_argument("--report-md", default=str(DEFAULT_REPORT_MD))
    args = parser.parse_args()

    archive_path = Path(args.archive)
    if not archive_path.exists():
        print(f"ERROR: archive not found: {archive_path}", file=sys.stderr)
        return 1

    source_metadata: dict[str, Any] = {}
    metadata_path = Path(args.metadata)
    if metadata_path.exists():
        try:
            source_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"WARNING: could not read Zenodo metadata sidecar: {exc}")

    source_version = (
        f"zenodo:{source_metadata.get('doi') or DOI}"
        f":version-index:{source_metadata.get('record_version') or 'not-recorded'}"
    )
    license_label = get_license_label(source_metadata)

    print(f"Reading source records from: {archive_path}")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            if SOURCE_JSON not in archive.namelist():
                raise FileNotFoundError(f"{SOURCE_JSON} not found inside archive")
            records = extract_records(load_json_member(archive, SOURCE_JSON))
    except zipfile.BadZipFile:
        print("ERROR: source archive is not a valid ZIP file.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: could not read source records: {exc}", file=sys.stderr)
        return 1

    uid_counts = collections.Counter(
        str(record.get("uid")) for record in records
        if record.get("uid") not in (None, "")
    )
    title_author_members: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    text_members: dict[str, list[int]] = collections.defaultdict(list)

    for index, record in enumerate(records):
        canonical, recorded, _ = get_author(record)
        title_key = stable_text_key(text_value(record.get("title")))
        author_key = stable_text_key(canonical or recorded)
        if title_key and author_key:
            title_author_members[(title_key, author_key)].append(index)
        poem_key = exact_poem_key(get_poem_lines(record))
        if poem_key:
            text_members[poem_key].append(index)

    title_author_groups: dict[int, str] = {}
    title_author_review = []
    duplicate_title_author = [
        (key, idxs) for key, idxs in title_author_members.items() if len(idxs) > 1
    ]
    duplicate_title_author.sort(key=lambda item: (-len(item[1]), item[0][0], item[0][1]))
    for group_number, (key, indices) in enumerate(duplicate_title_author, start=1):
        group_id = f"TA{group_number:05d}"
        members = []
        for index in indices:
            title_author_groups[index] = group_id
            record = records[index]
            canonical, recorded, _ = get_author(record)
            members.append({
                "uid": record.get("uid"),
                "title": record.get("title"),
                "author": canonical or recorded,
                "volume": record.get("volume"),
                "part_index": record.get("part_index"),
                "total_parts": record.get("total_parts"),
            })
        title_author_review.append({
            "group_id": group_id,
            "candidate_type": "same_normalized_title_and_author",
            "title": key[0],
            "author": key[1],
            "record_count": len(indices),
            "records": members,
            "review_required": True,
        })

    text_groups: dict[int, str] = {}
    text_review = []
    duplicate_text = [(key, idxs) for key, idxs in text_members.items() if len(idxs) > 1]
    duplicate_text.sort(key=lambda item: (-len(item[1]), item[0]))
    for group_number, (text_key, indices) in enumerate(duplicate_text, start=1):
        group_id = f"TX{group_number:05d}"
        members = []
        for index in indices:
            text_groups[index] = group_id
            record = records[index]
            canonical, recorded, _ = get_author(record)
            members.append({
                "uid": record.get("uid"),
                "title": record.get("title"),
                "author": canonical or recorded,
                "volume": record.get("volume"),
            })
        text_review.append({
            "group_id": group_id,
            "candidate_type": "same_text_ignoring_whitespace_only",
            "record_count": len(indices),
            "records": members,
            "review_required": True,
        })

    jsonl_path = Path(args.jsonl)
    txt_root = Path(args.txt_dir)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    txt_root.mkdir(parents=True, exist_ok=True)

    used_poem_ids: collections.Counter[str] = collections.Counter()
    authors = set()
    volumes = set()
    missing_titles = []
    uid_missing_count = 0
    uid_duplicate_extra_count = 0
    txt_written = 0
    source_extra_keys = set()

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as jsonl:
        for index, record in enumerate(records):
            uid_raw = record.get("uid")
            uid = text_value(uid_raw)
            if uid is None:
                uid_missing_count += 1
                digest = hashlib.sha256(
                    json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()[:16]
                uid = f"generated-{digest}"

            base_poem_id = f"openqts:{uid}"
            used_poem_ids[base_poem_id] += 1
            poem_id = base_poem_id
            if used_poem_ids[base_poem_id] > 1:
                uid_duplicate_extra_count += 1
                poem_id = f"{base_poem_id}#record-{used_poem_ids[base_poem_id]}"

            canonical, recorded, author_metadata = get_author(record)
            if canonical:
                authors.add(canonical)
            volume = record.get("volume")
            if volume is not None:
                volumes.add(str(volume))
            title = text_value(record.get("title"))
            poem_lines = get_poem_lines(record)
            flags = []

            if not title:
                flags.append("missing_title_source_record")
                missing_titles.append({
                    "uid": uid_raw,
                    "volume": volume,
                    "author": canonical or recorded,
                    "poem_preview": poem_lines[:4],
                })
            if index in title_author_groups:
                flags.append(f"same_title_author_candidate:{title_author_groups[index]}")
            if index in text_groups:
                flags.append(f"exact_text_candidate:{text_groups[index]}")
            if uid_raw in (None, ""):
                flags.append("missing_source_uid_generated_project_id")
            if uid_counts.get(str(uid_raw), 0) > 1:
                flags.append("duplicate_source_uid")

            variant_source_fields = {
                key: value for key, value in record.items()
                if "variant" in key.lower() or "異文" in key
            }
            variants = record.get("variants", [])
            if variants is None:
                variants = []
            elif not isinstance(variants, list):
                variants = [variants]

            known_fields = {
                "uid", "volume", "author", "title", "poem",
                "notes", "preface", "part_index", "total_parts",
            }
            source_extra_keys.update(
                key for key in record
                if key not in known_fields and key not in variant_source_fields
            )

            normalized = {
                "schema_version": "0.3",
                "poem_id": poem_id,
                "source_dataset": "OpenQTS",
                "source_dataset_version": source_version,
                "source_record_id": uid_raw,
                "title": title,
                "author_canonical": canonical,
                "author_recorded": recorded,
                "author_metadata": author_metadata,
                "collection": "全唐诗",
                "volume": volume,
                "poem_lines_original": poem_lines,
                "poem_text_original": "\n".join(poem_lines),
                "poem_text_simplified": None,
                "retrieval_text": None,
                "part_index": record.get("part_index"),
                "total_parts": record.get("total_parts"),
                "preface": record.get("preface"),
                "notes": record.get("notes") if record.get("notes") is not None else [],
                "variants": variants,
                "variant_source_fields": variant_source_fields,
                "source_work": "中国维基文库《全唐诗》（按 OpenQTS 项目来源说明）",
                "source_locator": {"collection": "全唐诗", "volume": volume},
                "source_url": None,
                "source_license": license_label,
                "validation_status": "pending_manual_source_check",
                "validation_notes": ["已完成结构化读取；尚未与独立底本逐条校勘。"],
                "quality_flags": flags,
                "source_extra_fields": {
                    key: value for key, value in record.items()
                    if key not in known_fields and key not in variant_source_fields
                },
                "source_raw": record,
            }
            jsonl.write(json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n")

            volume_dir = f"volume_{int(volume):03d}" if str(volume).isdigit() else "volume_unknown"
            txt_path = txt_root / volume_dir / f"{safe_filename(uid)}.txt"
            txt_path.parent.mkdir(parents=True, exist_ok=True)
            write_txt(txt_path, record, poem_id, source_version, license_label, flags)
            txt_written += 1

    duplicates = {
        "source_dataset": "OpenQTS",
        "source_dataset_version": source_version,
        "policy": "All source records are retained. Candidate groups are review lists only; no automatic deduplication or deletion.",
        "same_title_author_candidate_group_count": len(title_author_review),
        "same_title_author_candidate_groups": title_author_review,
        "exact_text_candidate_group_count": len(text_review),
        "exact_text_candidate_groups": text_review,
        "missing_title_record_count": len(missing_titles),
        "missing_title_records": missing_titles,
    }
    duplicates_path = Path(args.duplicates)
    duplicates_path.parent.mkdir(parents=True, exist_ok=True)
    duplicates_path.write_text(json.dumps(duplicates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "source_archive": str(archive_path).replace("\\", "/"),
        "source_json": SOURCE_JSON,
        "source_dataset": "OpenQTS",
        "source_dataset_version": source_version,
        "source_license": license_label,
        "source_record_count": len(records),
        "jsonl_record_count": len(records),
        "txt_file_count": txt_written,
        "unique_canonical_author_count": len(authors),
        "volume_count": len(volumes),
        "missing_title_record_count": len(missing_titles),
        "missing_source_uid_count": uid_missing_count,
        "duplicate_source_uid_extra_record_count": uid_duplicate_extra_count,
        "same_title_author_candidate_group_count": len(title_author_review),
        "exact_text_candidate_group_count": len(text_review),
        "original_text_preserved": True,
        "simplified_text_generated": False,
        "source_records_deleted": 0,
        "outputs": {
            "jsonl": str(jsonl_path).replace("\\", "/"),
            "txt_directory": str(txt_root).replace("\\", "/"),
            "duplicate_review": str(duplicates_path).replace("\\", "/"),
        },
        "source_extra_fields": sorted(source_extra_keys),
        "notes": [
            "A source record is not necessarily a distinct literary work.",
            "Same-title/author and same-text groups are candidates for review, not proven duplicates.",
            "All original records and the complete source_raw object are retained in JSONL.",
            "No simplification, punctuation change, emendation or source-text correction was performed.",
            "TXT filenames use source UID to avoid collisions and Windows-illegal characters.",
        ],
    }
    report_json_path = Path(args.report_json)
    report_md_path = Path(args.report_md)
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report_md = [
        "# 唐诗知识库构建报告（V0.3）",
        "",
        f"- 原始来源记录数：{len(records):,}",
        f"- JSONL记录数：{len(records):,}",
        f"- TXT文件数：{txt_written:,}",
        f"- 规范作者名称数：{len(authors):,}",
        f"- 卷次数：{len(volumes):,}",
        f"- 缺失题名记录：{len(missing_titles):,}",
        f"- 同名同作者候选组：{len(title_author_review):,}",
        f"- 正文完全相同候选组：{len(text_review):,}",
        f"- 数据许可：{license_label}",
        "",
        "## 输出文件",
        "",
        f"- JSONL：{jsonl_path}",
        f"- TXT目录：{txt_root}",
        f"- 候选复核清单：{duplicates_path}",
        "",
        "## 数据处理原则",
        "",
        "- 全部来源记录保留，不自动去重、不删除。",
        "- 原始繁简字形、诗句行序及来源字段保留。",
        "- 简体检索文本暂不生成，后续单独处理并保留原文。",
        "- 每个TXT文件以来源UID命名，按卷次分目录保存。",
        "- 题名缺失和重复候选均以质量标记呈现，不由程序自行补写或裁决。",
        "- JSONL中的source_raw保留完整来源记录，便于追溯。",
        "",
    ]
    report_md_path.write_text("\n".join(report_md), encoding="utf-8")

    print("Corpus build completed.")
    print(f"Source records: {len(records):,}")
    print(f"JSONL records: {len(records):,}")
    print(f"TXT files: {txt_written:,}")
    print(f"Canonical authors: {len(authors):,}")
    print(f"Volumes: {len(volumes):,}")
    print(f"Missing titles: {len(missing_titles):,}")
    print(f"Same title/author candidate groups: {len(title_author_review):,}")
    print(f"Exact text candidate groups: {len(text_review):,}")
    print(f"License: {license_label}")
    print(f"JSONL: {jsonl_path}")
    print(f"TXT directory: {txt_root}")
    print(f"Duplicate review: {duplicates_path}")
    print(f"Build report: {report_md_path}")
    print("No source records were deleted or deduplicated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
