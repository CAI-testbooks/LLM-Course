#!/usr/bin/env python3
"""Extract source-preserving evidence for eight V1.0 Tang-poetry review cases.

This script is read-only with respect to the V1.0 input JSONL files and raw
source datasets. It writes a separate evidence package for manual review.
Python 3.10+; standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data/processed/v1"
DEFAULT_OUT_DIR = DEFAULT_DATA_DIR / "evidence_review_round1"

INPUT_FILES = {
    "source_datasets": "source_datasets.jsonl",
    "source_records": "source_records.jsonl",
    "source_occurrences": "source_occurrences.jsonl",
    "text_versions": "text_versions.jsonl",
    "work_candidates": "work_candidates.jsonl",
}

# These IDs were copied from the user's V1.0 HIGH-priority audit samples.
# They are selection anchors only; the script does not adjudicate any identity.
CASES: list[dict[str, Any]] = [
    {
        "case_id": "01_late_summer_encounter",
        "label": "晚夏逢友人：作者归属与文本异文",
        "purpose": "核对李昌符、楊凝两种作者记录，以及纔/才、徧/遍等文本差异。",
        "candidate_ids": [
            "WKC-E02D7D6E21B90A2DFAC4903D5651C0D9C7C68E82537429AF2ACA5367EF699C75",
            "WKC-98DD3C41D38A34D5E6546AE1EB4255C049BDD3BE8479DF3E2235628D34A83880",
        ],
        "record_filters": [
            {"title_exact": ["晚夏逢友人"]},
        ],
    },
    {
        "case_id": "02_wang_zhaojun",
        "label": "王昭君：明确作者与无名氏归属差异",
        "purpose": "核对崔國輔与無名氏等来源记录的题名、作者和原文证据。",
        "candidate_ids": [
            "WKC-6972DA75748F2D7E9A49228DF56D82E8BB2216CD6EF5314BF8EFDDD77C957B37",
            "WKC-6788AA08CE224E515B6E5609E3714EE2CB238895D87F168A6795A83B89074EEF",
        ],
        "record_filters": [
            {"title_contains": ["王昭君"]},
        ],
    },
    {
        "case_id": "03_da_chaoshi",
        "label": "答朝士：B2跨卷次与异常字符核验",
        "purpose": "核对贺知章《答朝士》的来源卷次、原始字段和疑似异常前缀 fk。",
        "candidate_ids": [
            "WKC-163749130D8257940CB44EA6817777952675565D94B8D30C61A7FC3C5A0DC79E",
        ],
        "record_filters": [
            {"title_exact": ["答朝士"]},
        ],
    },
    {
        "case_id": "04_dai_jingji_yuebin",
        "label": "代京妓越宾答徐铉：作者归属与题名异文",
        "purpose": "核对徐鉉、鍾謨等作者字段以及代京妓越賓答徐鉉、代鍾答等题名变体。",
        "candidate_ids": [
            "WKC-267367CEB8D7D411BD93B50A8DEE149D587A5C9C580E1BFAA45DF5A8E4F451BB",
        ],
        "record_filters": [
            {"title_contains": ["代京妓越賓", "代京妓越宾"]},
            {"title_exact": ["代鍾答", "代鐘答"]},
        ],
    },
    {
        "case_id": "05_author_name_variants",
        "label": "李群玉、吕岩：作者姓名异体字核验",
        "purpose": "核对李羣玉/李群玉、呂岩/呂巖等姓名写法是否指向同一作者实体。",
        "candidate_ids": [
            "WKC-AA1D919C8BA455CF312DFBA8B6CE9D49BC5041F9EA100EBB6B20CC24D6E40B36",
            "WKC-39E1A6D77329911433C6C80FE0B4A75412F3085E26ED38D7A832478BEC250678",
        ],
        "record_filters": [
            {"title_exact": ["古詞"], "author_any": ["李羣玉", "李群玉"]},
            {"title_exact": ["題東都妓館壁"], "author_any": ["呂岩", "呂巖"]},
        ],
    },
    {
        "case_id": "06_hanshan_poems_303",
        "label": "寒山《诗三百三首》：664个段落元素结构核验",
        "purpose": "检查806.json中664个paragraph元素的组织方式；不得按段落数量自动拆分。",
        "candidate_ids": [],
        "record_filters": [
            {"title_exact": ["詩三百三首"], "author_any": ["寒山"]},
            {"file_suffix": ["/806.json"], "author_any": ["寒山"]},
        ],
    },
    {
        "case_id": "07_libai_gufeng",
        "label": "李白《古风》：204个段落元素结构核验",
        "purpose": "检查161.json中《古风》的段落结构及原始字段，不预设每个段落对应一首诗。",
        "candidate_ids": [],
        "record_filters": [
            {"title_exact": ["古風"], "author_any": ["李白"]},
            {"file_suffix": ["/161.json"], "author_any": ["李白"]},
        ],
    },
    {
        "case_id": "08_gongci_collections",
        "label": "宫词系列：不同作者作品集结构核验",
        "purpose": "核对花蕊夫人、王建、和凝、王涯等宫词系列记录的来源和段落结构。",
        "candidate_ids": [],
        "record_filters": [
            {"title_contains": ["宮詞", "宫词"]},
        ],
    },
]

OUTPUT_FILES = [
    "source_datasets.jsonl",
    "source_records.jsonl",
    "source_occurrences.jsonl",
    "text_versions.jsonl",
    "work_candidates.jsonl",
    "case_summary.csv",
    "case_links.csv",
    "source_record_index.csv",
    "occurrence_index.csv",
    "candidate_index.csv",
    "evidence_manifest.json",
    "evidence_review_report.md",
    "README.md",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def norm_label(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).strip()


def iter_jsonl(path: Path) -> Iterable[tuple[int, str, dict[str, Any]]]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}:{line_number}: {exc.msg} (column {exc.colno})"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            yield line_number, line, row


def write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def record_meta_from_row(row: dict[str, Any]) -> dict[str, Any]:
    locator = row.get("source_locator") or {}
    fields = row.get("extracted_fields") or {}
    segments = fields.get("text_segments_as_recorded")
    if not isinstance(segments, list):
        segments = []
    return {
        "source_record_id": row.get("source_record_id"),
        "source_dataset_id": row.get("source_dataset_id"),
        "source_release_id": row.get("source_release_id"),
        "source_file_path": locator.get("source_file_path"),
        "record_index_zero_based": locator.get("record_index_zero_based"),
        "json_pointer": locator.get("json_pointer"),
        "source_native_id": locator.get("source_native_id"),
        "volume_file_number": locator.get("volume_file_number"),
        "title_as_recorded": fields.get("title_as_recorded"),
        "author_name_as_recorded": fields.get("author_name_as_recorded"),
        "volume_as_recorded": fields.get("volume_as_recorded"),
        "sequence_as_recorded": fields.get("sequence_as_recorded"),
        "segment_count": len(segments),
        "segment_semantics": fields.get("segment_semantics"),
        "content_field_name": fields.get("content_field_name"),
        "raw_record_sha256": row.get("raw_record_sha256"),
        "quality_flags": row.get("quality_flags") or [],
        "payload_keys": sorted((row.get("source_payload") or {}).keys()),
    }


def record_matches_filter(meta: dict[str, Any], rule: dict[str, Any]) -> bool:
    title = norm_label(meta.get("title_as_recorded"))
    author = norm_label(meta.get("author_name_as_recorded"))
    file_path = str(meta.get("source_file_path") or "")

    exact_titles = [norm_label(x) for x in rule.get("title_exact", [])]
    if exact_titles and title not in exact_titles:
        return False

    title_terms = [norm_label(x) for x in rule.get("title_contains", [])]
    if title_terms and not any(term in title for term in title_terms):
        return False

    authors = [norm_label(x) for x in rule.get("author_any", [])]
    if authors and author not in authors:
        return False

    suffixes = [str(x) for x in rule.get("file_suffix", [])]
    if suffixes and not any(file_path.endswith(suffix) for suffix in suffixes):
        return False

    return True


def record_matches_case(meta: dict[str, Any], case: dict[str, Any]) -> bool:
    return any(
        record_matches_filter(meta, rule)
        for rule in case.get("record_filters", [])
    )


def load_record_metadata(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for _, _, row in iter_jsonl(path):
        meta = record_meta_from_row(row)
        record_id = str(meta.get("source_record_id") or "")
        if not record_id:
            raise ValueError(f"SourceRecord without source_record_id in {path}")
        if record_id in result:
            duplicates += 1
        result[record_id] = meta
    if duplicates:
        raise ValueError(f"Duplicate SourceRecord IDs found: {duplicates}")
    return result


def load_occurrence_index(
    path: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, list[str]],
    dict[str, list[str]],
    int,
]:
    occurrences: dict[str, dict[str, Any]] = {}
    by_record: dict[str, list[str]] = defaultdict(list)
    by_candidate: dict[str, list[str]] = defaultdict(list)
    duplicates = 0

    for _, _, row in iter_jsonl(path):
        occurrence_id = str(row.get("source_occurrence_id") or "")
        record_id = str(row.get("source_record_id") or "")
        if not occurrence_id or not record_id:
            raise ValueError(f"SourceOccurrence missing identity fields in {path}")
        if occurrence_id in occurrences:
            duplicates += 1
            continue
        candidate_id = row.get("candidate_work_id")
        meta = {
            "source_occurrence_id": occurrence_id,
            "source_record_id": record_id,
            "candidate_work_id": candidate_id,
            "title_as_recorded": row.get("title_as_recorded"),
            "author_name_as_recorded": row.get("author_name_as_recorded"),
            "occurrence_kind": row.get("occurrence_kind"),
            "segmentation_status": row.get("segmentation_status"),
            "occurrence_locator": row.get("occurrence_locator") or {},
            "part_index": row.get("part_index"),
            "total_parts": row.get("total_parts"),
            "text_version_ids": row.get("text_version_ids") or [],
            "quality_flags": row.get("quality_flags") or [],
        }
        occurrences[occurrence_id] = meta
        by_record[record_id].append(occurrence_id)
        if isinstance(candidate_id, str) and candidate_id:
            by_candidate[candidate_id].append(occurrence_id)

    return occurrences, by_record, by_candidate, duplicates


def expand_case(
    seed_record_ids: set[str],
    seed_candidate_ids: set[str],
    occurrences: dict[str, dict[str, Any]],
    by_record: dict[str, list[str]],
    by_candidate: dict[str, list[str]],
) -> tuple[set[str], set[str], set[str]]:
    """Expand record/candidate links without making any identity decision."""
    selected_records = set(seed_record_ids)
    selected_candidates = set(seed_candidate_ids)
    selected_occurrences: set[str] = set()

    queue: deque[tuple[str, str]] = deque()
    queue.extend(("record", value) for value in sorted(selected_records))
    queue.extend(("candidate", value) for value in sorted(selected_candidates))

    while queue:
        kind, key = queue.popleft()
        occurrence_ids = by_record.get(key, []) if kind == "record" else by_candidate.get(key, [])
        for occurrence_id in occurrence_ids:
            if occurrence_id in selected_occurrences:
                continue
            selected_occurrences.add(occurrence_id)
            meta = occurrences[occurrence_id]

            record_id = str(meta["source_record_id"])
            if record_id not in selected_records:
                selected_records.add(record_id)
                queue.append(("record", record_id))

            candidate_id = meta.get("candidate_work_id")
            if isinstance(candidate_id, str) and candidate_id and candidate_id not in selected_candidates:
                selected_candidates.add(candidate_id)
                queue.append(("candidate", candidate_id))

    return selected_records, selected_occurrences, selected_candidates


def copy_selected_jsonl(
    source_path: Path,
    target_path: Path,
    selected_ids: set[str] | None,
    id_field: str,
) -> tuple[int, list[dict[str, Any]]]:
    """Copy original JSONL lines verbatim; return count and parsed selected rows."""
    count = 0
    parsed_rows: list[dict[str, Any]] = []
    with source_path.open("r", encoding="utf-8-sig") as source, target_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as target:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {source_path}:{line_number}: {exc.msg}"
                ) from exc
            if selected_ids is None or str(row.get(id_field) or "") in selected_ids:
                target.write(line.rstrip("\r\n") + "\n")
                count += 1
                parsed_rows.append(row)
    return count, parsed_rows


def ascii_runs(text: str, limit: int = 20) -> str:
    values: list[str] = []
    seen: set[str] = set()
    for value in re.findall(r"[A-Za-z]{1,16}", text or ""):
        if value not in seen:
            seen.add(value)
            values.append(value)
        if len(values) >= limit:
            break
    return " | ".join(values)


def leading_ascii_prefix(text: str) -> str:
    match = re.match(r"^\s*([A-Za-z]{1,16})", text or "")
    return match.group(1) if match else ""


def preview(text: str, limit: int = 240) -> str:
    return (text or "").replace("\r", "").replace("\n", " ↵ ")[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract eight source-preserving evidence review cases from V1.0 JSONL."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting this script's named output files in an existing output directory.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    missing = [
        data_dir / filename
        for filename in INPUT_FILES.values()
        if not (data_dir / filename).is_file()
    ]
    if missing:
        print("ERROR: missing V1.0 input files:", file=sys.stderr)
        for path in missing:
            print(f"- {path}", file=sys.stderr)
        return 2

    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(
            f"ERROR: output directory is not empty: {out_dir}\n"
            "Choose a new --out-dir or rerun with --force after checking its contents.",
            file=sys.stderr,
        )
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    records_path = data_dir / INPUT_FILES["source_records"]
    occurrences_path = data_dir / INPUT_FILES["source_occurrences"]
    versions_path = data_dir / INPUT_FILES["text_versions"]
    candidates_path = data_dir / INPUT_FILES["work_candidates"]
    datasets_path = data_dir / INPUT_FILES["source_datasets"]

    print("Loading lightweight SourceRecord index...")
    record_meta = load_record_metadata(records_path)
    print(f"SourceRecord metadata indexed: {len(record_meta):,}")

    print("Loading SourceOccurrence relationship index...")
    occurrences, by_record, by_candidate, duplicate_occurrences = load_occurrence_index(
        occurrences_path
    )
    if duplicate_occurrences:
        raise ValueError(f"Duplicate SourceOccurrence IDs found: {duplicate_occurrences}")
    print(f"SourceOccurrence metadata indexed: {len(occurrences):,}")

    case_results: list[dict[str, Any]] = []
    record_case_map: dict[str, set[str]] = defaultdict(set)
    occurrence_case_map: dict[str, set[str]] = defaultdict(set)
    candidate_case_map: dict[str, set[str]] = defaultdict(set)

    for case in CASES:
        seed_records = {
            record_id
            for record_id, meta in record_meta.items()
            if record_matches_case(meta, case)
        }
        seed_candidates = set(case.get("candidate_ids", []))
        selected_records, selected_occurrences, selected_candidates = expand_case(
            seed_records,
            seed_candidates,
            occurrences,
            by_record,
            by_candidate,
        )

        for value in selected_records:
            record_case_map[value].add(case["case_id"])
        for value in selected_occurrences:
            occurrence_case_map[value].add(case["case_id"])
        for value in selected_candidates:
            candidate_case_map[value].add(case["case_id"])

        dataset_ids = sorted({
            str(record_meta[record_id].get("source_dataset_id"))
            for record_id in selected_records
            if record_id in record_meta
        })
        missing_seed_candidates = sorted(
            candidate_id
            for candidate_id in seed_candidates
            if candidate_id not in by_candidate
        )
        case_results.append({
            "case_id": case["case_id"],
            "label": case["label"],
            "purpose": case["purpose"],
            "seed_source_record_count": len(seed_records),
            "seed_candidate_ids": sorted(seed_candidates),
            "source_record_ids": sorted(selected_records),
            "source_occurrence_ids": sorted(selected_occurrences),
            "candidate_work_ids": sorted(selected_candidates),
            "source_dataset_ids": dataset_ids,
            "missing_seed_candidate_ids_in_occurrences": missing_seed_candidates,
        })

    selected_record_ids = set(record_case_map)
    selected_occurrence_ids = set(occurrence_case_map)
    selected_candidate_ids = set(candidate_case_map)

    print("Copying selected SourceRecord rows and full source_payload values...")
    record_count, _ = copy_selected_jsonl(
        records_path,
        out_dir / "source_records.jsonl",
        selected_record_ids,
        "source_record_id",
    )
    print("Copying selected SourceOccurrence rows...")
    occurrence_count, _ = copy_selected_jsonl(
        occurrences_path,
        out_dir / "source_occurrences.jsonl",
        selected_occurrence_ids,
        "source_occurrence_id",
    )
    print("Copying linked TextVersion rows...")
    version_count, version_rows = copy_selected_jsonl(
        versions_path,
        out_dir / "text_versions.jsonl",
        selected_occurrence_ids,
        "source_occurrence_id",
    )
    print("Copying linked WorkCandidate rows...")
    candidate_count, candidate_rows = copy_selected_jsonl(
        candidates_path,
        out_dir / "work_candidates.jsonl",
        selected_candidate_ids,
        "candidate_work_id",
    )
    dataset_count, _ = copy_selected_jsonl(
        datasets_path,
        out_dir / "source_datasets.jsonl",
        None,
        "source_dataset_id",
    )

    candidate_rows_by_id = {
        str(row.get("candidate_work_id")): row for row in candidate_rows
    }
    versions_by_occurrence: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in version_rows:
        occurrence_id = str(row.get("source_occurrence_id") or "")
        version_kind = str(row.get("version_kind") or "")
        versions_by_occurrence[occurrence_id][version_kind] = row

    case_summary_rows = []
    case_link_rows = []
    for result in case_results:
        case_id = result["case_id"]
        case_summary_rows.append({
            "case_id": case_id,
            "label": result["label"],
            "seed_source_record_count": result["seed_source_record_count"],
            "source_record_count": len(result["source_record_ids"]),
            "source_occurrence_count": len(result["source_occurrence_ids"]),
            "candidate_count": len(result["candidate_work_ids"]),
            "source_dataset_ids": " | ".join(result["source_dataset_ids"]),
            "missing_seed_candidate_ids": " | ".join(
                result["missing_seed_candidate_ids_in_occurrences"]
            ),
            "purpose": result["purpose"],
        })
        for record_id in result["source_record_ids"]:
            case_link_rows.append({
                "case_id": case_id,
                "entity_type": "SourceRecord",
                "entity_id": record_id,
            })
        for occurrence_id in result["source_occurrence_ids"]:
            case_link_rows.append({
                "case_id": case_id,
                "entity_type": "SourceOccurrence",
                "entity_id": occurrence_id,
            })
        for candidate_id in result["candidate_work_ids"]:
            case_link_rows.append({
                "case_id": case_id,
                "entity_type": "WorkCandidate",
                "entity_id": candidate_id,
            })

    write_csv(
        out_dir / "case_summary.csv",
        [
            "case_id", "label", "seed_source_record_count", "source_record_count",
            "source_occurrence_count", "candidate_count", "source_dataset_ids",
            "missing_seed_candidate_ids", "purpose",
        ],
        case_summary_rows,
    )
    write_csv(
        out_dir / "case_links.csv",
        ["case_id", "entity_type", "entity_id"],
        case_link_rows,
    )

    source_record_index_rows = []
    for record_id in sorted(selected_record_ids):
        meta = record_meta.get(record_id)
        if not meta:
            continue
        source_record_index_rows.append({
            "source_record_id": record_id,
            "case_ids": " | ".join(sorted(record_case_map[record_id])),
            "source_dataset_id": meta.get("source_dataset_id"),
            "source_release_id": meta.get("source_release_id"),
            "source_file_path": meta.get("source_file_path"),
            "record_index_zero_based": meta.get("record_index_zero_based"),
            "json_pointer": meta.get("json_pointer"),
            "source_native_id": meta.get("source_native_id"),
            "title_as_recorded": meta.get("title_as_recorded"),
            "author_name_as_recorded": meta.get("author_name_as_recorded"),
            "volume_as_recorded": meta.get("volume_as_recorded"),
            "sequence_as_recorded": meta.get("sequence_as_recorded"),
            "segment_count": meta.get("segment_count"),
            "segment_semantics": meta.get("segment_semantics"),
            "content_field_name": meta.get("content_field_name"),
            "raw_record_sha256": meta.get("raw_record_sha256"),
            "quality_flags": " | ".join(meta.get("quality_flags") or []),
            "source_payload_keys": " | ".join(meta.get("payload_keys") or []),
        })
    write_csv(
        out_dir / "source_record_index.csv",
        [
            "source_record_id", "case_ids", "source_dataset_id", "source_release_id",
            "source_file_path", "record_index_zero_based", "json_pointer",
            "source_native_id", "title_as_recorded", "author_name_as_recorded",
            "volume_as_recorded", "sequence_as_recorded", "segment_count",
            "segment_semantics", "content_field_name", "raw_record_sha256",
            "quality_flags", "source_payload_keys",
        ],
        source_record_index_rows,
    )

    occurrence_index_rows = []
    for occurrence_id in sorted(selected_occurrence_ids):
        meta = occurrences.get(occurrence_id)
        if not meta:
            continue
        parent = record_meta.get(str(meta.get("source_record_id")), {})
        versions = versions_by_occurrence.get(occurrence_id, {})
        raw_version = versions.get("source_verbatim", {})
        normalized_version = versions.get("match_normalized", {})
        raw_text = str(raw_version.get("text_content") or "")
        normalized_text = str(normalized_version.get("text_content") or "")
        locator = meta.get("occurrence_locator") or {}
        occurrence_index_rows.append({
            "source_occurrence_id": occurrence_id,
            "case_ids": " | ".join(sorted(occurrence_case_map[occurrence_id])),
            "source_record_id": meta.get("source_record_id"),
            "source_dataset_id": parent.get("source_dataset_id"),
            "source_file_path": parent.get("source_file_path"),
            "record_index_zero_based": parent.get("record_index_zero_based"),
            "json_pointer": locator.get("json_pointer"),
            "fragment_index_zero_based": locator.get("fragment_index_zero_based"),
            "fragment_field_name": locator.get("fragment_field_name"),
            "title_as_recorded": meta.get("title_as_recorded"),
            "author_name_as_recorded": meta.get("author_name_as_recorded"),
            "source_volume_as_recorded": locator.get("source_volume_as_recorded"),
            "source_sequence_label": locator.get("source_sequence_label"),
            "occurrence_kind": meta.get("occurrence_kind"),
            "segmentation_status": meta.get("segmentation_status"),
            "part_index": meta.get("part_index"),
            "total_parts": meta.get("total_parts"),
            "candidate_work_id": meta.get("candidate_work_id"),
            "text_version_ids": " | ".join(meta.get("text_version_ids") or []),
            "raw_text_chars": len(raw_text),
            "normalized_text_chars": len(normalized_text),
            "raw_text_sha256": raw_version.get("text_sha256"),
            "normalized_text_sha256": normalized_version.get("text_sha256"),
            "leading_ascii_prefix": leading_ascii_prefix(raw_text),
            "ascii_alpha_runs": ascii_runs(raw_text),
            "raw_text_preview": preview(raw_text),
            "normalized_text_preview": preview(normalized_text),
        })
    write_csv(
        out_dir / "occurrence_index.csv",
        [
            "source_occurrence_id", "case_ids", "source_record_id",
            "source_dataset_id", "source_file_path", "record_index_zero_based",
            "json_pointer", "fragment_index_zero_based", "fragment_field_name",
            "title_as_recorded", "author_name_as_recorded",
            "source_volume_as_recorded", "source_sequence_label",
            "occurrence_kind", "segmentation_status", "part_index", "total_parts",
            "candidate_work_id", "text_version_ids", "raw_text_chars",
            "normalized_text_chars", "raw_text_sha256", "normalized_text_sha256",
            "leading_ascii_prefix", "ascii_alpha_runs", "raw_text_preview",
            "normalized_text_preview",
        ],
        occurrence_index_rows,
    )

    candidate_index_rows = []
    for candidate_id in sorted(selected_candidate_ids):
        row = candidate_rows_by_id.get(candidate_id)
        if not row:
            candidate_index_rows.append({
                "candidate_work_id": candidate_id,
                "case_ids": " | ".join(sorted(candidate_case_map[candidate_id])),
                "candidate_row_found": "NO",
            })
            continue
        review = row.get("review") or {}
        candidate_index_rows.append({
            "candidate_work_id": candidate_id,
            "case_ids": " | ".join(sorted(candidate_case_map[candidate_id])),
            "candidate_row_found": "YES",
            "candidate_status": row.get("candidate_status"),
            "candidate_basis": row.get("candidate_basis"),
            "review_priority": review.get("priority"),
            "review_status": review.get("status"),
            "source_occurrence_count": len(row.get("source_occurrence_ids") or []),
            "source_record_count": len(row.get("source_record_ids") or []),
            "source_dataset_ids": " | ".join(row.get("source_dataset_ids") or []),
            "source_partition_count": len(row.get("source_partition_ids") or []),
            "author_names_as_recorded": " | ".join(row.get("author_names_as_recorded") or []),
            "title_variants_as_recorded": " | ".join(row.get("title_variants_as_recorded") or []),
            "conflict_flags": " | ".join(row.get("conflict_flags") or []),
            "normalized_text_preview": preview(str(row.get("normalized_text") or "")),
        })
    write_csv(
        out_dir / "candidate_index.csv",
        [
            "candidate_work_id", "case_ids", "candidate_row_found",
            "candidate_status", "candidate_basis", "review_priority",
            "review_status", "source_occurrence_count", "source_record_count",
            "source_dataset_ids", "source_partition_count",
            "author_names_as_recorded", "title_variants_as_recorded",
            "conflict_flags", "normalized_text_preview",
        ],
        candidate_index_rows,
    )

    generated_at = utc_now()
    warnings = []
    for result in case_results:
        if result["seed_source_record_count"] == 0 and not result["seed_candidate_ids"]:
            warnings.append(f"No seed SourceRecord matched for {result['case_id']}.")
        if result["missing_seed_candidate_ids_in_occurrences"]:
            warnings.append(
                f"Some explicit candidate IDs had no SourceOccurrence link for {result['case_id']}."
            )

    manifest = {
        "report_name": "V1.0 eight-case source evidence extraction",
        "generated_at": generated_at,
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "read_only": True,
        "input_files": INPUT_FILES,
        "counts": {
            "source_datasets_copied": dataset_count,
            "source_records_copied": record_count,
            "source_occurrences_copied": occurrence_count,
            "text_versions_copied": version_count,
            "work_candidates_copied": candidate_count,
            "case_count": len(CASES),
            "case_link_rows": len(case_link_rows),
        },
        "cases": case_results,
        "warnings": warnings,
        "interpretation_limits": [
            "Selection by title, author string, file path or known candidate ID is only an evidence-retrieval rule.",
            "A WorkCandidate is an algorithmic text cluster, not a historically confirmed work.",
            "The script does not merge authors, works, titles, text variants or sequence numbers.",
            "SourceRecord JSONL lines are copied without rewriting; the original source_payload and raw_record_sha256 are retained.",
            "SourceOccurrence, TextVersion and WorkCandidate rows are copied without changing their fields.",
            "The source V1.0 JSONL files and raw source files are not modified.",
        ],
    }
    write_json(out_dir / "evidence_manifest.json", manifest)

    md = [
        "# V1.0 原始证据抽取报告（第一轮）",
        "",
        f"- 生成时间：{generated_at}",
        f"- 输入目录：{data_dir}",
        f"- 输出目录：{out_dir}",
        "- 处理方式：只读抽取；不修改原始数据和V1.0主数据。",
        "",
        "## 一、抽取规模",
        "",
        "| 数据对象 | 抽取数量 |",
        "|---|---:|",
        f"| SourceDataset | {dataset_count:,} |",
        f"| SourceRecord | {record_count:,} |",
        f"| SourceOccurrence | {occurrence_count:,} |",
        f"| TextVersion | {version_count:,} |",
        f"| WorkCandidate | {candidate_count:,} |",
        "",
        "## 二、八类重点核验样本",
        "",
        "| 样本 | SourceRecord | SourceOccurrence | WorkCandidate | 来源数据集 |",
        "|---|---:|---:|---:|---|",
    ]
    for result in case_results:
        md.append(
            f"| {result['label']} | {len(result['source_record_ids'])} | "
            f"{len(result['source_occurrence_ids'])} | {len(result['candidate_work_ids'])} | "
            f"{', '.join(result['source_dataset_ids']) or '未匹配'} |"
        )
    md += [
        "",
        "## 三、核验注意事项",
        "",
        "1. 先检查 source_record_index.csv 的来源文件、记录位置、JSON Pointer 和原始记录哈希。",
        "2. 再检查 occurrence_index.csv 的篇次、段落结构、原文预览及疑似ASCII字符。",
        "3. 完整原始载荷位于 source_records.jsonl；完整原文和规范化文本位于 text_versions.jsonl。",
        "4. candidate_index.csv 只用于追踪V1.0候选簇，不代表作品身份已经确认。",
        "5. 对作者归属、异体字、组诗拆分和篇次差异均保留待核验状态，不自动合并。",
        "",
        "## 四、输出文件",
        "",
        "| 文件 | 用途 |",
        "|---|---|",
        "| source_datasets.jsonl | 来源数据集登记 |",
        "| source_records.jsonl | 完整SourceRecord及source_payload |",
        "| source_occurrences.jsonl | 关联来源单元 |",
        "| text_versions.jsonl | 原文与匹配规范化文本 |",
        "| work_candidates.jsonl | 关联的候选簇记录 |",
        "| case_summary.csv | 每类样本数量汇总 |",
        "| case_links.csv | 样本与实体ID对应关系 |",
        "| source_record_index.csv | 来源定位、作者题名和原始哈希索引 |",
        "| occurrence_index.csv | 篇次、文本长度、字符诊断及文本预览 |",
        "| candidate_index.csv | 候选簇及冲突标记索引 |",
        "| evidence_manifest.json | 完整抽取清单、实体ID和警告 |",
        "",
        "## 五、解释边界",
        "",
        "- 本报告只说明哪些记录因检索规则而被抽取，不构成作者或作品身份裁决。",
        "- 同名、同文、异体字相近或来源序号不同，均不能单独作为合并依据。",
        "- 长记录的paragraph数量不等于作品数量。",
        "- 对异常字符应回到source_records.jsonl中的source_payload及其JSON Pointer核验。",
        "- 所有输入JSONL行均按原行复制到独立输出文件；本程序不修改输入文件。",
    ]
    if warnings:
        md += ["", "## 六、抽取警告", ""] + [f"- {warning}" for warning in warnings]
    (out_dir / "evidence_review_report.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )

    readme = [
        "# V1.0 Evidence Review Round 1",
        "",
        "This folder contains a read-only evidence package for eight selected review cases.",
        "",
        "Start with:",
        "1. evidence_review_report.md",
        "2. case_summary.csv",
        "3. source_record_index.csv",
        "4. occurrence_index.csv",
        "5. candidate_index.csv",
        "",
        "For full source payloads and full text, use the JSONL files. The JSONL rows are copied",
        "from the V1.0 input files without changing their fields. No author or work identity",
        "has been adjudicated by this extraction script.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")

    print("V1.0 evidence extraction completed (read-only).")
    print(
        "Copied SourceDataset / SourceRecord / SourceOccurrence / TextVersion / WorkCandidate: "
        f"{dataset_count:,} / {record_count:,} / {occurrence_count:,} / "
        f"{version_count:,} / {candidate_count:,}"
    )
    for result in case_results:
        print(
            f"- {result['case_id']}: records={len(result['source_record_ids']):,}, "
            f"occurrences={len(result['source_occurrence_ids']):,}, "
            f"candidates={len(result['candidate_work_ids']):,}"
        )
    print(f"Report: {out_dir / 'evidence_review_report.md'}")
    print(f"Manifest: {out_dir / 'evidence_manifest.json'}")
    print("No V1.0 input JSONL or raw source files were modified.")
    if warnings:
        print(f"Warnings: {len(warnings)}; see evidence_manifest.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
