#!/usr/bin/env python3
"""Read-only referential-integrity and review-queue audit for Tang Poetry V1.0."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTITY_FILES = {
    "source_datasets": "source_datasets.jsonl",
    "source_records": "source_records.jsonl",
    "source_occurrences": "source_occurrences.jsonl",
    "text_versions": "text_versions.jsonl",
    "work_candidates": "work_candidates.jsonl",
}


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected a JSON object in {path} at line {line_number}"
                )
            yield value


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def join_values(values: Any) -> str:
    if not isinstance(values, list):
        return ""
    return " | ".join(str(value) for value in values if value is not None)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit V1.0 JSONL outputs and export read-only review queues."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=REPO_ROOT / "data/processed/v1"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Default: <data-dir>/audit",
    )
    parser.add_argument(
        "--b2-review-min-segments", type=int, default=20,
        help="Include B2 source records with at least this many text segments.",
    )
    args = parser.parse_args()
    if args.b2_review_min_segments < 1:
        parser.error("--b2-review-min-segments must be positive")

    data_dir = args.data_dir.resolve()
    out_dir = (args.out_dir or (data_dir / "audit")).resolve()
    missing = [
        data_dir / filename for filename in ENTITY_FILES.values()
        if not (data_dir / filename).is_file()
    ]
    if missing:
        print("ERROR: missing V1.0 input files:", file=sys.stderr)
        for path in missing:
            print(f"- {path}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).replace(
            microsecond=0
        ).isoformat().replace("+00:00", "Z"),
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "counts": {},
        "distributions": {},
        "referential_integrity": {},
        "review_queues": {},
    }

    # Dataset registry.
    dataset_rows = list(iter_jsonl(data_dir / ENTITY_FILES["source_datasets"]))
    dataset_ids = {str(row.get("source_dataset_id")) for row in dataset_rows}
    summary["counts"]["source_datasets"] = len(dataset_rows)

    # Keep only SourceRecord metadata; do not retain the full source_payload.
    record_meta: dict[str, dict[str, Any]] = {}
    records_by_dataset: Counter[str] = Counter()
    record_flags: Counter[str] = Counter()
    duplicate_record_ids = 0
    b2_long_rows: list[dict[str, Any]] = []
    for row in iter_jsonl(data_dir / ENTITY_FILES["source_records"]):
        record_id = str(row.get("source_record_id"))
        dataset_id = str(row.get("source_dataset_id"))
        if record_id in record_meta:
            duplicate_record_ids += 1
        locator = row.get("source_locator") or {}
        fields = row.get("extracted_fields") or {}
        segments = fields.get("text_segments_as_recorded") or []
        if not isinstance(segments, list):
            segments = []
        meta = {
            "source_dataset_id": dataset_id,
            "source_file_path": locator.get("source_file_path"),
            "record_index_zero_based": locator.get("record_index_zero_based"),
            "title": fields.get("title_as_recorded"),
            "author": fields.get("author_name_as_recorded"),
            "volume": fields.get("volume_as_recorded"),
            "sequence": fields.get("sequence_as_recorded"),
            "segment_count": len(segments),
            "segment_semantics": fields.get("segment_semantics"),
        }
        record_meta[record_id] = meta
        records_by_dataset[dataset_id] += 1
        for flag in row.get("quality_flags") or []:
            record_flags[str(flag)] += 1

        if dataset_id == "chinese_poetry_b2" and len(segments) >= args.b2_review_min_segments:
            b2_long_rows.append({
                "source_record_id": record_id,
                "source_file_path": meta["source_file_path"],
                "record_index_zero_based": meta["record_index_zero_based"],
                "title_as_recorded": meta["title"],
                "author_name_as_recorded": meta["author"],
                "volume_as_recorded": meta["volume"],
                "sequence_as_recorded": meta["sequence"],
                "paragraph_item_count": len(segments),
                "segment_semantics": meta["segment_semantics"],
                "quality_flags": join_values(row.get("quality_flags") or []),
                "review_note": "结构复核候选；段落数本身不能证明该记录是一首诗或一组诗。",
            })

    summary["counts"]["source_records"] = sum(records_by_dataset.values())
    summary["distributions"]["source_records_by_dataset"] = dict(sorted(records_by_dataset.items()))
    summary["distributions"]["source_record_quality_flags"] = dict(sorted(record_flags.items()))
    summary["referential_integrity"]["duplicate_source_record_ids"] = duplicate_record_ids
    summary["referential_integrity"]["source_records_with_unknown_dataset"] = sum(
        1 for meta in record_meta.values() if meta["source_dataset_id"] not in dataset_ids
    )

    # SourceOccurrence metadata and links to parent SourceRecord.
    occurrence_meta: dict[str, dict[str, Any]] = {}
    occurrence_kinds: Counter[str] = Counter()
    segmentation_statuses: Counter[str] = Counter()
    occurrence_flags: Counter[str] = Counter()
    occurrences_by_dataset: Counter[str] = Counter()
    missing_parent_records = 0
    duplicate_occurrence_ids = 0
    for row in iter_jsonl(data_dir / ENTITY_FILES["source_occurrences"]):
        occurrence_id = str(row.get("source_occurrence_id"))
        record_id = str(row.get("source_record_id"))
        parent = record_meta.get(record_id)
        if parent is None:
            missing_parent_records += 1
            dataset_id = "UNKNOWN_PARENT"
        else:
            dataset_id = parent["source_dataset_id"]
        if occurrence_id in occurrence_meta:
            duplicate_occurrence_ids += 1
        locator = row.get("occurrence_locator") or {}
        occurrence_meta[occurrence_id] = {
            "source_record_id": record_id,
            "source_dataset_id": dataset_id,
            "candidate_work_id": row.get("candidate_work_id"),
            "text_version_ids": row.get("text_version_ids") or [],
            "occurrence_kind": row.get("occurrence_kind"),
            "segmentation_status": row.get("segmentation_status"),
            "title": row.get("title_as_recorded"),
            "author": row.get("author_name_as_recorded"),
            "sequence": locator.get("source_sequence_label"),
        }
        occurrence_kinds[str(row.get("occurrence_kind"))] += 1
        segmentation_statuses[str(row.get("segmentation_status"))] += 1
        occurrences_by_dataset[dataset_id] += 1
        for flag in row.get("quality_flags") or []:
            occurrence_flags[str(flag)] += 1

    summary["counts"]["source_occurrences"] = len(occurrence_meta)
    summary["distributions"]["source_occurrences_by_dataset"] = dict(sorted(occurrences_by_dataset.items()))
    summary["distributions"]["occurrence_kind"] = dict(sorted(occurrence_kinds.items()))
    summary["distributions"]["segmentation_status"] = dict(sorted(segmentation_statuses.items()))
    summary["distributions"]["source_occurrence_quality_flags"] = dict(sorted(occurrence_flags.items()))
    summary["referential_integrity"]["duplicate_source_occurrence_ids"] = duplicate_occurrence_ids
    summary["referential_integrity"]["occurrences_with_missing_source_record"] = missing_parent_records

    # TextVersion references and the two-version invariant.
    versions_by_occurrence: dict[str, Counter[str]] = {}
    text_version_kinds: Counter[str] = Counter()
    duplicate_text_version_ids = 0
    seen_text_version_ids: set[str] = set()
    missing_version_occurrences = 0
    normalized_nonempty_occurrences: set[str] = set()
    text_version_count = 0
    for row in iter_jsonl(data_dir / ENTITY_FILES["text_versions"]):
        text_version_count += 1
        version_id = str(row.get("text_version_id"))
        if version_id in seen_text_version_ids:
            duplicate_text_version_ids += 1
        seen_text_version_ids.add(version_id)
        occurrence_id = str(row.get("source_occurrence_id"))
        version_kind = str(row.get("version_kind"))
        text_version_kinds[version_kind] += 1
        if occurrence_id not in occurrence_meta:
            missing_version_occurrences += 1
        versions_by_occurrence.setdefault(occurrence_id, Counter())[version_kind] += 1
        content = row.get("text_content")
        if version_kind == "match_normalized" and isinstance(content, str) and content.strip():
            normalized_nonempty_occurrences.add(occurrence_id)

    summary["counts"]["text_versions"] = text_version_count
    summary["distributions"]["text_version_kinds"] = dict(sorted(text_version_kinds.items()))
    bad_version_pairs = 0
    for occurrence_id in occurrence_meta:
        counts = versions_by_occurrence.get(occurrence_id, Counter())
        if counts.get("source_verbatim", 0) != 1 or counts.get("match_normalized", 0) != 1 or sum(counts.values()) != 2:
            bad_version_pairs += 1
    summary["referential_integrity"]["duplicate_text_version_ids"] = duplicate_text_version_ids
    summary["referential_integrity"]["text_versions_with_missing_occurrence"] = missing_version_occurrences
    summary["referential_integrity"]["occurrences_without_exactly_one_raw_and_one_normalized_version"] = bad_version_pairs

    # WorkCandidate membership, priority and conflict queues.
    candidate_priorities: Counter[str] = Counter()
    conflict_flag_counts: Counter[str] = Counter()
    candidate_size_buckets: Counter[str] = Counter()
    candidates_by_dataset_count: Counter[str] = Counter()
    candidates_by_partition_count: Counter[str] = Counter()
    candidate_member_occurrence_count = 0
    candidate_member_counts: Counter[str] = Counter()
    candidate_to_occurrence_map: dict[str, str] = {}
    duplicate_candidate_ids = 0
    seen_candidate_ids: set[str] = set()
    high_priority_rows: list[dict[str, Any]] = []
    candidate_count = 0

    for row in iter_jsonl(data_dir / ENTITY_FILES["work_candidates"]):
        candidate_count += 1
        candidate_id = str(row.get("candidate_work_id"))
        if candidate_id in seen_candidate_ids:
            duplicate_candidate_ids += 1
        seen_candidate_ids.add(candidate_id)
        review = row.get("review") or {}
        priority = str(review.get("priority") or "UNKNOWN")
        candidate_priorities[priority] += 1
        flags = row.get("conflict_flags") or []
        for flag in flags:
            conflict_flag_counts[str(flag)] += 1
        members = row.get("source_occurrence_ids") or []
        member_count = len(members)
        candidate_member_occurrence_count += member_count
        if member_count == 1:
            candidate_size_buckets["1"] += 1
        elif member_count == 2:
            candidate_size_buckets["2"] += 1
        elif member_count <= 5:
            candidate_size_buckets["3-5"] += 1
        elif member_count <= 10:
            candidate_size_buckets["6-10"] += 1
        else:
            candidate_size_buckets[">10"] += 1

        datasets = row.get("source_dataset_ids") or []
        partitions = row.get("source_partition_ids") or []
        candidates_by_dataset_count[str(len(datasets))] += 1
        candidates_by_partition_count[str(len(partitions))] += 1

        for occurrence_id in members:
            occurrence_id = str(occurrence_id)
            candidate_member_counts[occurrence_id] += 1
            candidate_to_occurrence_map.setdefault(occurrence_id, candidate_id)

        if priority == "HIGH":
            high_priority_rows.append({
                "candidate_work_id": candidate_id,
                "review_priority": priority,
                "review_status": review.get("status"),
                "member_occurrence_count": member_count,
                "source_dataset_count": len(datasets),
                "source_dataset_ids": join_values(datasets),
                "source_partition_count": len(partitions),
                "author_names_as_recorded": join_values(row.get("author_names_as_recorded")),
                "title_variants_as_recorded": join_values(row.get("title_variants_as_recorded")),
                "conflict_flags": join_values(flags),
                "source_occurrence_ids": join_values(members),
                "normalized_text": row.get("normalized_text"),
            })

    summary["counts"]["work_candidates"] = candidate_count
    summary["counts"]["candidate_membership_rows"] = candidate_member_occurrence_count
    summary["distributions"]["candidate_review_priority"] = dict(sorted(candidate_priorities.items()))
    summary["distributions"]["candidate_conflict_flags"] = dict(sorted(conflict_flag_counts.items()))
    summary["distributions"]["candidate_cluster_size"] = dict(sorted(candidate_size_buckets.items()))
    summary["distributions"]["candidate_source_dataset_count"] = dict(sorted(candidates_by_dataset_count.items()))
    summary["distributions"]["candidate_source_partition_count"] = dict(sorted(candidates_by_partition_count.items()))
    summary["referential_integrity"]["duplicate_candidate_work_ids"] = duplicate_candidate_ids
    summary["referential_integrity"]["candidate_members_not_found_in_occurrences"] = sum(
        1 for occurrence_id in candidate_member_counts if occurrence_id not in occurrence_meta
    )
    summary["referential_integrity"]["occurrences_linked_to_multiple_candidates"] = sum(
        1 for count in candidate_member_counts.values() if count > 1
    )
    summary["referential_integrity"]["occurrence_candidate_link_mismatches"] = sum(
        1 for occurrence_id, meta in occurrence_meta.items()
        if meta["candidate_work_id"] != candidate_to_occurrence_map.get(occurrence_id)
    )
    summary["referential_integrity"]["nonempty_normalized_occurrences_without_candidate"] = sum(
        1 for occurrence_id in normalized_nonempty_occurrences
        if candidate_member_counts.get(occurrence_id, 0) != 1
    )
    summary["referential_integrity"]["empty_normalized_occurrences_with_candidate"] = sum(
        1 for occurrence_id, meta in occurrence_meta.items()
        if occurrence_id not in normalized_nonempty_occurrences
        and meta["candidate_work_id"] is not None
    )

    high_fields = [
        "candidate_work_id", "review_priority", "review_status",
        "member_occurrence_count", "source_dataset_count", "source_dataset_ids",
        "source_partition_count", "author_names_as_recorded",
        "title_variants_as_recorded", "conflict_flags",
        "source_occurrence_ids", "normalized_text",
    ]
    high_path = out_dir / "candidate_review_high.csv"
    write_csv(high_path, high_fields, high_priority_rows)

    b2_fields = [
        "source_record_id", "source_file_path", "record_index_zero_based",
        "title_as_recorded", "author_name_as_recorded", "volume_as_recorded",
        "sequence_as_recorded", "paragraph_item_count", "segment_semantics",
        "quality_flags", "review_note",
    ]
    b2_path = out_dir / "b2_long_record_review.csv"
    write_csv(b2_path, b2_fields, b2_long_rows)

    summary["review_queues"] = {
        "high_priority_candidate_rows": len(high_priority_rows),
        "b2_long_record_rows": len(b2_long_rows),
        "b2_review_min_segments": args.b2_review_min_segments,
    }

    summary_path = out_dir / "v1_import_audit.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    ri = summary["referential_integrity"]
    integrity_failures = sum(
        value for value in ri.values()
        if isinstance(value, int) and value != 0
    )
    md_lines = [
        "# V1.0 全量导入二次审计报告",
        "",
        f"- 生成时间：{summary['generated_at']}",
        f"- 输入目录：{data_dir}",
        f"- 审计目录：{out_dir}",
        "",
        "## 一、实体数量",
        "",
        "| 数据对象 | 数量 |",
        "|---|---:|",
        f"| SourceDataset | {summary['counts']['source_datasets']:,} |",
        f"| SourceRecord | {summary['counts']['source_records']:,} |",
        f"| SourceOccurrence | {summary['counts']['source_occurrences']:,} |",
        f"| TextVersion | {summary['counts']['text_versions']:,} |",
        f"| WorkCandidate | {summary['counts']['work_candidates']:,} |",
        f"| Candidate membership rows | {candidate_member_occurrence_count:,} |",
        "",
        "## 二、来源记录分布",
        "",
        "| 数据集 | SourceRecord |",
        "|---|---:|",
    ]
    for key, value in sorted(records_by_dataset.items()):
        md_lines.append(f"| {key} | {value:,} |")
    md_lines += [
        "",
        "## 三、来源单元结构",
        "",
        "| occurrence_kind | 数量 |",
        "|---|---:|",
    ]
    for key, value in sorted(occurrence_kinds.items()):
        md_lines.append(f"| {key} | {value:,} |")
    md_lines += ["", "| segmentation_status | 数量 |", "|---|---:|"]
    for key, value in sorted(segmentation_statuses.items()):
        md_lines.append(f"| {key} | {value:,} |")
    md_lines += [
        "",
        "## 四、候选簇复核分布",
        "",
        "| 复核优先级 | 数量 |",
        "|---|---:|",
    ]
    for key, value in sorted(candidate_priorities.items()):
        md_lines.append(f"| {key} | {value:,} |")
    md_lines += ["", "| 冲突标记 | 候选簇数量 |", "|---|---:|"]
    for key, value in sorted(conflict_flag_counts.items()):
        md_lines.append(f"| {key} | {value:,} |")
    md_lines += [
        "",
        "## 五、B2长记录结构复核队列",
        "",
        f"- 阈值：paragraphs/text_segments 数量不少于 {args.b2_review_min_segments}",
        f"- 待复核记录：{len(b2_long_rows):,}",
        "- 此队列仅用于识别可能的组诗、长篇或特殊结构；不得仅凭段落数量自动拆分。",
        "",
        "## 六、引用关系与唯一性检查",
        "",
        "| 检查项 | 异常数 |",
        "|---|---:|",
    ]
    for key, value in ri.items():
        md_lines.append(f"| {key} | {value:,} |")
    md_lines += [
        "",
        f"异常计数合计：{integrity_failures:,}",
        "",
        "## 七、输出文件",
        "",
        f"- {high_path.name}：HIGH 优先级候选作品复核队列。",
        f"- {b2_path.name}：B2 长记录结构复核队列。",
        f"- {summary_path.name}：机器可读审计结果。",
        "",
        "## 八、解释边界",
        "",
        "- WorkCandidate 是按指定规范化文本形成的算法候选簇，不是已确认作品。",
        "- 作者字段冲突只表示来源记录的作者字符串不同，不自动证明哪一个正确。",
        "- B2 长记录队列不代表所有记录均为组诗，也不代表应按每个 paragraph 拆分。",
        "- JSON Schema 通过不等于跨文件引用关系、历史作者归属和作品身份已经核实。",
        "- 本脚本只读取 V1.0 JSONL，所有报告写入审计输出目录，不修改原始数据和 V1.0 主数据文件。",
    ]
    report_md = out_dir / "v1_import_audit.md"
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("V1.0 read-only audit completed.")
    print(f"SourceRecord / SourceOccurrence / TextVersion: "
          f"{summary['counts']['source_records']:,} / "
          f"{summary['counts']['source_occurrences']:,} / "
          f"{summary['counts']['text_versions']:,}")
    print(f"WorkCandidate: {summary['counts']['work_candidates']:,}")
    print(f"Candidate priorities: {dict(candidate_priorities)}")
    print(f"HIGH review queue: {len(high_priority_rows):,}")
    print(f"B2 long-record review queue: {len(b2_long_rows):,}")
    print(f"Referential-integrity nonzero checks: {integrity_failures:,}")
    print(f"Markdown report: {report_md}")
    print(f"CSV review queues: {high_path}, {b2_path}")
    print("No source JSON/ZIP or V1.0 JSONL files were modified.")
    return 1 if integrity_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
