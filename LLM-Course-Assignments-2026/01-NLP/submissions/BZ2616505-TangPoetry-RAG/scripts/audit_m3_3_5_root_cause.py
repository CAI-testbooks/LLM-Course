#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M3.3.5 independent root-cause audit for the 180 M3.3.4 source anomalies.

READ-ONLY: verifies each target against its original B1 JSON record and writes
only JSON/CSV/Markdown audit outputs. It never edits V1.0/V1.1 data or raw data.
Python standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_REPORT = (
    "data/processed/v1_1/reports/"
    "m3_3_4_source_quality_candidate_reference_20261215_205559.json"
)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify(paragraphs: Any, source_text: str) -> str:
    if not isinstance(paragraphs, list) or not paragraphs or not source_text:
        return "SOURCE_TEXT_EMPTY"
    compact = "".join(
        ch for ch in unicodedata.normalize("NFKC", source_text)
        if not ch.isspace()
    )
    if compact and all(unicodedata.category(ch).startswith("P") for ch in compact):
        return "SOURCE_TEXT_PUNCTUATION_ONLY"
    return "SOURCE_TEXT_USABLE"


def source_text_from_paragraphs(paragraphs: Any) -> str:
    if not isinstance(paragraphs, list):
        return ""
    return "\n".join(str(item) if item is not None else "" for item in paragraphs)


def json_equal(left: Any, right: Any) -> bool:
    return json.dumps(left, ensure_ascii=False, sort_keys=True) == json.dumps(
        right, ensure_ascii=False, sort_keys=True
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "sequence", "source_occurrence_id", "source_record_id",
        "source_dataset_id_actual", "source_dataset_id_root_report",
        "source_path", "raw_index", "author", "title",
        "paragraph_count", "source_text", "source_text_classification",
        "title_missing", "candidate_pointer_status",
        "candidate_membership_rows_for_target",
        "candidate_alternative_count", "candidate_alternative_ids",
        "candidate_alternatives_are_non_target",
        "proposed_disposition_only", "raw_source_verified",
        "lineage_checks_all_passed",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["candidate_alternative_ids"] = ";".join(
                output.get("candidate_alternative_ids") or []
            )
            writer.writerow(output)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Independently verify the M3.3.4 180-record source anomaly set."
    )
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root.resolve()
    report_path = (args.report or (root / DEFAULT_REPORT)).resolve()
    if not report_path.is_file():
        raise FileNotFoundError(f"M3.3.4 report not found: {report_path}")

    report = read_json(report_path)
    summary_in = report.get("summary", {})
    records = report.get("records", [])
    if len(records) != 180 or int(summary_in.get("target_count", -1)) != 180:
        raise ValueError(
            f"Expected exactly 180 M3.3.4 target rows; found {len(records)}."
        )

    # Load each referenced raw file once and hash it before/after this read-only audit.
    source_paths = sorted({str(row.get("source_path") or "") for row in records})
    if not all(source_paths):
        raise ValueError("At least one target row has no source_path.")

    raw_rows_by_path: dict[str, list[Any]] = {}
    hashes_before: dict[str, str] = {}
    for relative in source_paths:
        raw_path = (root / relative).resolve()
        if not raw_path.is_file():
            raise FileNotFoundError(f"Original source file not found: {raw_path}")
        # Prevent an unexpected path from escaping the project root.
        if root not in raw_path.parents:
            raise ValueError(f"Source path escapes project root: {relative}")
        hashes_before[relative] = sha256_file(raw_path)
        payload = read_json(raw_path)
        if not isinstance(payload, list):
            raise TypeError(f"Expected a JSON array in B1 source file: {relative}")
        raw_rows_by_path[relative] = payload

    details: list[dict[str, Any]] = []
    class_counts = Counter()
    file_counts = Counter()
    dataset_counts = Counter()
    author_counts = Counter()
    title_counts = Counter()
    disposition_counts = Counter()
    candidate_alt_rows = 0
    candidate_alt_total = 0
    candidate_alt_non_target = 0
    raw_verified = 0
    raw_mismatches: list[str] = []
    lineage_names = [
        "target_source_occurrence_found_once",
        "target_source_record_found_once",
        "source_payload_equals_raw_preview",
        "extracted_segments_equal_raw_paragraphs",
        "source_verbatim_equals_raw_text",
        "normalized_version_equals_expected",
        "normalization_result_equals_expected",
        "normalization_input_hash_matches_source_version",
    ]
    lineage_counts = Counter()

    seen_occurrence_ids: set[str] = set()
    for row in records:
        occurrence_id = str(row.get("source_occurrence_id") or "")
        if not occurrence_id or occurrence_id in seen_occurrence_ids:
            raise ValueError(f"Missing or duplicate source_occurrence_id: {occurrence_id}")
        seen_occurrence_ids.add(occurrence_id)

        relative = str(row["source_path"])
        raw_index = int(row["raw_index"])
        paragraphs = row.get("paragraphs")
        source_text = str(row.get("source_text") or "")
        calculated_class = classify(paragraphs, source_text)
        if calculated_class != row.get("source_text_classification"):
            raw_mismatches.append(
                f"{occurrence_id}: report classification "
                f"{row.get('source_text_classification')} != recalculated {calculated_class}"
            )

        row_raw_verified = False
        raw_rows = raw_rows_by_path[relative]
        if raw_index < 0 or raw_index >= len(raw_rows):
            raw_mismatches.append(
                f"{occurrence_id}: raw_index {raw_index} outside {relative} "
                f"(row_count={len(raw_rows)})"
            )
        else:
            raw = raw_rows[raw_index]
            checks = {
                "author": raw.get("author") == row.get("author"),
                "title": raw.get("title") == row.get("title"),
                "paragraphs": json_equal(raw.get("paragraphs"), paragraphs),
                "source_text": source_text_from_paragraphs(raw.get("paragraphs")) == source_text,
            }
            failed = [key for key, passed in checks.items() if not passed]
            if failed:
                raw_mismatches.append(
                    f"{occurrence_id}: raw-source mismatch in {', '.join(failed)}"
                )
            else:
                row_raw_verified = True
                raw_verified += 1

        lineage = row.get("lineage_checks") or {}
        for name in lineage_names:
            if lineage.get(name) is True:
                lineage_counts[name] += 1
        lineage_all_pass = all(lineage.get(name) is True for name in lineage_names)

        alternatives = row.get("candidate_alternatives") or []
        alternative_ids = [
            str(item.get("candidate_work_id"))
            for item in alternatives if item.get("candidate_work_id")
        ]
        alternatives_non_target = all(
            occurrence_id not in (item.get("source_occurrence_ids") or [])
            and item.get("target_occurrence_in_candidate") is False
            for item in alternatives
        )
        if alternatives:
            candidate_alt_rows += 1
            candidate_alt_total += len(alternatives)
            if alternatives_non_target:
                candidate_alt_non_target += len(alternatives)

        classification = str(row.get("source_text_classification") or "")
        disposition = str(row.get("proposed_disposition_only") or "")
        class_counts[classification] += 1
        file_counts[relative] += 1
        dataset_counts[str(row.get("source_dataset_id_actual"))] += 1
        author_counts[str(row.get("author") or "")] += 1
        if row.get("title"):
            title_counts[str(row["title"])] += 1
        disposition_counts[disposition] += 1

        details.append({
            "sequence": row.get("sequence"),
            "source_occurrence_id": occurrence_id,
            "source_record_id": row.get("source_record_id"),
            "source_dataset_id_actual": row.get("source_dataset_id_actual"),
            "source_dataset_id_root_report": row.get("source_dataset_id_root_report"),
            "source_path": relative,
            "raw_index": raw_index,
            "author": row.get("author"),
            "title": row.get("title") or "",
            "paragraph_count": len(paragraphs) if isinstance(paragraphs, list) else None,
            "source_text": source_text,
            "source_text_classification": classification,
            "title_missing": not bool(row.get("title")),
            "candidate_pointer_status": row.get("candidate_pointer_status"),
            "candidate_membership_rows_for_target": row.get("candidate_membership_rows_for_target"),
            "candidate_alternative_count": len(alternatives),
            "candidate_alternative_ids": alternative_ids,
            "candidate_alternatives_are_non_target": alternatives_non_target,
            "proposed_disposition_only": disposition,
            "raw_source_verified": row_raw_verified,
            "lineage_checks_all_passed": lineage_all_pass,
        })

    hashes_after: dict[str, str] = {}
    for relative in source_paths:
        hashes_after[relative] = sha256_file((root / relative).resolve())

    raw_unchanged = hashes_before == hashes_after
    checks_passed = (
        not raw_mismatches
        and class_counts["SOURCE_TEXT_PUNCTUATION_ONLY"] == 176
        and class_counts["SOURCE_TEXT_EMPTY"] == 4
        and sum(1 for row in records if not row.get("title")) == 155
        and dataset_counts["chinese_poetry_b1"] == 180
        and sum(int(row.get("candidate_membership_rows_for_target") or 0) for row in records) == 0
        and all(row.get("candidate_pointer_status") == "NO_CANDIDATE_POINTER" for row in records)
        and candidate_alt_non_target == candidate_alt_total
        and all(lineage_counts[name] == 180 for name in lineage_names)
        and raw_verified == 180
        and raw_unchanged
    )

    summary = {
        "report_type": "M3.3.5 Independent Root-Cause Verification",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "input_report": str(report_path),
        "target_count": len(records),
        "source_text_classification": dict(class_counts),
        "title_missing_count": sum(1 for row in details if row["title_missing"]),
        "title_present_count": sum(1 for row in details if not row["title_missing"]),
        "distinct_nonempty_title_count": len(title_counts),
        "distinct_author_count": len({x for x in author_counts if x}),
        "source_file_count": len(file_counts),
        "source_file_distribution": dict(sorted(file_counts.items())),
        "source_dataset_id_actual_distribution": dict(sorted(dataset_counts.items())),
        "source_dataset_id_root_report_null_count": sum(
            1 for row in records if row.get("source_dataset_id_root_report") is None
        ),
        "candidate_pointer_status": dict(Counter(
            str(row.get("candidate_pointer_status")) for row in records
        )),
        "target_candidate_membership_rows": sum(
            int(row.get("candidate_membership_rows_for_target") or 0)
            for row in records
        ),
        "records_with_candidate_alternatives": candidate_alt_rows,
        "candidate_alternative_rows": candidate_alt_total,
        "candidate_alternative_rows_confirmed_non_target": candidate_alt_non_target,
        "proposed_disposition_distribution": dict(sorted(disposition_counts.items())),
        "lineage_check_pass_counts": {
            name: lineage_counts[name] for name in lineage_names
        },
        "raw_source_verification": {
            "enabled": True,
            "records_verified": raw_verified,
            "mismatches": raw_mismatches,
            "source_files_unchanged_during_audit": raw_unchanged,
            "source_file_sha256_before": hashes_before,
            "source_file_sha256_after": hashes_after,
        },
        "root_cause_assessment": {
            "classification": "SOURCE_LEVEL_EMPTY_OR_PUNCTUATION_PLACEHOLDER",
            "confidence": "HIGH" if checks_passed else "NOT_ESTABLISHED",
            "basis": [
                "All 180 targets resolve to chinese_poetry_b1 source records.",
                "The original B1 JSON rows independently match the audit's author, title, paragraphs, and source text.",
                "176 source rows contain only punctuation; 4 source rows have an empty paragraphs array.",
                "All eight M3.3.4 lineage checks pass for all 180 targets.",
                "No target has a Candidate pointer or CandidateMembership row.",
                "The upstream M3.3.3 root report omitted source_dataset_id for all 180 rows, while M3.3.4 resolves the actual dataset ID from SourceRecord as chinese_poetry_b1.",
            ],
            "not_supported": [
                "Do not infer that missing poems can be reconstructed from title or author alone.",
                "Do not attach the two title '句' records to alternative WorkCandidate rows without direct occurrence membership or independent evidence.",
                "Do not create WorkEntity, CandidateMembership, or poem-text index entries for these 180 records in this audit.",
            ],
        },
        "audit_status": "PASSED" if checks_passed else "FAILED",
        "read_only": True,
        "raw_source_modified": False,
        "v1_0_modified": False,
        "v1_1_modified": False,
    }

    out_dir = (args.out_dir or (
        root / "data" / "processed" / "v1_1" / "reports" / "m3_3_5_root_cause"
    )).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "m3_3_5_root_cause_report.json", summary)
    write_csv(out_dir / "m3_3_5_root_cause_records.csv", details)

    lines = [
        "# M3.3.5：180条来源文本异常根因复核报告",
        "",
        f"- 生成时间：{summary['generated_at']}",
        f"- 输入证据：`{report_path}`",
        f"- 审计状态：**{summary['audit_status']}**",
        "",
        "## 1. 审计结论",
        "",
        "在原始B1文件核对通过且来源链路检查全部通过的前提下，这180条记录的异常发生在来源数据层：",
        "",
        f"- 仅含标点：{class_counts['SOURCE_TEXT_PUNCTUATION_ONLY']}条；",
        f"- 空正文：{class_counts['SOURCE_TEXT_EMPTY']}条；",
        f"- 缺少题名：{summary['title_missing_count']}条；",
        f"- 实际来源：`chinese_poetry_b1`，共{dataset_counts.get('chinese_poetry_b1', 0)}条。",
        "",
        "这不是将原文清洗丢失的证据。原始B1记录、SourceRecord、SourceOccurrence、TextVersion及NormalizationResult之间的既有追踪检查均通过。",
        "",
        "## 2. 原始数据复核",
        "",
        f"- 独立核对原始B1记录：{raw_verified}条；",
        f"- 原始记录不一致：{len(raw_mismatches)}条；",
        f"- 原始文件审计前后SHA-256一致：{'是' if raw_unchanged else '否'}；",
        f"- 来源链路检查：{sum(1 for x in lineage_names if lineage_counts[x] == 180)}/8项全部180/180通过。",
        "",
        "## 3. 候选关系处置",
        "",
        f"- 目标Candidate指针：{summary['candidate_pointer_status']}；",
        f"- 目标CandidateMembership：{summary['target_candidate_membership_rows']}条；",
        f"- 存在标题/作者候选替代项的记录：{candidate_alt_rows}条，共{candidate_alt_total}个候选引用；",
        f"- 上述候选引用均不包含目标SourceOccurrence：{candidate_alt_non_target == candidate_alt_total}；",
        "",
        "建议保留来源记录及其追溯信息，但不创建作品实体、不补建Membership，也不进入诗歌正文检索索引。标题为“句”的两条记录只保留待人工核验状态。",
        "",
        "## 4. 元数据差异",
        "",
        f"M3.3.3根报告的source_dataset_id为空：{summary['source_dataset_id_root_report_null_count']}条；",
        "但M3.3.4从SourceRecord解析出的实际来源均为`chinese_poetry_b1`。该差异应作为上游审计报告的来源元数据缺口单独记录，不应覆盖实际来源字段。",
        "",
        "## 5. 输出文件",
        "",
        "- `m3_3_5_root_cause_report.json`：机器可读摘要；",
        "- `m3_3_5_root_cause_records.csv`：180条逐条核对明细。",
        "",
        "## 6. 数据保护",
        "",
        "本审计只读取原始来源文件和M3.3.4报告，仅在指定输出目录写入报告。未修改原始数据、V1.0或V1.1数据。",
        "",
    ]
    (out_dir / "m3_3_5_root_cause_report.md").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )

    print("M3.3.5 independent root-cause audit completed.")
    print(f"Target records: {len(records)}")
    print(f"Punctuation-only: {class_counts['SOURCE_TEXT_PUNCTUATION_ONLY']}")
    print(f"Empty: {class_counts['SOURCE_TEXT_EMPTY']}")
    print(f"Missing titles: {summary['title_missing_count']}")
    print(f"Actual dataset IDs: {dict(dataset_counts)}")
    print(f"Raw-source verified: {raw_verified}")
    print(f"Lineage checks: {sum(1 for x in lineage_names if lineage_counts[x] == 180)}/8")
    print(f"Status: {summary['audit_status']}")
    print(f"Output: {out_dir}")
    if not checks_passed:
        for error in raw_mismatches[:20]:
            print(f"ERROR: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
