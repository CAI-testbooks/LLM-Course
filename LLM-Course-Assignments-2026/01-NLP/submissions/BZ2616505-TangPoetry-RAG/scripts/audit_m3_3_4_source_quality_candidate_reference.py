#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3.3.4: classify the 180 source records and audit candidate pointers.
READ-ONLY: consumes the M3.3.3 evidence report and local schema files;
writes JSON/CSV/Markdown reports only. No source data is changed.
"""
from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path


def read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def parse_preview(row):
    preview = row.get("row_preview")
    if not preview:
        return None
    try:
        return json.loads(preview)
    except Exception:
        return None


def normalize_match_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in text
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def classify(paragraphs, source_text, normalized):
    if not isinstance(paragraphs, list) or not paragraphs or not source_text:
        return "SOURCE_TEXT_EMPTY"
    compact = "".join(ch for ch in unicodedata.normalize("NFKC", source_text) if not ch.isspace())
    if compact and all(unicodedata.category(ch).startswith("P") for ch in compact):
        return "SOURCE_TEXT_PUNCTUATION_ONLY"
    if not normalized:
        return "SOURCE_TEXT_NO_MATCHABLE_CHARACTERS"
    return "SOURCE_TEXT_USABLE"


def schema_info(root: Path, filename: str):
    preferred = [
        root / "schemas" / "v1.1_v0.2" / filename,
        root / "schemas" / "v1.1" / filename,
    ]
    paths = [p for p in preferred if p.is_file()]
    if not paths and (root / "schemas").exists():
        paths = list((root / "schemas").rglob(filename))[:5]
    result = []
    for path in paths[:5]:
        try:
            obj = read_json(path)
            result.append({
                "path": str(path.relative_to(root)),
                "required": obj.get("required", []),
                "properties": list(obj.get("properties", {}).keys()),
                "definitions": list(obj.get("$defs", {}).keys()),
            })
        except Exception as exc:
            result.append({"path": str(path), "error": str(exc)})
    return result


def main():
    default_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=str(default_root))
    ap.add_argument("--report", default="")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    report_dir = root / "data" / "processed" / "v1_1" / "reports"

    if args.report:
        report_path = Path(args.report).resolve()
    else:
        preferred = report_dir / "m3_3_3_source_payload_trace_20261215_202627.json"
        if preferred.is_file():
            report_path = preferred
        else:
            candidates = sorted(
                report_dir.glob("m3_3_3_source_payload_trace_*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise FileNotFoundError("M3.3.3 source payload trace report not found.")
            report_path = candidates[0]

    if not report_path.is_file():
        raise FileNotFoundError(f"Report not found: {report_path}")

    report = read_json(report_path)
    summary_in = report.get("summary", {})
    records_in = report.get("records", [])
    if not records_in:
        raise RuntimeError("M3.3.3 report has no records.")

    # The M3.3.3 report already embeds the exact raw-row preview and the
    # corresponding V1/V1.1 JSONL row previews, so no expensive full rescan
    # of 700k+ JSONL rows is repeated here.
    candidate_rows = {}
    for item in report.get("jsonl_file_details", {}).get("work_candidates", {}).get("matched_rows", []):
        row = parse_preview(item)
        if row and row.get("candidate_work_id"):
            candidate_rows[row["candidate_work_id"]] = row

    membership_rows = []
    for item in report.get("jsonl_file_details", {}).get("candidate_memberships", {}).get("matched_rows", []):
        row = parse_preview(item)
        if row:
            membership_rows.append(row)

    target_ids = {r.get("source_occurrence_id") for r in records_in}
    target_ids.discard(None)
    details = []
    class_counts = Counter()
    pointer_counts = Counter()
    title_missing = 0
    dataset_actual_counts = Counter()
    lineage_counts = Counter()

    for source in records_in:
        oid = source.get("source_occurrence_id")
        raw_trace = source.get("raw_trace", {})
        raw_preview = raw_trace.get("raw_record_preview")
        raw = json.loads(raw_preview) if raw_preview else {}
        paragraphs = raw.get("paragraphs")

        if isinstance(paragraphs, list):
            segments = [x if isinstance(x, str) else str(x) for x in paragraphs]
            source_text = "\n".join(segments)
        else:
            source_text = ""

        normalized_expected = normalize_match_text(source_text)
        source_class = classify(paragraphs, source_text, normalized_expected)
        class_counts[source_class] += 1
        if not raw.get("title"):
            title_missing += 1

        parsed = {}
        for item in source.get("jsonl_matches", []):
            row = parse_preview(item)
            if row:
                parsed.setdefault(item.get("file_key"), []).append(row)

        # source_occurrences matches also contain OTHER records found by
        # candidate_work_id. Select only the row whose own occurrence ID is
        # this target (or whose matched_target_or_record_ids contains it).
        target_occ_rows = []
        for item in source.get("jsonl_matches", []):
            if item.get("file_key") != "source_occurrences":
                continue
            row = parse_preview(item)
            if not row:
                continue
            matched_ids = set(item.get("matched_target_or_record_ids") or [])
            if (
                row.get("source_occurrence_id") == oid
                or oid in matched_ids
                or source.get("source_record_id") in matched_ids
            ):
                target_occ_rows.append(row)

        source_record_rows = parsed.get("source_records", [])
        tv_rows = parsed.get("text_versions", [])
        nr_rows = parsed.get("normalization_results", [])

        occ = target_occ_rows[0] if target_occ_rows else {}
        sr = source_record_rows[0] if source_record_rows else {}
        source_versions = [x for x in tv_rows if x.get("is_source_verbatim") is True]
        normalized_versions = [x for x in tv_rows if x.get("version_kind") == "match_normalized"]
        source_version = source_versions[0] if source_versions else {}
        normalized_version = normalized_versions[0] if normalized_versions else {}
        norm_result = nr_rows[0] if nr_rows else {}

        source_dataset_id = sr.get("source_dataset_id")
        dataset_actual_counts[str(source_dataset_id)] += 1

        checks = {
            "target_source_occurrence_found_once": len(target_occ_rows) == 1,
            "target_source_record_found_once": len(source_record_rows) == 1,
            "source_payload_equals_raw_preview": sr.get("source_payload") == raw,
            "extracted_segments_equal_raw_paragraphs": (
                (sr.get("extracted_fields") or {}).get("text_segments_as_recorded") == paragraphs
            ),
            "source_verbatim_equals_raw_text": source_version.get("text_content") == source_text,
            "normalized_version_equals_expected": normalized_version.get("text_content") == normalized_expected,
            "normalization_result_equals_expected": norm_result.get("normalized_text") == normalized_expected,
            "normalization_input_hash_matches_source_version": (
                norm_result.get("input_text_sha256") == source_version.get("text_sha256")
            ),
        }
        for name, passed in checks.items():
            lineage_counts[name] += int(bool(passed))

        pointer = occ.get("candidate_work_id")
        target_memberships = [
            m for m in membership_rows
            if m.get("source_occurrence_id") == oid
        ]
        pointer_candidate = candidate_rows.get(pointer) if pointer else None
        pointer_in_candidate = bool(
            pointer_candidate
            and oid in (pointer_candidate.get("source_occurrence_ids") or [])
        )
        pointer_membership = any(
            m.get("candidate_work_id") == pointer for m in target_memberships
        )

        if len(target_occ_rows) == 0:
            pointer_status = "TARGET_SOURCE_OCCURRENCE_ROW_MISSING"
        elif len(target_occ_rows) > 1:
            pointer_status = "TARGET_SOURCE_OCCURRENCE_ROW_DUPLICATE"
        elif not pointer:
            pointer_status = "NO_CANDIDATE_POINTER"
        elif not pointer_candidate:
            pointer_status = "POINTER_CANDIDATE_NOT_FOUND"
        elif pointer_in_candidate and pointer_membership:
            pointer_status = "POINTER_BACKED_BY_MEMBERSHIP"
        else:
            pointer_status = "UNBACKED_CANDIDATE_POINTER"
        pointer_counts[pointer_status] += 1

        alt_ids = source.get("title_author_candidate_ids") or []
        alternatives = []
        for cid in alt_ids:
            candidate = candidate_rows.get(cid)
            if not candidate:
                alternatives.append({"candidate_work_id": cid, "found": False})
            else:
                alternatives.append({
                    "candidate_work_id": cid,
                    "found": True,
                    "candidate_status": candidate.get("candidate_status"),
                    "candidate_basis": candidate.get("candidate_basis"),
                    "historical_identity_confirmed": candidate.get("historical_identity_confirmed"),
                    "resolved_work_id": candidate.get("resolved_work_id"),
                    "normalized_text": candidate.get("normalized_text"),
                    "source_occurrence_ids": candidate.get("source_occurrence_ids", []),
                    "target_occurrence_in_candidate": (
                        oid in (candidate.get("source_occurrence_ids") or [])
                    ),
                })

        if alt_ids:
            disposition = "HOLD_TITLE_AUTHOR_ONLY_CANDIDATES_NO_AUTO_MEMBERSHIP_EXCLUDE_FROM_TEXT_INDEX"
        elif source_class in ("SOURCE_TEXT_EMPTY", "SOURCE_TEXT_PUNCTUATION_ONLY"):
            disposition = "KEEP_SOURCE_RECORD_EXCLUDE_FROM_POEM_TEXT_INDEX_NO_MEMBERSHIP"
        else:
            disposition = "REQUIRES_NORMAL_CANDIDATE_REVIEW"

        details.append({
            "sequence": source.get("sequence"),
            "source_occurrence_id": oid,
            "source_record_id": source.get("source_record_id"),
            "source_path": raw_trace.get("source_path"),
            "raw_index": raw_trace.get("index"),
            "author": raw.get("author"),
            "title": raw.get("title"),
            "paragraphs": paragraphs,
            "source_text": source_text,
            "normalized_expected": normalized_expected,
            "source_text_classification": source_class,
            "source_dataset_id_actual": source_dataset_id,
            "source_dataset_id_detail_report": source.get("source_dataset_id_detail_report"),
            "source_dataset_id_root_report": source.get("source_dataset_id_root_report"),
            "target_source_occurrence_row_count": len(target_occ_rows),
            "target_source_record_row_count": len(source_record_rows),
            "source_occurrence_candidate_work_id": pointer,
            "candidate_pointer_status": pointer_status,
            "candidate_pointer_in_work_candidate_source_ids": pointer_in_candidate,
            "candidate_pointer_has_membership": pointer_membership,
            "candidate_membership_rows_for_target": len(target_memberships),
            "title_author_candidate_ids": alt_ids,
            "candidate_alternatives": alternatives,
            "lineage_checks": checks,
            "proposed_disposition_only": disposition,
        })

    target_memberships_all = [m for m in membership_rows if m.get("source_occurrence_id") in target_ids]
    candidate_scope_memberships = [
        m for m in membership_rows
        if m.get("candidate_work_id") in candidate_rows
    ]
    candidate_scope_memberships_target = [
        m for m in candidate_scope_memberships
        if m.get("source_occurrence_id") in target_ids
    ]

    schema_preflight = {
        name: schema_info(root, name)
        for name in (
            "candidate_decisions.schema.json",
            "candidate_memberships.schema.json",
            "source_occurrences.schema.json",
            "work_candidates.schema.json",
        )
    }
    candidate_membership_evidence = [
        {
            "candidate_work_id": m.get("candidate_work_id"),
            "source_occurrence_id": m.get("source_occurrence_id"),
            "membership_status": m.get("membership_status"),
            "is_target_occurrence": m.get("source_occurrence_id") in target_ids,
        }
        for m in membership_rows
    ]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else report_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "report_type": "M3.3.4 Source Quality Classification and Candidate Reference Audit",
        "generated_at": datetime.now().astimezone().isoformat(),
        "input_report": str(report_path),
        "target_count": len(details),
        "source_text_classification": dict(class_counts),
        "title_missing_count": title_missing,
        "candidate_pointer_status": dict(pointer_counts),
        "target_candidate_membership_rows": len(target_memberships_all),
        "candidate_scope_membership_rows": len(candidate_scope_memberships),
        "candidate_scope_membership_rows_for_targets": len(candidate_scope_memberships_target),
        "candidate_membership_evidence": candidate_membership_evidence,
        "candidate_ids_in_scope": summary_in.get("candidate_work_ids_in_scope", []),
        "candidate_rows_found": len(candidate_rows),
        "source_dataset_id_actual_distribution": dict(dataset_actual_counts),
        "root_report_source_dataset_id_null_count": summary_in.get("cross_report", {}).get("root_source_dataset_null_count"),
        "lineage_check_pass_counts": dict(lineage_counts),
        "lineage_check_total": len(details),
        "schema_preflight": schema_preflight,
        "read_only": True,
        "source_data_modified": False,
        "v1_v1_1_data_modified": False,
        "automatic_membership_creation": False,
        "automatic_work_merging": False,
        "automatic_candidate_decisions": False,
    }

    out = {"summary": summary, "records": details}
    json_path = out_dir / f"m3_3_4_source_quality_candidate_reference_{stamp}.json"
    csv_path = out_dir / f"m3_3_4_source_quality_candidate_reference_{stamp}.csv"
    md_path = out_dir / f"m3_3_4_source_quality_candidate_reference_{stamp}.md"

    json_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "sequence", "source_occurrence_id", "source_record_id", "source_path",
        "raw_index", "author", "title", "paragraphs", "source_text_classification",
        "source_dataset_id_actual", "target_source_occurrence_row_count",
        "target_source_record_row_count", "source_occurrence_candidate_work_id",
        "candidate_pointer_status", "candidate_pointer_in_work_candidate_source_ids",
        "candidate_pointer_has_membership", "candidate_membership_rows_for_target",
        "title_author_candidate_ids", "candidate_alternatives",
        "lineage_checks", "proposed_disposition_only",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in details:
            row = dict(row)
            for key in ("paragraphs", "title_author_candidate_ids", "candidate_alternatives", "lineage_checks"):
                row[key] = json.dumps(row.get(key), ensure_ascii=False)
            writer.writerow(row)

    lines = [
        "# M3.3.4 Source Quality and Candidate Reference Audit",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Target records: **{len(details)}**",
        "- Mode: **READ ONLY**",
        "",
        "## Source text classification",
        "",
        "| Classification | Count |",
        "|---|---:|",
    ]
    lines += [f"| `{k}` | {v} |" for k, v in class_counts.items()]
    lines += [
        "",
        "## Candidate pointer integrity",
        "",
        "| Pointer status | Count |",
        "|---|---:|",
    ]
    lines += [f"| `{k}` | {v} |" for k, v in pointer_counts.items()]
    lines += [
        "",
        f"- CandidateMembership rows for target records: **{len(target_memberships_all)}**",
        f"- Candidate-scope membership rows: **{len(candidate_scope_memberships)}**",
        f"- Candidate-scope membership rows belonging to targets: **{len(candidate_scope_memberships_target)}**",
        "",
        "## Lineage checks",
        "",
        "| Check | Passed | Total |",
        "|---|---:|---:|",
    ]
    lines += [f"| `{k}` | {v} | {len(details)} |" for k, v in lineage_counts.items()]
    lines += [
        "",
        "## Dataset ID",
        "",
        f"- Actual source_dataset_id: `{json.dumps(dict(dataset_actual_counts), ensure_ascii=False)}`",
        f"- Root report null source_dataset_id count: **{summary['root_report_source_dataset_id_null_count']}**",
        "",
        "## Schema preflight",
        "",
    ]
    for name, entries in schema_preflight.items():
        lines.append(f"### {name}")
        if not entries:
            lines.append("- Not found.")
        else:
            for entry in entries:
                lines.append(f"- Path: `{entry.get('path')}`")
                lines.append(f"- Required: `{entry.get('required', [])}`")
                lines.append(f"- Properties: `{entry.get('properties', [])}`")
        lines.append("")
    lines += [
        "## Safety",
        "",
        "- No raw source data modified.",
        "- No V1/V1.1 JSONL modified.",
        "- No CandidateMembership created.",
        "- No WorkCandidate merged.",
        "- No candidate decision written.",
        "- Proposed dispositions are report-only and require a later explicit review.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print("=" * 72)
    print("M3.3.4 SOURCE QUALITY + CANDIDATE REFERENCE AUDIT COMPLETED")
    print("=" * 72)
    print("Target records:", len(details))
    print("Source text classification:", dict(class_counts))
    print("Candidate pointer status:", dict(pointer_counts))
    print("Target CandidateMembership rows:", len(target_memberships_all))
    print("Candidate-scope membership rows:", len(candidate_scope_memberships))
    print("Candidate-scope membership rows for targets:", len(candidate_scope_memberships_target))
    print("Source dataset ID actual:", dict(dataset_actual_counts))
    print("\nOUTPUT FILES")
    print("JSON:", json_path)
    print("CSV:", csv_path)
    print("Markdown:", md_path)
    print("\nREAD ONLY: YES")
    print("SOURCE DATA MODIFIED: NO")
    print("V1/V1.1 DATA MODIFIED: NO")
    print("AUTOMATIC MEMBERSHIP CREATION: NO")
    print("AUTOMATIC WORK MERGING: NO")
    print("AUTOMATIC CANDIDATE DECISIONS: NO")
    print("=" * 72)


if __name__ == "__main__":
    main()
