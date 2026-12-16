#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3.3.3 pre-repair source-payload trace audit
READ ONLY: does not modify V1.0/V1.1 source data or generated tables.

Run from the project root:
  python scripts/audit_m3_3_3_source_payload_trace.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

DETAIL_REPORT = Path(
    "data/processed/v1_1/reports/"
    "m3_3_2_candidate_evidence_detail_20261215_200225.json"
)
ROOT_REPORT_CANDIDATES = [
    # Prefer the later rerun already shown in the user's PowerShell output.
    Path("data/processed/v1_1/reports/m3_3_2_root_cause_20261215_200023.json"),
    # Fall back to the earlier report uploaded in this conversation.
    Path("data/processed/v1_1/reports/m3_3_2_root_cause_20261215_193823.json"),
]

JSONL_INPUTS = {
    "source_occurrences": Path("data/processed/v1/source_occurrences.jsonl"),
    "source_records": Path("data/processed/v1/source_records.jsonl"),
    "text_versions": Path("data/processed/v1/text_versions.jsonl"),
    "work_candidates": Path("data/processed/v1/work_candidates.jsonl"),
    "candidate_memberships": Path(
        "data/processed/v1_1/candidates/candidate_memberships.jsonl"
    ),
    "normalization_results": Path(
        "data/processed/v1_1/normalization/normalization_results.jsonl"
    ),
}

TEXT_KEY_RE = re.compile(
    r"(text|content|poem|verse|paragraph|body|raw|original|verbatim|"
    r"normalized|title|author|line|segment|sentence|value)",
    re.IGNORECASE,
)
ID_KEY_RE = re.compile(r"(id|uuid|uid)$", re.IGNORECASE)
INDEX_RE = re.compile(r"@index:(\d+)")
UUID_RE = re.compile(r"#([0-9a-fA-F-]{36})@index:")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def walk_values(obj: Any, path: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], Any]]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from walk_values(value, path + (str(key),))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from walk_values(value, path + (f"[{i}]",))
    else:
        yield path, obj


def compact(value: Any, limit: int = 500) -> dict[str, Any]:
    if isinstance(value, str):
        return {
            "type": "string",
            "length": len(value),
            "preview": value[:limit],
            "repr": repr(value[:limit]),
        }
    if isinstance(value, list):
        samples = []
        for item in value[:5]:
            if isinstance(item, str):
                samples.append({"type": "string", "length": len(item), "preview": item[:limit]})
            elif isinstance(item, (int, float, bool)) or item is None:
                samples.append(item)
            else:
                samples.append({"type": type(item).__name__})
        return {
            "type": "list",
            "length": len(value),
            "item_types": dict(Counter(type(x).__name__ for x in value)),
            "samples": samples,
        }
    if isinstance(value, dict):
        return {"type": "dict", "keys": list(value.keys())[:80], "key_count": len(value)}
    return {"type": type(value).__name__, "value": value}


def text_fields(obj: Any, max_fields: int = 30) -> list[dict[str, Any]]:
    found = []
    for path, value in walk_values(obj):
        if not path:
            continue
        key = path[-1].strip("[]")
        if TEXT_KEY_RE.search(key) and not re.search(r"(sha|hash|digest)", key, re.I):
            found.append({
                "field_path": ".".join(path),
                **compact(value, 600),
            })
            if len(found) >= max_fields:
                break
    return found


def identity_values(obj: Any) -> set[str]:
    values = set()
    for path, value in walk_values(obj):
        if isinstance(value, str) and value:
            key = path[-1].strip("[]") if path else ""
            if ID_KEY_RE.search(key) or value.startswith(("chinese_poetry_b1@", "WKC-")):
                values.add(value)
    return values


def matched_ids(obj: Any, wanted: set[str]) -> set[str]:
    found = set()
    for _, value in walk_values(obj):
        if isinstance(value, str) and value in wanted:
            found.add(value)
    return found


def json_preview(obj: Any, limit: int = 2400) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        s = repr(obj)
    return s[:limit]


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line), None
            except Exception as exc:
                yield line_no, None, str(exc)


def safe_rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except Exception:
        return str(path)


def main() -> int:
    print("=" * 78)
    print("M3.3.3 PRE-REPAIR SOURCE-PAYLOAD TRACE AUDIT")
    print("=" * 78)
    print("Project root:", ROOT)

    detail_path = ROOT / DETAIL_REPORT
    root_path = next(
        (ROOT / candidate for candidate in ROOT_REPORT_CANDIDATES
         if (ROOT / candidate).is_file()),
        None,
    )
    if not detail_path.is_file():
        raise FileNotFoundError(f"Required detail report not found: {detail_path}")
    if root_path is None:
        raise FileNotFoundError(
            "Neither root-cause report was found: "
            + ", ".join(str(ROOT / x) for x in ROOT_REPORT_CANDIDATES)
        )

    root_report_rel = root_path.relative_to(ROOT)
    print("Using root-cause report:", root_report_rel)

    detail = load_json(detail_path)
    root_report = load_json(root_path)
    targets = detail.get("records", [])
    root_rows = root_report.get("results", [])

    if len(targets) != 180 or len(root_rows) != 180:
        raise RuntimeError(
            f"Expected 180 records in both reports; detail={len(targets)}, "
            f"root={len(root_rows)}. No source data changed."
        )

    detail_map = {x["source_occurrence_id"]: x for x in targets}
    root_map = {x["source_occurrence_id"]: x for x in root_rows}
    detail_ids = set(detail_map)
    root_ids = set(root_map)

    if len(detail_map) != 180 or len(root_map) != 180:
        raise RuntimeError("Duplicate source_occurrence_id detected in input reports.")

    # Candidate IDs are collected from the detailed report and cross-linked to targets.
    candidate_to_targets: dict[str, set[str]] = defaultdict(set)
    target_to_candidates: dict[str, list[str]] = {}
    for row in targets:
        oid = row["source_occurrence_id"]
        cids = []
        for item in row.get("title_author_candidate_summaries", []) or []:
            cid = item.get("candidate_work_id")
            if cid:
                cids.append(cid)
                candidate_to_targets[cid].add(oid)
        for cid in row.get("title_author_candidate_ids", []) or []:
            if cid and cid not in cids:
                cids.append(cid)
                candidate_to_targets[cid].add(oid)
        target_to_candidates[oid] = cids

    occurrence_ids = set(detail_ids)
    record_ids = {x["source_record_id"] for x in targets if x.get("source_record_id")}
    candidate_ids = set(candidate_to_targets)
    all_ids = occurrence_ids | record_ids | candidate_ids

    # Cross-report consistency checks.
    root_status_by_id = {x["source_occurrence_id"]: x.get("status") for x in root_rows}
    detail_candidate_ids_by_id = {
        x["source_occurrence_id"]: set(x.get("title_author_candidate_ids") or [])
        for x in targets
    }
    root_candidate_ids_by_id = {
        x["source_occurrence_id"]: set(
            (x.get("candidate_evidence") or {}).get("exact_title_author_matches") or []
        )
        for x in root_rows
    }
    candidate_evidence_disagreements = [
        oid for oid in detail_ids
        if detail_candidate_ids_by_id.get(oid, set()) != root_candidate_ids_by_id.get(oid, set())
    ]

    source_path_counts = Counter(x.get("source_path", "") for x in targets)
    source_files = sorted(p for p in source_path_counts if p)

    # Trace the exact raw array item referenced by the source occurrence ID.
    raw_results = {}
    raw_cache = {}
    for row in targets:
        oid = row["source_occurrence_id"]
        rel = row.get("source_path", "")
        result = {
            "source_path": rel,
            "index": None,
            "status": "NOT_CHECKED",
            "raw_array_length": None,
            "raw_record_keys": [],
            "raw_identity_fields": [],
            "raw_text_fields": [],
            "raw_record_preview": "",
            "uuid_in_occurrence_id": None,
            "uuid_matches_raw_record": None,
            "error": None,
        }

        # Restrict file reads to the expected Chinese-poetry raw directory.
        if not rel.startswith("data/raw/chinese-poetry/全唐诗/") or not rel.endswith(".json"):
            result["status"] = "UNEXPECTED_SOURCE_PATH"
            result["error"] = "Source path is outside the expected raw dataset directory."
            raw_results[oid] = result
            continue

        idx_match = INDEX_RE.search(oid)
        uuid_match = UUID_RE.search(oid)
        if not idx_match:
            result["status"] = "INDEX_NOT_FOUND_IN_OCCURRENCE_ID"
            raw_results[oid] = result
            continue

        index = int(idx_match.group(1))
        expected_uuid = uuid_match.group(1) if uuid_match else None
        result["index"] = index
        result["uuid_in_occurrence_id"] = expected_uuid

        raw_path = ROOT / rel
        if not raw_path.is_file():
            result["status"] = "RAW_FILE_MISSING"
            result["error"] = f"Missing raw file: {rel}"
            raw_results[oid] = result
            continue

        try:
            if rel not in raw_cache:
                raw_cache[rel] = load_json(raw_path)
            raw_data = raw_cache[rel]

            if isinstance(raw_data, list):
                result["raw_array_length"] = len(raw_data)
                if index < 0 or index >= len(raw_data):
                    result["status"] = "INDEX_OUT_OF_RANGE"
                    raw_results[oid] = result
                    continue
                raw_record = raw_data[index]
            elif isinstance(raw_data, dict):
                # Do not guess a key/index mapping for object-shaped files.
                result["status"] = "RAW_ROOT_IS_OBJECT_NEEDS_MAPPING"
                result["raw_record_keys"] = list(raw_data.keys())[:80]
                raw_results[oid] = result
                continue
            else:
                result["status"] = "UNSUPPORTED_RAW_ROOT_TYPE"
                result["error"] = type(raw_data).__name__
                raw_results[oid] = result
                continue

            if not isinstance(raw_record, dict):
                result["status"] = "RAW_ITEM_NOT_OBJECT"
                result["raw_record_preview"] = json_preview(raw_record)
                raw_results[oid] = result
                continue

            result["raw_record_keys"] = list(raw_record.keys())
            id_fields = []
            for path, value in walk_values(raw_record):
                if isinstance(value, str):
                    key = path[-1].strip("[]") if path else ""
                    if ID_KEY_RE.search(key):
                        id_fields.append({"field": ".".join(path), "value": value})
            result["raw_identity_fields"] = id_fields
            uuid_values = {
                x["value"].lower() for x in id_fields
                if isinstance(x.get("value"), str)
            }
            result["uuid_matches_raw_record"] = (
                expected_uuid.lower() in uuid_values if expected_uuid and uuid_values else None
            )
            result["raw_text_fields"] = text_fields(raw_record)
            result["raw_record_preview"] = json_preview(raw_record, 3000)
            result["status"] = "RAW_ROW_READ"
        except Exception as exc:
            result["status"] = "RAW_READ_ERROR"
            result["error"] = repr(exc)

        raw_results[oid] = result

    # Scan the canonical V1/V1.1 JSONL files once each; no recursive filename guessing.
    jsonl_matches_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    jsonl_file_summary = {}
    for key, rel_path in JSONL_INPUTS.items():
        path = ROOT / rel_path
        file_summary = {
            "path": str(rel_path),
            "exists": path.is_file(),
            "rows_scanned": 0,
            "rows_with_target_ids": 0,
            "rows_with_candidate_ids": 0,
            "parse_errors": 0,
            "parse_error_examples": [],
            "matched_rows": [],
        }
        if not path.is_file():
            file_summary["status"] = "MISSING"
            jsonl_file_summary[key] = file_summary
            continue

        file_summary["status"] = "SCANNED"
        for line_no, obj, error in iter_jsonl(path):
            if error:
                file_summary["parse_errors"] += 1
                if len(file_summary["parse_error_examples"]) < 5:
                    file_summary["parse_error_examples"].append({
                        "line": line_no, "error": error[:300]
                    })
                continue

            file_summary["rows_scanned"] += 1
            hits = matched_ids(obj, all_ids)
            target_hits = hits & (occurrence_ids | record_ids)
            candidate_hits = hits & candidate_ids
            if not target_hits and not candidate_hits:
                continue

            file_summary["rows_with_target_ids"] += bool(target_hits)
            file_summary["rows_with_candidate_ids"] += bool(candidate_hits)

            target_hit_occurrences = set()
            for hit in target_hits:
                if hit in detail_map:
                    target_hit_occurrences.add(hit)
                else:
                    # source_record_id -> its corresponding occurrence id
                    for target in targets:
                        if target.get("source_record_id") == hit:
                            target_hit_occurrences.add(target["source_occurrence_id"])
                            break
            for cid in candidate_hits:
                target_hit_occurrences.update(candidate_to_targets.get(cid, set()))

            entry = {
                "file_key": key,
                "line_number": line_no,
                "matched_target_occurrence_ids": sorted(target_hit_occurrences),
                "matched_target_or_record_ids": sorted(target_hits),
                "matched_candidate_work_ids": sorted(candidate_hits),
                "top_level_keys": list(obj.keys()) if isinstance(obj, dict) else [],
                "text_fields": text_fields(obj),
                "row_preview": json_preview(obj, 2600),
            }
            file_summary["matched_rows"].append(entry)
            for oid in target_hit_occurrences:
                jsonl_matches_by_target[oid].append({
                    "file_key": key,
                    "line_number": line_no,
                    "matched_target_or_record_ids": sorted(target_hits),
                    "matched_candidate_work_ids": sorted(candidate_hits),
                    "text_fields": entry["text_fields"],
                    "row_preview": entry["row_preview"],
                })

        jsonl_file_summary[key] = file_summary

    # Per-target trace record.
    traced_records = []
    for i, row in enumerate(targets, 1):
        oid = row["source_occurrence_id"]
        root_row = root_map.get(oid, {})
        raw = raw_results.get(oid, {})
        detail_cids = sorted(detail_candidate_ids_by_id.get(oid, set()))
        root_cids = sorted(root_candidate_ids_by_id.get(oid, set()))

        traced_records.append({
            "sequence": i,
            "source_occurrence_id": oid,
            "source_record_id": row.get("source_record_id"),
            "source_dataset_id_detail_report": row.get("source_dataset_id"),
            "source_dataset_id_root_report": root_row.get("source_dataset_id"),
            "source_path": row.get("source_path"),
            "title_as_recorded": row.get("title_as_recorded"),
            "author_name_as_recorded": row.get("author_name_as_recorded"),
            "root_cause_code": row.get("root_cause_code"),
            "source_verbatim_version_count": row.get("source_verbatim_version_count"),
            "source_verbatim_text_length_reported": row.get("source_verbatim_text_length"),
            "normalized_text_length_reported": row.get("normalized_text_length"),
            "normalization_profile_id": row.get("normalization_profile_id"),
            "candidate_membership_row_count": row.get("candidate_membership_row_count"),
            "title_author_candidate_ids": detail_cids,
            "root_report_candidate_ids": root_cids,
            "root_report_status": root_status_by_id.get(oid),
            "candidate_evidence_consistent_between_reports": detail_cids == root_cids,
            "raw_trace": raw,
            "jsonl_matches": jsonl_matches_by_target.get(oid, []),
        })

    # Inventory relevant directories without guessing or auto-selecting extra inputs.
    directory_inventory = {}
    for rel_dir in (
        Path("data/processed/v1"),
        Path("data/processed/v1_1/normalization"),
        Path("data/processed/v1_1/candidates"),
    ):
        abs_dir = ROOT / rel_dir
        directory_inventory[str(rel_dir)] = (
            sorted(x.name for x in abs_dir.iterdir() if x.is_file())
            if abs_dir.is_dir() else None
        )

    # Summary and quality gates.
    raw_status_counts = Counter(x["status"] for x in raw_results.values())
    detail_cause_counts = Counter(x.get("root_cause_code") for x in targets)
    verbatim_length_counts = Counter(str(x.get("source_verbatim_text_length")) for x in targets)
    normalized_length_counts = Counter(str(x.get("normalized_text_length")) for x in targets)
    root_dataset_null_count = sum(x.get("source_dataset_id") is None for x in root_rows)
    detail_dataset_values = Counter(x.get("source_dataset_id") for x in targets)

    summary = {
        "report_type": "M3.3.3 Pre-Repair Source-Payload Trace Audit",
        "generated_at": datetime.now().astimezone().isoformat(),
        "project_root": str(ROOT),
        "target_count": len(targets),
        "cross_report": {
            "detail_target_count": len(detail_ids),
            "root_target_count": len(root_ids),
            "target_id_sets_equal": detail_ids == root_ids,
            "candidate_evidence_disagreement_count": len(candidate_evidence_disagreements),
            "candidate_evidence_disagreement_ids": candidate_evidence_disagreements,
            "root_status_distribution": dict(Counter(root_status_by_id.values())),
            "detail_root_cause_distribution": dict(detail_cause_counts),
            "detail_source_dataset_distribution": dict(detail_dataset_values),
            "root_source_dataset_null_count": root_dataset_null_count,
        },
        "source_text_length_distribution": {
            "source_verbatim_text_length": dict(verbatim_length_counts),
            "normalized_text_length": dict(normalized_length_counts),
        },
        "raw_source_trace": {
            "source_file_distribution": dict(source_path_counts),
            "raw_row_status_distribution": dict(raw_status_counts),
            "raw_files_loaded": sorted(raw_cache.keys()),
        },
        "directory_inventory": directory_inventory,
        "jsonl_scan": {
            key: {
                "path": value["path"],
                "exists": value["exists"],
                "status": value.get("status"),
                "rows_scanned": value["rows_scanned"],
                "rows_with_target_ids": value["rows_with_target_ids"],
                "rows_with_candidate_ids": value["rows_with_candidate_ids"],
                "parse_errors": value["parse_errors"],
            }
            for key, value in jsonl_file_summary.items()
        },
        "candidate_work_ids_in_scope": sorted(candidate_ids),
        "input_reports": {
            "detail": {
                "path": str(DETAIL_REPORT),
                "sha256": sha256_file(detail_path),
                "generated_at": detail.get("summary", {}).get("generated_at"),
            },
            "root_cause": {
                "path": str(root_report_rel),
                "sha256": sha256_file(root_path),
                "generated_at": root_report.get("generated_at"),
            },
        },
        "read_only": True,
        "source_data_modified": False,
        "v1_data_modified": False,
        "v1_1_data_modified": False,
        "automatic_membership_creation": False,
        "automatic_work_merging": False,
    }

    report = {
        "summary": summary,
        "records": traced_records,
        "jsonl_file_details": jsonl_file_summary,
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "data/processed/v1_1/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"m3_3_3_source_payload_trace_{stamp}"
    json_out = out_dir / f"{stem}.json"
    csv_out = out_dir / f"{stem}.csv"
    md_out = out_dir / f"{stem}.md"

    with json_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    csv_fields = [
        "sequence", "source_path", "source_occurrence_id", "source_record_id",
        "title_as_recorded", "author_name_as_recorded", "root_cause_code",
        "source_verbatim_text_length_reported", "normalized_text_length_reported",
        "raw_index", "raw_status", "raw_record_keys", "raw_text_fields",
        "jsonl_match_locations", "title_author_candidate_ids",
        "candidate_evidence_consistent_between_reports",
    ]
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in traced_records:
            raw = row["raw_trace"]
            writer.writerow({
                "sequence": row["sequence"],
                "source_path": row["source_path"],
                "source_occurrence_id": row["source_occurrence_id"],
                "source_record_id": row["source_record_id"],
                "title_as_recorded": row["title_as_recorded"],
                "author_name_as_recorded": row["author_name_as_recorded"],
                "root_cause_code": row["root_cause_code"],
                "source_verbatim_text_length_reported": row["source_verbatim_text_length_reported"],
                "normalized_text_length_reported": row["normalized_text_length_reported"],
                "raw_index": raw.get("index"),
                "raw_status": raw.get("status"),
                "raw_record_keys": json.dumps(raw.get("raw_record_keys", []), ensure_ascii=False),
                "raw_text_fields": json.dumps(raw.get("raw_text_fields", []), ensure_ascii=False),
                "jsonl_match_locations": json.dumps(
                    [f'{m["file_key"]}:{m["line_number"]}' for m in row["jsonl_matches"]],
                    ensure_ascii=False,
                ),
                "title_author_candidate_ids": json.dumps(
                    row["title_author_candidate_ids"], ensure_ascii=False
                ),
                "candidate_evidence_consistent_between_reports":
                    row["candidate_evidence_consistent_between_reports"],
            })

    lines = [
        "# M3.3.3 Pre-Repair Source-Payload Trace Audit",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Targets: {summary['target_count']}",
        f"- Target ID sets equal across M3.3.2 reports: {summary['cross_report']['target_id_sets_equal']}",
        f"- Candidate evidence disagreements: {summary['cross_report']['candidate_evidence_disagreement_count']}",
        f"- Raw row status: `{dict(raw_status_counts)}`",
        f"- Root causes: `{dict(detail_cause_counts)}`",
        f"- Source verbatim length: `{dict(verbatim_length_counts)}`",
        f"- Normalized text length: `{dict(normalized_length_counts)}`",
        "",
        "## JSONL scan",
        "",
        "| File key | Exists | Rows scanned | Target hits | Candidate hits | Parse errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, item in jsonl_file_summary.items():
        lines.append(
            f"| {key} | {item['exists']} | {item['rows_scanned']} | "
            f"{item['rows_with_target_ids']} | {item['rows_with_candidate_ids']} | "
            f"{item['parse_errors']} |"
        )

    lines += [
        "",
        "## Records requiring attention",
        "",
        "| # | Source file | Title | Author | Root cause | Raw status | Raw text fields | Candidate IDs |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for row in traced_records:
        raw = row["raw_trace"]
        fields = []
        for item in raw.get("raw_text_fields", [])[:4]:
            fields.append(
                f"{item.get('field_path')}={item.get('preview', item.get('samples', item.get('type')))!r}"
            )
        lines.append(
            f"| {row['sequence']} | `{Path(row['source_path'] or '').name}` | "
            f"{row['title_as_recorded'] or ''} | {row['author_name_as_recorded'] or ''} | "
            f"{row['root_cause_code']} | {raw.get('status')} | "
            f"{'; '.join(fields).replace('|', '/')} | "
            f"{', '.join(row['title_author_candidate_ids'])} |"
        )

    lines += [
        "",
        "## Safety",
        "",
        "- READ ONLY. No source, V1, or V1.1 data was changed.",
        "- No CandidateMembership was created.",
        "- No WorkCandidate was merged or modified.",
        "- This report is diagnostic evidence only; it does not authorize automatic repair.",
        "",
    ]
    md_out.write_text("\n".join(lines), encoding="utf-8")

    print("\nRELEVANT DIRECTORY INVENTORY")
    for directory, files in directory_inventory.items():
        print(directory, "=>", files)

    print("\nCROSS-REPORT RECONCILIATION")
    print("Target ID sets equal:", detail_ids == root_ids)
    print("Candidate evidence disagreements:", len(candidate_evidence_disagreements))
    print("Detail dataset distribution:", dict(detail_dataset_values))
    print("Root report dataset_id null rows:", root_dataset_null_count)

    print("\nSOURCE TEXT LENGTHS")
    print("Source verbatim:", dict(verbatim_length_counts))
    print("Normalized:", dict(normalized_length_counts))
    print("Root causes:", dict(detail_cause_counts))

    print("\nRAW SOURCE ROW TRACE")
    print(dict(raw_status_counts))

    print("\nJSONL INPUT SCAN")
    for key, item in jsonl_file_summary.items():
        print(
            f"{key}: exists={item['exists']}, rows={item['rows_scanned']}, "
            f"target_hits={item['rows_with_target_ids']}, "
            f"candidate_hits={item['rows_with_candidate_ids']}, "
            f"parse_errors={item['parse_errors']}"
        )

    print("\nOUTPUT FILES")
    print("JSON:", json_out)
    print("CSV:", csv_out)
    print("Markdown:", md_out)
    print("\nREAD ONLY: source/V1/V1.1 data modified = NO")
    print("AUTOMATIC MEMBERSHIP CREATION = NO")
    print("AUTOMATIC WORK MERGING = NO")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nFATAL:", repr(exc), file=sys.stderr)
        print("No source data was modified.", file=sys.stderr)
        raise SystemExit(2)
