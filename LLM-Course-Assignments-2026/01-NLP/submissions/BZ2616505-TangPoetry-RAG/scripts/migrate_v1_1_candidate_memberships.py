#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TangPoetry-RAG V1.1 - CandidateMembership baseline migration.

Reads V1.0 only; writes a new V1.1 CandidateMembership JSONL file.
It does NOT modify any file under data/processed/v1.

Run from any working directory:
    python scripts/migrate_v1_1_candidate_memberships.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


EXPECTED_EDGE_COUNT = 149_028

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V1_DIR = PROJECT_ROOT / "data" / "processed" / "v1"
V11_DIR = PROJECT_ROOT / "data" / "processed" / "v1_1"

CANDIDATES_FILE = V1_DIR / "work_candidates.jsonl"
OCCURRENCES_FILE = V1_DIR / "source_occurrences.jsonl"
SCHEMA_FILE = (
    PROJECT_ROOT
    / "schemas"
    / "v1.1_v0.2"
    / "candidate_memberships.schema.json"
)

OUTPUT_DIR = V11_DIR / "candidates"
REPORT_DIR = V11_DIR / "reports"
OUTPUT_FILE = OUTPUT_DIR / "candidate_memberships.jsonl"
REPORT_FILE = REPORT_DIR / "candidate_membership_migration_report.json"

ID_PREFIX = "CBM-"
ID_PATTERN = re.compile(r"^CBM-[0-9a-f]{32}$")
PROFILE_ID_PATTERN = re.compile(r"^NPR-[0-9a-f]{32}$")
DECISION_ID_PATTERN = re.compile(r"^CDS-[0-9a-f]{32}$")

ALLOWED_FIELDS = {
    "schema_version",
    "candidate_membership_id",
    "candidate_work_id",
    "source_occurrence_id",
    "membership_basis",
    "membership_status",
    "candidate_algorithm_version",
    "normalization_profile_id",
    "decision_id",
    "evidence_ids",
    "created_at",
    "notes",
}

REQUIRED_FIELDS = {
    "schema_version",
    "candidate_membership_id",
    "candidate_work_id",
    "source_occurrence_id",
    "membership_basis",
    "membership_status",
    "created_at",
}

ERROR_LIMIT = 100


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_datetime(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        # JSON Schema format "date-time" requires an explicit UTC offset.
        return parsed.tzinfo is not None and parsed.utcoffset() is not None
    except ValueError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path, digest: hashlib._Hash | None = None) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("rb") as f:
        for line_no, raw in enumerate(f, start=1):
            if digest is not None:
                digest.update(raw)
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw.decode("utf-8-sig"))
            except Exception as exc:
                raise RuntimeError(f"{path} 第 {line_no} 行不是有效 UTF-8 JSON：{exc}") from exc
            if not isinstance(obj, dict):
                raise RuntimeError(f"{path} 第 {line_no} 行顶层必须是 JSON object")
            yield line_no, obj


def stable_membership_id(candidate_work_id: str, source_occurrence_id: str) -> str:
    # Exact V0.2 README algorithm:
    # SHA256(UTF-8("TangPoetry-RAG|CandidateMembership|v1|"
    #              + candidate_work_id + "\n" + source_occurrence_id))[:32]
    payload = (
        "TangPoetry-RAG|CandidateMembership|v1|"
        + candidate_work_id
        + "\n"
        + source_occurrence_id
    ).encode("utf-8")
    return ID_PREFIX + hashlib.sha256(payload).hexdigest()[:32]


def validate_schema_record(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    extra = set(record) - ALLOWED_FIELDS
    missing = REQUIRED_FIELDS - set(record)
    if extra:
        errors.append(f"包含 Schema 未定义字段：{sorted(extra)}")
    if missing:
        errors.append(f"缺少必需字段：{sorted(missing)}")

    if record.get("schema_version") != "1.1":
        errors.append("schema_version 必须为 1.1")

    mid = record.get("candidate_membership_id")
    if not isinstance(mid, str) or not ID_PATTERN.fullmatch(mid):
        errors.append("candidate_membership_id 不符合 CBM- + 32位小写十六进制格式")

    for field in ("candidate_work_id", "source_occurrence_id"):
        value = record.get(field)
        if not isinstance(value, str) or not value:
            errors.append(f"{field} 必须是非空字符串")

    if record.get("membership_basis") not in {
        "V1_BASELINE_IMPORT",
        "EXACT_TEXT_MATCH",
        "NORMALIZED_TEXT_MATCH",
        "MANUAL_REVIEW",
        "OTHER",
    }:
        errors.append("membership_basis 不符合 Schema 枚举")

    if record.get("membership_status") not in {
        "CANDIDATE",
        "ACCEPTED",
        "REJECTED",
        "SUPERSEDED",
    }:
        errors.append("membership_status 不符合 Schema 枚举")

    if "candidate_algorithm_version" in record and not isinstance(
        record["candidate_algorithm_version"], str
    ):
        errors.append("candidate_algorithm_version 必须是字符串")

    if "normalization_profile_id" in record:
        value = record["normalization_profile_id"]
        if not isinstance(value, str) or not PROFILE_ID_PATTERN.fullmatch(value):
            errors.append("normalization_profile_id 不符合 V1.1 NPR- ID 格式")

    if "decision_id" in record:
        value = record["decision_id"]
        if not isinstance(value, str) or not DECISION_ID_PATTERN.fullmatch(value):
            errors.append("decision_id 不符合 V1.1 CDS- ID 格式")

    if "evidence_ids" in record:
        value = record["evidence_ids"]
        if (
            not isinstance(value, list)
            or any(not isinstance(x, str) or not x for x in value)
            or len(value) != len(set(value))
        ):
            errors.append("evidence_ids 必须是无重复的非空字符串数组")

    if "notes" in record and not isinstance(record["notes"], str):
        errors.append("notes 必须是字符串")

    if not parse_datetime(record.get("created_at")):
        errors.append("created_at 必须是有效 ISO 8601 date-time")

    # Conditional V0.2 rule: ACCEPTED / REJECTED / SUPERSEDED require decision_id.
    if record.get("membership_status") in {"ACCEPTED", "REJECTED", "SUPERSEDED"}:
        if "decision_id" not in record:
            errors.append("非 CANDIDATE 状态必须提供 decision_id")

    return errors


def write_report(report: dict[str, Any]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migrate V1.0 WorkCandidate.source_occurrence_ids to V1.1 CandidateMembership."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Publish candidate_memberships.jsonl after all checks pass. Without this flag, run a dry-run only.",
    )
    args = parser.parse_args()
    apply_changes = args.apply

    started_at = utc_now()
    errors: list[str] = []
    warnings: list[str] = []
    error_count = 0

    report: dict[str, Any] = {
        "project": "TangPoetry-RAG",
        "migration": "V1.0_to_V1.1_CandidateMembership",
        "schema_version": "1.1",
        "schema_pack": "V0.2",
        "status": "RUNNING",
        "mode": "APPLY" if apply_changes else "DRY_RUN",
        "started_at": started_at,
        "project_root": str(PROJECT_ROOT),
        "inputs": {},
        "expected_candidate_membership_count": EXPECTED_EDGE_COUNT,
        "counts": {},
        "validation": {},
        "warnings": warnings,
        "errors": errors,
    }

    for path in (CANDIDATES_FILE, OCCURRENCES_FILE, SCHEMA_FILE):
        if not path.is_file():
            report["status"] = "FAILED"
            errors.append(f"必需文件不存在：{path}")
            report["finished_at"] = utc_now()
            write_report(report)
            print(f"[ERROR] 必需文件不存在：{path}", file=sys.stderr)
            print(f"[REPORT] {REPORT_FILE}")
            return 2

    try:
        schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8-sig"))
        if schema.get("title") != "CandidateMembership":
            raise RuntimeError("指定 Schema 文件的 title 不是 CandidateMembership")
        if schema.get("properties", {}).get("schema_version", {}).get("const") != "1.1":
            raise RuntimeError("CandidateMembership Schema 版本不是 1.1")
        if set(schema.get("required", [])) != REQUIRED_FIELDS:
            raise RuntimeError(
                "脚本内置必需字段与当前 CandidateMembership Schema 不一致；"
                "请先审阅 Schema，再更新迁移脚本。"
            )
        if set(schema.get("properties", {}).keys()) != ALLOWED_FIELDS:
            raise RuntimeError(
                "脚本内置字段集合与当前 CandidateMembership Schema 不一致；"
                "请先审阅 Schema，再更新迁移脚本。"
            )
    except Exception as exc:
        report["status"] = "FAILED"
        errors.append(f"Schema 检查失败：{exc}")
        report["finished_at"] = utc_now()
        write_report(report)
        print(f"[ERROR] Schema 检查失败：{exc}", file=sys.stderr)
        print(f"[REPORT] {REPORT_FILE}")
        return 2

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    temp_db_path: str | None = None
    temp_output_path: Path | None = None

    try:
        fd, temp_db_path = tempfile.mkstemp(prefix="tangpoetry_v11_cbm_", suffix=".sqlite")
        os.close(fd)

        conn = sqlite3.connect(temp_db_path)
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=FILE")
        conn.execute("PRAGMA cache_size=-64000")
        conn.execute(
            """
            CREATE TABLE source_occurrences (
                source_occurrence_id TEXT PRIMARY KEY,
                candidate_work_id TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE candidate_ids (
                candidate_work_id TEXT PRIMARY KEY
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE candidate_memberships (
                candidate_membership_id TEXT PRIMARY KEY,
                candidate_work_id TEXT NOT NULL,
                source_occurrence_id TEXT NOT NULL,
                UNIQUE(candidate_work_id, source_occurrence_id)
            )
            """
        )

        # Pass 1: index source occurrences without loading the full file into memory.
        occurrence_digest = hashlib.sha256()
        occurrence_count = 0
        duplicate_occurrence_count = 0

        for line_no, occurrence in iter_jsonl(OCCURRENCES_FILE, occurrence_digest):
            occurrence_id = occurrence.get("source_occurrence_id")
            candidate_id = occurrence.get("candidate_work_id")

            if not isinstance(occurrence_id, str) or not occurrence_id:
                error_count += 1
                if len(errors) < ERROR_LIMIT:
                    errors.append(
                        f"source_occurrences.jsonl:{line_no} 缺少有效 source_occurrence_id"
                    )
                continue

            if candidate_id is not None and (
                not isinstance(candidate_id, str) or not candidate_id
            ):
                error_count += 1
                if len(errors) < ERROR_LIMIT:
                    errors.append(
                        f"source_occurrences.jsonl:{line_no} candidate_work_id 类型无效"
                    )
                candidate_id = None

            try:
                conn.execute(
                    "INSERT INTO source_occurrences VALUES (?, ?)",
                    (occurrence_id, candidate_id),
                )
                occurrence_count += 1
            except sqlite3.IntegrityError:
                duplicate_occurrence_count += 1
                error_count += 1
                if len(errors) < ERROR_LIMIT:
                    errors.append(
                        f"source_occurrences.jsonl:{line_no} source_occurrence_id 重复："
                        f"{occurrence_id[:180]}"
                    )

        conn.commit()
        report["inputs"]["source_occurrences"] = {
            "path": str(OCCURRENCES_FILE),
            "sha256": occurrence_digest.hexdigest(),
            "unique_records_indexed": occurrence_count,
            "duplicate_ids": duplicate_occurrence_count,
        }

        # Pass 2: expand each candidate's source_occurrence_ids into explicit edges.
        candidates_digest = hashlib.sha256()
        candidate_count = 0
        edge_count = 0
        duplicate_candidate_count = 0
        duplicate_edge_count = 0
        missing_occurrence_count = 0
        candidate_mismatch_count = 0
        malformed_candidate_count = 0
        invalid_output_record_count = 0
        omitted_legacy_profile_count = 0

        fd, temp_output_name = tempfile.mkstemp(
            prefix="candidate_memberships_", suffix=".jsonl.tmp", dir=str(OUTPUT_DIR)
        )
        os.close(fd)
        temp_output_path = Path(temp_output_name)

        with temp_output_path.open("w", encoding="utf-8", newline="\n") as out:
            for line_no, candidate in iter_jsonl(CANDIDATES_FILE, candidates_digest):
                candidate_count += 1
                candidate_id = candidate.get("candidate_work_id")
                occurrence_ids = candidate.get("source_occurrence_ids")
                created_at = candidate.get("created_at")
                algorithm_version = candidate.get("algorithm_version")
                legacy_profile_id = candidate.get("normalization_profile_id")

                if not isinstance(candidate_id, str) or not candidate_id:
                    malformed_candidate_count += 1
                    error_count += 1
                    if len(errors) < ERROR_LIMIT:
                        errors.append(
                            f"work_candidates.jsonl:{line_no} 缺少有效 candidate_work_id"
                        )
                    continue

                try:
                    conn.execute("INSERT INTO candidate_ids VALUES (?)", (candidate_id,))
                except sqlite3.IntegrityError:
                    duplicate_candidate_count += 1
                    error_count += 1
                    if len(errors) < ERROR_LIMIT:
                        errors.append(
                            f"work_candidates.jsonl:{line_no} candidate_work_id 重复：{candidate_id}"
                        )
                    continue

                if not isinstance(occurrence_ids, list):
                    malformed_candidate_count += 1
                    error_count += 1
                    if len(errors) < ERROR_LIMIT:
                        errors.append(
                            f"work_candidates.jsonl:{line_no} source_occurrence_ids 不是数组"
                        )
                    continue

                if not parse_datetime(created_at):
                    malformed_candidate_count += 1
                    error_count += 1
                    if len(errors) < ERROR_LIMIT:
                        errors.append(
                            f"work_candidates.jsonl:{line_no} created_at 缺失或不是有效 date-time"
                        )
                    continue

                if isinstance(legacy_profile_id, str) and legacy_profile_id:
                    # V1.0 profile IDs such as match_nfkc_remove_whitespace_punctuation_v1
                    # do not satisfy the V1.1 NPR-<32 hex> contract. Do not copy them.
                    omitted_legacy_profile_count += 1

                seen_in_candidate: set[str] = set()

                for occurrence_id in occurrence_ids:
                    if not isinstance(occurrence_id, str) or not occurrence_id:
                        error_count += 1
                        if len(errors) < ERROR_LIMIT:
                            errors.append(
                                f"candidate {candidate_id}: source_occurrence_ids 含无效值"
                            )
                        continue

                    if occurrence_id in seen_in_candidate:
                        duplicate_edge_count += 1
                        error_count += 1
                        if len(errors) < ERROR_LIMIT:
                            errors.append(
                                f"candidate {candidate_id}: source_occurrence_ids 内重复："
                                f"{occurrence_id[:180]}"
                            )
                        continue
                    seen_in_candidate.add(occurrence_id)

                    row = conn.execute(
                        """
                        SELECT candidate_work_id
                        FROM source_occurrences
                        WHERE source_occurrence_id = ?
                        """,
                        (occurrence_id,),
                    ).fetchone()

                    if row is None:
                        missing_occurrence_count += 1
                        error_count += 1
                        if len(errors) < ERROR_LIMIT:
                            errors.append(
                                f"candidate {candidate_id}: 找不到 source_occurrence_id："
                                f"{occurrence_id[:180]}"
                            )
                        continue

                    occurrence_candidate_id = row[0]
                    if occurrence_candidate_id != candidate_id:
                        candidate_mismatch_count += 1
                        error_count += 1
                        if len(errors) < ERROR_LIMIT:
                            errors.append(
                                "候选与来源单元的 candidate_work_id 不一致："
                                f"candidate={candidate_id}; "
                                f"occurrence={occurrence_id[:150]}; "
                                f"occurrence.candidate_work_id={occurrence_candidate_id}"
                            )
                        continue

                    membership_id = stable_membership_id(candidate_id, occurrence_id)
                    record: dict[str, Any] = {
                        "schema_version": "1.1",
                        "candidate_membership_id": membership_id,
                        "candidate_work_id": candidate_id,
                        "source_occurrence_id": occurrence_id,
                        "membership_basis": "V1_BASELINE_IMPORT",
                        "membership_status": "CANDIDATE",
                        "created_at": created_at,
                        "notes": (
                            "Imported from V1.0 WorkCandidate.source_occurrence_ids; "
                            "this candidate membership does not confirm historical work identity."
                        ),
                    }

                    if isinstance(algorithm_version, str) and algorithm_version:
                        record["candidate_algorithm_version"] = algorithm_version

                    record_errors = validate_schema_record(record)
                    if record_errors:
                        invalid_output_record_count += 1
                        error_count += 1
                        if len(errors) < ERROR_LIMIT:
                            errors.append(
                                f"生成的 CandidateMembership {membership_id} 不符合 Schema："
                                + "；".join(record_errors)
                            )
                        continue

                    try:
                        conn.execute(
                            """
                            INSERT INTO candidate_memberships
                            VALUES (?, ?, ?)
                            """,
                            (membership_id, candidate_id, occurrence_id),
                        )
                    except sqlite3.IntegrityError as exc:
                        duplicate_edge_count += 1
                        error_count += 1
                        if len(errors) < ERROR_LIMIT:
                            errors.append(
                                f"CandidateMembership 重复或 ID 冲突：{membership_id} ({exc})"
                            )
                        continue

                    out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                    out.write("\n")
                    edge_count += 1

        conn.commit()

        # Reverse check: every non-null V1.0 occurrence.candidate_work_id must
        # be represented by the matching candidate's source_occurrence_ids.
        reverse_mismatch = conn.execute(
            """
            SELECT COUNT(*)
            FROM source_occurrences s
            LEFT JOIN candidate_memberships m
              ON m.candidate_work_id = s.candidate_work_id
             AND m.source_occurrence_id = s.source_occurrence_id
            WHERE s.candidate_work_id IS NOT NULL
              AND m.candidate_membership_id IS NULL
            """
        ).fetchone()[0]

        report["inputs"]["work_candidates"] = {
            "path": str(CANDIDATES_FILE),
            "sha256": candidates_digest.hexdigest(),
        }
        report["counts"] = {
            "source_occurrences_indexed": occurrence_count,
            "work_candidate_records": candidate_count,
            "candidate_membership_edges_generated": edge_count,
            "duplicate_source_occurrence_ids": duplicate_occurrence_count,
            "duplicate_candidate_work_ids": duplicate_candidate_count,
            "duplicate_candidate_edges": duplicate_edge_count,
            "missing_source_occurrences": missing_occurrence_count,
            "candidate_id_mismatches": candidate_mismatch_count,
            "reverse_membership_mismatches": reverse_mismatch,
            "malformed_candidate_records": malformed_candidate_count,
            "invalid_generated_records": invalid_output_record_count,
            "legacy_v1_normalization_profile_ids_not_copied": omitted_legacy_profile_count,
        }

        report["validation"] = {
            "schema_file": str(SCHEMA_FILE),
            "schema_title": schema.get("title"),
            "schema_version": schema.get("properties", {})
            .get("schema_version", {})
            .get("const"),
            "all_generated_records_pass_local_schema_checks": invalid_output_record_count == 0,
            "all_candidate_occurrence_references_resolve": missing_occurrence_count == 0,
            "candidate_and_occurrence_links_agree": candidate_mismatch_count == 0
            and reverse_mismatch == 0,
            "unique_ids_and_edges": duplicate_occurrence_count == 0
            and duplicate_candidate_count == 0
            and duplicate_edge_count == 0,
            "expected_edge_count_matches": edge_count == EXPECTED_EDGE_COUNT,
        }

        if edge_count != EXPECTED_EDGE_COUNT:
            error_count += 1
            if len(errors) < ERROR_LIMIT:
                errors.append(
                    f"候选成员关系总数为 {edge_count:,}，"
                    f"与 V0.2 基线预期 {EXPECTED_EDGE_COUNT:,} 不一致"
                )

        if reverse_mismatch:
            error_count += int(reverse_mismatch)
            if len(errors) < ERROR_LIMIT:
                errors.append(
                    f"有 {reverse_mismatch:,} 条 source_occurrences.candidate_work_id "
                    "关系未出现在 work_candidates.source_occurrence_ids 中"
                )

        if error_count > 0:
            report["status"] = "FAILED"
            report["total_error_count"] = error_count
            report["finished_at"] = utc_now()
            write_report(report)
            temp_output_path.unlink(missing_ok=True)
            print("[FAILED] CandidateMembership 迁移未发布。")
            print(f"[ERRORS] {error_count:,}")
            print(f"[REPORT] {REPORT_FILE}")
            print("V1.0 未被修改；请先检查报告中的 errors。")
            return 1

        # Safe publish: default is dry-run. --apply is required to write the V1.1 JSONL.
        generated_sha = sha256_file(temp_output_path)
        if OUTPUT_FILE.exists():
            existing_sha = sha256_file(OUTPUT_FILE)
            if existing_sha == generated_sha:
                temp_output_path.unlink(missing_ok=True)
                report["status"] = "ALREADY_CURRENT"
                report["output"] = {
                    "path": str(OUTPUT_FILE),
                    "sha256": existing_sha,
                    "bytes": OUTPUT_FILE.stat().st_size,
                    "action": "existing output is byte-identical; no overwrite performed",
                }
            else:
                report["status"] = "FAILED"
                errors.append(
                    "目标文件已存在且内容不同。为防止覆盖既有 V1.1 数据，程序已停止："
                    + str(OUTPUT_FILE)
                )
                report["total_error_count"] = 1
                report["finished_at"] = utc_now()
                write_report(report)
                temp_output_path.unlink(missing_ok=True)
                print("[ERROR] 目标文件已存在且内容不同，未覆盖。", file=sys.stderr)
                print(f"[REPORT] {REPORT_FILE}")
                return 2
        elif apply_changes:
            os.replace(temp_output_path, OUTPUT_FILE)
            report["status"] = "SUCCESS"
            report["output"] = {
                "path": str(OUTPUT_FILE),
                "sha256": generated_sha,
                "bytes": OUTPUT_FILE.stat().st_size,
                "action": "new file atomically published",
            }
        else:
            temp_output_path.unlink(missing_ok=True)
            report["status"] = "DRY_RUN_SUCCESS"
            report["output"] = {
                "planned_path": str(OUTPUT_FILE),
                "sha256_if_published": generated_sha,
                "bytes_if_published": None,
                "action": "dry-run only; no V1.1 JSONL was published",
            }

        report["total_error_count"] = 0
        report["finished_at"] = utc_now()
        write_report(report)

        print("")
        print("============================================================")
        print("TangPoetry-RAG V1.1 CandidateMembership migration")
        print("============================================================")
        print(f"Mode                           : {report['mode']}")
        print(f"Status                         : {report['status']}")
        print(f"Source occurrences indexed    : {occurrence_count:,}")
        print(f"WorkCandidate records         : {candidate_count:,}")
        print(f"CandidateMembership generated : {edge_count:,}")
        print(f"Expected baseline edges       : {EXPECTED_EDGE_COUNT:,}")
        print(f"Output                        : {OUTPUT_FILE}")
        print(f"Report                        : {REPORT_FILE}")
        if not apply_changes and report["status"] == "DRY_RUN_SUCCESS":
            print("No V1.1 output file was published. Add --apply only after review.")
        print("V1.0                           : READ-ONLY / NOT MODIFIED")
        print("============================================================")
        return 0

    except Exception as exc:
        report["status"] = "FAILED"
        error_count += 1
        if len(errors) < ERROR_LIMIT:
            errors.append(f"运行异常：{type(exc).__name__}: {exc}")
        report["total_error_count"] = error_count
        report["finished_at"] = utc_now()
        write_report(report)
        print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"[REPORT] {REPORT_FILE}")
        return 2

    finally:
        try:
            if "conn" in locals():
                conn.close()
        except Exception:
            pass
        if temp_output_path is not None:
            temp_output_path.unlink(missing_ok=True)
        if temp_db_path is not None:
            try:
                os.remove(temp_db_path)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
