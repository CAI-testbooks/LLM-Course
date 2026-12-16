#!/usr/bin/env python3
"""Validate V1.0 JSONL files against the repository JSON Schemas."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from v1_schema import SCHEMA_FILES, load_validators, validate_jsonl_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate V1.0 JSONL files against all registered JSON Schemas."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data/processed/v1",
        help="Directory containing V1.0 JSONL entity files.",
    )
    parser.add_argument(
        "--schemas-dir",
        type=Path,
        default=REPO_ROOT / "schemas",
        help="Directory containing V1.0 JSON Schema files.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Validation report path (default: <data-dir>/schema_validation_report.json).",
    )
    parser.add_argument("--max-errors", type=int, default=100)
    parser.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="Return failure if one or more entity JSONL files are absent.",
    )
    args = parser.parse_args()

    if args.max_errors < 1:
        parser.error("--max-errors must be at least 1")

    try:
        validators = load_validators(args.schemas_dir)
    except Exception as exc:
        print(f"ERROR: could not load schemas: {exc}", file=sys.stderr)
        return 2

    files = {}
    present_count = 0
    invalid_count = 0
    total_records = 0
    for entity_name, schema_filename in SCHEMA_FILES.items():
        jsonl_path = args.data_dir / f"{entity_name}.jsonl"
        if not jsonl_path.is_file():
            files[entity_name] = {
                "path": str(jsonl_path),
                "status": "not_present",
                "records": 0,
                "valid_records": 0,
                "invalid_records": 0,
                "errors": [],
            }
            continue

        present_count += 1
        summary = validate_jsonl_file(
            jsonl_path, validators[entity_name], max_errors=args.max_errors
        )
        files[entity_name] = summary
        total_records += summary["records"]
        invalid_count += summary["invalid_records"]

    report = {
        "schema_version": "1.0.0",
        "validated_at": utc_now(),
        "schemas_dir": str(args.schemas_dir),
        "data_dir": str(args.data_dir),
        "schemas_checked": len(validators),
        "entity_files_present": present_count,
        "entity_files_expected": len(SCHEMA_FILES),
        "total_records": total_records,
        "invalid_records": invalid_count,
        "files": files,
    }

    report_path = args.report or (args.data_dir / "schema_validation_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"JSON Schemas checked: {len(validators)}")
    print(f"Entity JSONL files present: {present_count}/{len(SCHEMA_FILES)}")
    print(f"Records checked: {total_records:,}")
    print(f"Invalid records: {invalid_count:,}")
    for entity_name, summary in files.items():
        if summary["status"] == "not_present":
            print(f"- {entity_name}: not present (not generated in this stage)")
        else:
            print(
                f"- {entity_name}: {summary['valid_records']:,}/"
                f"{summary['records']:,} valid"
            )
    print(f"Report: {report_path}")

    if present_count == 0:
        return 2
    if invalid_count:
        return 1
    if args.fail_on_missing and present_count != len(SCHEMA_FILES):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
