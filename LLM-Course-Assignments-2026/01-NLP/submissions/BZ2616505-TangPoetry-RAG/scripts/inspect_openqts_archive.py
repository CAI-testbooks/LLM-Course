#!/usr/bin/env python3
"""Inspect the OpenQTS ZIP archive without modifying the source archive.

Run from the repository root:
    python scripts/inspect_openqts_archive.py
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

DEFAULT_ARCHIVE = Path("data/raw/OpenQTS/OpenQTS.zip")
OUTPUT_PATH = Path("data/processed/openqts_archive_inventory.json")


def summarize_json(value: Any) -> tuple[int | None, list[str], Any]:
    if isinstance(value, list):
        sample = value[0] if value else None
        return len(value), list(sample.keys()) if isinstance(sample, dict) else [], sample
    if isinstance(value, dict):
        for key in ("poems", "records", "data", "items"):
            candidate = value.get(key)
            if isinstance(candidate, list):
                sample = candidate[0] if candidate else None
                return len(candidate), list(sample.keys()) if isinstance(sample, dict) else [], sample
        return len(value), list(value.keys())[:30], next(iter(value.values()), None)
    return None, [], None


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the OpenQTS archive.")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE), help="Path to OpenQTS.zip.")
    parser.add_argument("--sample", type=int, default=1, help="Number of sample records to display.")
    args = parser.parse_args()

    archive_path = Path(args.archive)
    if not archive_path.exists():
        print(f"ERROR: Archive not found: {archive_path}", file=sys.stderr)
        print("First run: python scripts/download_openqts.py")
        return 1

    try:
        with zipfile.ZipFile(archive_path) as archive:
            entries = [
                info for info in archive.infolist()
                if not info.is_dir() and not info.filename.startswith("__MACOSX/")
            ]
            json_entries = [
                info for info in entries
                if info.filename.lower().endswith(".json")
            ]

            print(f"Archive: {archive_path}")
            print(f"Files: {len(entries)}")
            print(f"JSON files: {len(json_entries)}")
            print("\nArchive file inventory:")
            for info in entries[:80]:
                print(f"  {info.file_size:>12,} bytes  {info.filename}")
            if len(entries) > 80:
                print(f"  ... {len(entries) - 80} more files")

            preferred = [
                info for info in json_entries
                if Path(info.filename).name.lower() in {"all_poems.json", "poems.json"}
            ]
            volume_files = [
                info for info in json_entries
                if "volume_" in Path(info.filename).name.lower()
            ]
            candidates = preferred or volume_files or [
                info for info in json_entries
                if "author" not in Path(info.filename).name.lower()
            ]

            record_count = None
            record_keys: list[str] = []
            samples: list[Any] = []
            inspected_file = None

            if candidates:
                selected = candidates[0]
                inspected_file = selected.filename
                with archive.open(selected) as stream:
                    value = json.load(stream)
                record_count, record_keys, first_sample = summarize_json(value)
                if isinstance(value, list):
                    samples = value[: max(args.sample, 1)]
                elif isinstance(value, dict):
                    for key in ("poems", "records", "data", "items"):
                        if isinstance(value.get(key), list):
                            samples = value[key][: max(args.sample, 1)]
                            break
                    if not samples and first_sample is not None:
                        samples = [first_sample]

            inventory = {
                "archive_path": str(archive_path).replace("\\", "/"),
                "archive_file_count": len(entries),
                "json_file_count": len(json_entries),
                "files": [
                    {"path": info.filename, "size_bytes": info.file_size}
                    for info in entries
                ],
                "inspected_json_file": inspected_file,
                "inspected_record_count": record_count,
                "sample_record_keys": record_keys,
                "sample_records": samples,
            }

            OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            OUTPUT_PATH.write_text(
                json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            print("\nSelected JSON file:", inspected_file or "not found")
            print("Record count in selected JSON:", record_count)
            print("Sample record fields:", ", ".join(record_keys) or "(not identified)")
            for index, sample in enumerate(samples, start=1):
                print(f"\nSample record {index}:")
                print(json.dumps(sample, ensure_ascii=False, indent=2)[:5000])
            print(f"\nInventory report saved to: {OUTPUT_PATH}")
            print("This is an archive inspection only; no source data was modified or extracted.")
            return 0
    except zipfile.BadZipFile:
        print("ERROR: The downloaded file is not a valid ZIP archive.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: Inspection failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
