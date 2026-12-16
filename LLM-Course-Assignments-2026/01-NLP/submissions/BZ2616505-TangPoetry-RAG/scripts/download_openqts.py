#!/usr/bin/env python3
r"""Download and verify OpenQTS from Zenodo, and preserve its record metadata.

Run from the repository root:
    python scripts\download_openqts.py

If the archive already exists and its checksum is valid, it is not downloaded
again; the Zenodo metadata sidecar is still refreshed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

RECORD_ID = "21333337"
RECORD_API = f"https://zenodo.org/api/records/{RECORD_ID}"
TARGET_NAME = "OpenQTS.zip"
# Fallback is used only if Zenodo does not return a checksum.
# This MD5 was confirmed from the user's successful first download.
FALLBACK_MD5 = "1e2ea2223f0ee69d96a2b43c9cc8d36b"
USER_AGENT = "TangPoetry-RAG-course-project/0.3"


def fetch_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def checksum_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def license_label(value):
    if isinstance(value, dict):
        return value.get("id") or value.get("title") or json.dumps(value, ensure_ascii=False)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify OpenQTS from Zenodo.")
    parser.add_argument(
        "--output-dir",
        default="data/raw/OpenQTS",
        help="Directory for the downloaded archive (default: data/raw/OpenQTS).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even if a verified archive already exists.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / TARGET_NAME
    metadata_path = output_dir / "zenodo_record_metadata.json"

    print(f"Reading Zenodo record: {RECORD_API}")
    try:
        record = fetch_json(RECORD_API)
    except Exception as exc:
        print(f"ERROR: Cannot read Zenodo record: {exc}", file=sys.stderr)
        print("You can also inspect the record manually at:")
        print(f"https://zenodo.org/records/{RECORD_ID}")
        return 1

    record_metadata = record.get("metadata", {})
    files = record.get("files", [])
    if isinstance(files, dict):
        files = files.get("entries", [])

    entry = next(
        (item for item in files if item.get("key", "").lower() == TARGET_NAME.lower()),
        None,
    )
    if entry is None:
        print(f"ERROR: {TARGET_NAME} was not found in the Zenodo record.", file=sys.stderr)
        print("Files reported by Zenodo:")
        for item in files:
            print(f"  - {item.get('key')}")
        return 1

    links = entry.get("links", {})
    download_url = links.get("download") or links.get("content") or links.get("self")
    if not download_url:
        print("ERROR: Zenodo did not provide a download URL.", file=sys.stderr)
        return 1

    checksum_value = entry.get("checksum", "")
    if ":" in checksum_value:
        algorithm, expected_digest = checksum_value.split(":", 1)
    else:
        algorithm, expected_digest = "md5", checksum_value

    if not expected_digest:
        algorithm, expected_digest = "md5", FALLBACK_MD5

    already_verified = False
    bytes_written = 0
    actual_digest = ""

    if archive_path.exists() and not args.force:
        actual_digest = checksum_file(archive_path, algorithm)
        if actual_digest.lower() == expected_digest.lower():
            already_verified = True
            bytes_written = archive_path.stat().st_size
            print(f"Existing archive is already verified; no download needed: {archive_path}")
        else:
            print("Existing archive checksum does not match; downloading a fresh copy.")

    if not already_verified:
        temporary_path = archive_path.with_suffix(archive_path.suffix + ".part")
        print(f"Downloading {TARGET_NAME} to {archive_path}")
        digest = hashlib.new(algorithm)
        try:
            request = Request(download_url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=120) as response, temporary_path.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    bytes_written += len(block)
            actual_digest = digest.hexdigest()
            if expected_digest and actual_digest.lower() != expected_digest.lower():
                temporary_path.unlink(missing_ok=True)
                print(
                    f"ERROR: Checksum mismatch. Expected {expected_digest}, got {actual_digest}",
                    file=sys.stderr,
                )
                return 1
            expected_size = entry.get("size")
            if expected_size is not None and bytes_written != int(expected_size):
                temporary_path.unlink(missing_ok=True)
                print(
                    f"ERROR: File size mismatch. Expected {expected_size}, got {bytes_written}",
                    file=sys.stderr,
                )
                return 1
            temporary_path.replace(archive_path)
        except Exception as exc:
            temporary_path.unlink(missing_ok=True)
            print(f"ERROR: Download failed: {exc}", file=sys.stderr)
            return 1

    license_metadata = record_metadata.get("license")
    metadata = {
        "record_id": RECORD_ID,
        "doi": record.get("doi"),
        "conceptdoi": record.get("conceptdoi"),
        "record_version": record.get("versions", {}).get("index"),
        "record_title": record_metadata.get("title"),
        "record_publication_date": record_metadata.get("publication_date"),
        "access_right": record_metadata.get("access_right"),
        "license": license_metadata,
        "license_label": license_label(license_metadata),
        "rights": record_metadata.get("rights"),
        "file_name": TARGET_NAME,
        "file_size_bytes": bytes_written,
        "zenodo_expected_size_bytes": entry.get("size"),
        "checksum_algorithm": algorithm,
        "checksum": actual_digest,
        "zenodo_checksum": checksum_value,
        "downloaded_file": str(archive_path).replace("\\", "/"),
        "record_api_url": RECORD_API,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("OpenQTS archive is available and checksum verified.")
    print(f"Archive: {archive_path}")
    print(f"Size: {bytes_written:,} bytes")
    print(f"{algorithm.upper()}: {actual_digest}")
    print(f"DOI: {metadata.get('doi')}")
    print(f"Access right: {metadata.get('access_right')}")
    print(f"Zenodo metadata license: {metadata.get('license_label')}")
    if metadata.get("license_label") is None:
        print("WARNING: License field was not exposed in the API response; verify the Zenodo landing page manually.")
    print(f"Local record metadata: {metadata_path}")
    print("Next: run python scripts/inspect_openqts_archive.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
