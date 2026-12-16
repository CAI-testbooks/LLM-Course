#!/usr/bin/env python3
"""Import OpenQTS, chinese-poetry B1 and B2 into the V1.0 source-preserving model.

The importer never edits source files. It writes local JSONL outputs only.
Python 3.10+; install requirements.txt before running.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from scripts.v1_schema import load_validators, validate_jsonl_file, validate_object
except ModuleNotFoundError:
    from v1_schema import load_validators, validate_jsonl_file, validate_object

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OPENQTS_ARCHIVE = REPO_ROOT / "data/raw/OpenQTS/OpenQTS.zip"
DEFAULT_OPENQTS_METADATA = REPO_ROOT / "data/raw/OpenQTS/zenodo_record_metadata.json"
DEFAULT_B1_DIR = REPO_ROOT / "data/raw/chinese-poetry/全唐诗"
DEFAULT_B2_DIR = REPO_ROOT / "data/raw/chinese-poetry/御定全唐詩/json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data/processed/v1"

OPENQTS_MEMBER = "output/all_poems.json"
OPENQTS_DOI = "10.5281/zenodo.21333337"
B1_REPOSITORY_URL = "https://github.com/chinese-poetry/chinese-poetry"
B2_REPOSITORY_URL = "https://github.com/chinese-poetry/chinese-poetry"
JIANGXING_PREFIX = "江行無題一百首"
NORMALIZATION_PROFILE_ID = "match_nfkc_remove_whitespace_punctuation_v1"
NORMALIZATION_PROFILE = {
    "unicode_normalization": "NFKC",
    "whitespace_policy": "remove_all",
    "punctuation_policy": "remove_all",
    "script_conversion": "none",
    "variant_character_policy": "preserve",
    "algorithm_id": "unicode_nfkc_strip_whitespace_punctuation",
    "algorithm_version": "1.0.0",
    "transformation_steps": [
        "Apply Unicode NFKC normalization.",
        "Remove all Unicode whitespace characters.",
        "Remove characters whose Unicode category begins with P.",
        "Do not perform traditional/simplified conversion.",
        "Do not perform fuzzy matching, character substitution or textual emendation.",
    ],
}
SCHEMA_TO_FILE = {
    "source_datasets": "source_datasets.jsonl",
    "source_records": "source_records.jsonl",
    "source_occurrences": "source_occurrences.jsonl",
    "text_versions": "text_versions.jsonl",
    "work_candidates": "work_candidates.jsonl",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def canonical_payload_hash(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(encoded)


def normalize_match_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value or ""))
    return "".join(
        char for char in value
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def text_segments(value: Any) -> list[str]:
    if isinstance(value, list):
        return [
            item if isinstance(item, str)
            else "" if item is None
            else json.dumps(item, ensure_ascii=False, sort_keys=True)
            for item in value
        ]
    if isinstance(value, str):
        return [value] if value else []
    return []


def scalar_as_recorded(value: Any) -> str | int | None:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (str, int)):
        return value if not isinstance(value, str) or value.strip() else None
    return None


def nonempty_string(value: Any) -> str | None:
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def author_values(record: dict[str, Any]) -> tuple[str | None, Any, dict[str, Any] | None]:
    value = record.get("author")
    if isinstance(value, dict):
        recorded = nonempty_string(value.get("recorded"))
        return recorded, value, value
    if isinstance(value, str):
        return nonempty_string(value), value, None
    return None, value, None


def parse_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        if value is None or str(value).strip() == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def chinese_number(value: str) -> int | None:
    digits = {
        "零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3,
        "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    }
    units = {"十": 10, "百": 100}
    value = str(value or "").strip()
    if not value:
        return None
    if value == "一百":
        return 100
    total = 0
    current = 0
    for char in value:
        if char in digits:
            current = digits[char]
        elif char in units:
            unit = units[char]
            if current == 0:
                current = 1
            total += current * unit
            current = 0
        else:
            return None
    return total + current


def jiangxing_sequence(title: Any) -> int | None:
    title = str(title or "").strip()
    if not title.startswith(JIANGXING_PREFIX):
        return None
    return chinese_number(title[len(JIANGXING_PREFIX):].strip())


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def json_pointer_token(value: str) -> str:
    return str(value).replace("~", "~0").replace("/", "~1")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def extract_record_items(value: Any) -> tuple[list[tuple[int, dict[str, Any], str | None]], int]:
    if isinstance(value, list):
        rows = []
        skipped = 0
        for index, item in enumerate(value):
            if isinstance(item, dict):
                rows.append((index, item, None))
            else:
                skipped += 1
        return rows, skipped

    if isinstance(value, dict):
        for key in ("poems", "records", "data", "items"):
            candidate = value.get(key)
            if isinstance(candidate, list):
                return extract_record_items(candidate)
        if value and all(isinstance(item, dict) for item in value.values()):
            rows = []
            for index, (key, item) in enumerate(value.items()):
                rows.append((index, item, str(key)))
            return rows, 0

    raise ValueError("Could not identify a list or mapping of source records.")


def source_json_files(root: Path, source_kind: str) -> list[Path]:
    if source_kind == "b1":
        return sorted(root.rglob("poet.tang.*.json"))
    if source_kind == "b2":
        return sorted(path for path in root.rglob("*.json") if path.stem.isdigit())
    raise ValueError(f"Unsupported chinese-poetry source kind: {source_kind}")


def directory_snapshot(root: Path, source_kind: str) -> dict[str, Any]:
    files = source_json_files(root, source_kind)
    if not files:
        raise FileNotFoundError(f"No JSON files found under {root}")
    aggregate = hashlib.sha256()
    total_size = 0
    for path in files:
        rel = path.relative_to(root).as_posix()
        file_hash = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                file_hash.update(block)
        total_size += size
        aggregate.update(rel.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(file_hash.hexdigest().encode("ascii"))
        aggregate.update(b"\n")

    digest = aggregate.hexdigest()
    commit = git_commit_for(root)
    release_id = f"git:{commit}:snapshot-sha256:{digest}" if commit else f"snapshot-sha256:{digest}"
    return {
        "files": files,
        "file_count": len(files),
        "size_bytes": total_size,
        "sha256": digest,
        "repository_commit": commit,
        "release_id": release_id,
    }


def git_commit_for(path: Path) -> str | None:
    for candidate in (path, path.parent):
        try:
            result = subprocess.run(
                ["git", "-C", str(candidate), "rev-parse", "HEAD"],
                check=False, capture_output=True, text=True, timeout=8,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        value = result.stdout.strip()
        if result.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{40}", value):
            return value.lower()
    return None


def metadata_license(metadata: dict[str, Any]) -> dict[str, Any]:
    nested = metadata.get("metadata")
    candidates = [
        metadata.get("license"),
        nested.get("license") if isinstance(nested, dict) else None,
    ]
    license_value = next((item for item in candidates if item), None)
    identifier = None
    name = None
    if isinstance(license_value, dict):
        identifier = (
            license_value.get("id")
            or license_value.get("identifier")
            or license_value.get("spdx_id")
        )
        name = license_value.get("title") or license_value.get("name")
    elif isinstance(license_value, str):
        identifier = license_value
        name = license_value

    if identifier:
        status = "declared"
        scope = "dataset_content"
        notes = [
            "License is copied from the locally saved Zenodo metadata sidecar.",
            "The declared license is recorded as source metadata; this importer does not perform a legal rights review.",
        ]
    else:
        status = "unverified"
        scope = "unknown"
        notes = [
            "No machine-readable license identifier was found in the local metadata sidecar.",
            "Do not infer a license from repository code licensing.",
        ]

    return {
        "identifier": str(identifier) if identifier else None,
        "name": str(name) if name else None,
        "status": status,
        "scope": scope,
        "evidence_url": "https://zenodo.org/records/21333337" if identifier else None,
        "notes": notes,
    }


def make_dataset_object(
    dataset_id: str,
    dataset_name: str,
    role: str,
    release_id: str,
    retrieved_at: str,
    filename: str,
    size_bytes: int,
    checksum: str,
    download_url: str,
    license_obj: dict[str, Any],
    repository_commit: str | None = None,
    doi: str | None = None,
    source_description: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "source_dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "source_role": role,
        "repository_url": download_url,
        "landing_page_url": download_url,
        "doi": doi,
        "source_release_id": release_id,
        "release_date": None,
        "retrieved_at": retrieved_at,
        "source_archive": {
            "filename": filename,
            "size_bytes": size_bytes,
            "checksum_algorithm": "sha256",
            "checksum": checksum,
            "sha256": checksum,
            "repository_commit": repository_commit,
            "download_url": download_url,
        },
        "license": license_obj,
        "source_description": source_description,
        "ingestion_status": "downloaded",
        "notes": [
            "A local SHA-256 fingerprint was calculated by this importer.",
            "The calculated fingerprint is not represented as a publisher-checksum verification unless separately compared with an authoritative published checksum.",
            "A directory snapshot checksum is calculated from sorted relative source JSON paths and their SHA-256 hashes.",
        ],
    }


def openqts_dataset_info(
    archive_path: Path, metadata_path: Path, retrieved_at: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not archive_path.is_file():
        raise FileNotFoundError(f"OpenQTS archive not found: {archive_path}")
    archive_hash = hashlib.sha256()
    size_bytes = 0
    with archive_path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            size_bytes += len(block)
            archive_hash.update(block)
    digest = archive_hash.hexdigest()

    metadata: dict[str, Any] = {}
    if metadata_path.is_file():
        metadata = load_json(metadata_path)
        if not isinstance(metadata, dict):
            metadata = {}

    record_version = (
        metadata.get("record_version")
        or metadata.get("version")
        or metadata.get("version_index")
        or "unknown"
    )
    doi = metadata.get("doi") or OPENQTS_DOI
    release_id = f"zenodo:{doi}:record-version:{record_version}:sha256:{digest}"
    dataset = make_dataset_object(
        dataset_id="openqts",
        dataset_name="OpenQTS",
        role="primary_text_source",
        release_id=release_id,
        retrieved_at=retrieved_at,
        filename=archive_path.name,
        size_bytes=size_bytes,
        checksum=digest,
        download_url="https://zenodo.org/records/21333337",
        license_obj=metadata_license(metadata),
        doi=doi,
        source_description="OpenQTS Tang poetry dataset; source records and field-level author metadata are preserved without adjudicating attribution.",
    )
    return dataset, metadata


def chinese_poetry_dataset_info(
    dataset_id: str,
    dataset_name: str,
    root: Path,
    retrieved_at: str,
    source_kind: str,
    role: str = "cross_reference_source",
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {root}")
    snapshot = directory_snapshot(root, source_kind)
    license_obj = {
        "identifier": None,
        "name": None,
        "status": "unknown",
        "scope": "unknown",
        "evidence_url": None,
        "notes": [
            "The chinese-poetry repository contains a repository-level MIT license.",
            "This importer does not assume that the repository code license covers all underlying poem texts or upstream content.",
        ],
    }
    dataset = make_dataset_object(
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        role=role,
        release_id=snapshot["release_id"],
        retrieved_at=retrieved_at,
        filename=f"{root.name}/ (local JSON directory snapshot)",
        size_bytes=snapshot["size_bytes"],
        checksum=snapshot["sha256"],
        download_url=B1_REPOSITORY_URL,
        license_obj=license_obj,
        repository_commit=snapshot["repository_commit"],
        source_description="Local JSON snapshot from the chinese-poetry repository; underlying poem-text rights are not inferred from the repository code license.",
    )
    return dataset, snapshot


def source_partition_id(dataset_id: str, release_id: str, file_path: str) -> str:
    return f"{dataset_id}@{release_id}:{file_path}"


def source_record_id(
    dataset_id: str,
    release_id: str,
    file_path: str,
    native_id: str | None,
    record_index: int,
) -> str:
    identity = native_id if native_id else "no-native-id"
    return f"{dataset_id}@{release_id}:{file_path}#{identity}@index:{record_index}"


def collect_variant_fields(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in record.items()
        if "variant" in key.lower() or "異文" in key or "异文" in key
    }


def make_source_record(
    dataset_id: str,
    release_id: str,
    file_path: str,
    record_index: int,
    json_pointer: str,
    record: dict[str, Any],
    source_kind: str,
    file_volume_number: int | None,
) -> tuple[dict[str, Any], str, list[str], list[str], str | None]:
    if source_kind == "openqts":
        native_value = record.get("uid")
        content_field = "poem"
        segments = text_segments(record.get("poem"))
        segment_semantics = "line"
        sequence_value = None
    elif source_kind == "b1":
        native_value = record.get("id")
        content_field = "paragraphs"
        segments = text_segments(record.get("paragraphs"))
        segment_semantics = "paragraph"
        sequence_value = None
    else:
        native_value = record.get("id") or record.get("uid")
        content_field = "paragraphs"
        segments = text_segments(record.get("paragraphs"))
        segment_semantics = "paragraph"
        sequence_value = scalar_as_recorded(record.get("no#"))

    native_id = nonempty_string(native_value)
    record_id = source_record_id(
        dataset_id, release_id, file_path, native_id, record_index
    )
    partition_id = source_partition_id(dataset_id, release_id, file_path)
    author_name, author_value, author_metadata = author_values(record)
    if author_value is not None and not isinstance(author_value, (str, dict)):
        author_value = str(author_value)
    title = nonempty_string(record.get("title"))
    volume = scalar_as_recorded(record.get("volume"))
    quality_flags = ["CANONICAL_JSON_PAYLOAD_HASH"]
    if not title:
        quality_flags.append("MISSING_TITLE")
    if not author_name:
        quality_flags.append("MISSING_AUTHOR")
    if not any(segment.strip() for segment in segments):
        quality_flags.append("EMPTY_TEXT")
    if not native_id:
        quality_flags.append("NO_NATIVE_RECORD_ID")

    preface = record.get("preface")
    preface_value = preface if isinstance(preface, str) else None
    source_record = {
        "schema_version": "1.0.0",
        "source_record_id": record_id,
        "source_dataset_id": dataset_id,
        "source_release_id": release_id,
        "source_locator": {
            "source_file_path": file_path,
            "record_index_zero_based": record_index,
            "json_pointer": json_pointer,
            "source_native_id": native_id,
            "volume_file_number": file_volume_number,
            "volume_label": str(volume) if volume is not None else None,
        },
        "source_payload": record,
        "extracted_fields": {
            "title_as_recorded": title,
            "author_name_as_recorded": author_name,
            "author_value_as_recorded": author_value,
            "author_metadata_as_recorded": author_metadata,
            "volume_as_recorded": volume,
            "sequence_as_recorded": sequence_value,
            "content_field_name": content_field,
            "text_segments_as_recorded": segments,
            "segment_semantics": segment_semantics,
            "preface_as_recorded": preface_value,
            "notes_as_recorded": record.get("notes"),
            "variant_fields_as_recorded": collect_variant_fields(record),
        },
        "raw_record_sha256": canonical_payload_hash(record),
        "ingested_at": utc_now(),
        "quality_flags": quality_flags,
        "integrity_status": "intact",
    }
    return source_record, partition_id, segments, quality_flags, native_id


def make_occurrence_and_versions(
    source_record: dict[str, Any],
    segments: list[str],
    title: str | None,
    author_name: str | None,
    author_metadata: dict[str, Any] | None,
    source_volume: str | int | None,
    json_pointer: str,
    fragment_index: int | None,
    fragment_field_name: str,
    sequence_label: str | None,
    occurrence_kind: str,
    segmentation_status: str,
    part_index: int | None,
    total_parts: int | None,
    created_at: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    record_id = source_record["source_record_id"]
    occurrence_id = (
        f"{record_id}::self" if fragment_index is None
        else f"{record_id}::paragraph:{fragment_index:04d}"
    )
    raw_text = "\n".join(segments)
    normalized_text = normalize_match_text(raw_text)
    raw_hash = sha256_text(raw_text)
    normalized_hash = sha256_text(normalized_text)
    raw_version_id = f"TV-{sha256_text(occurrence_id + '|source|' + raw_hash)[:32].upper()}"
    normalized_version_id = (
        f"TV-{sha256_text(occurrence_id + '|' + NORMALIZATION_PROFILE_ID + '|' + normalized_hash)[:32].upper()}"
    )

    occurrence_flags = []
    if not title:
        occurrence_flags.append("MISSING_TITLE")
    if not author_name:
        occurrence_flags.append("MISSING_AUTHOR")
    if not raw_text.strip():
        occurrence_flags.append("EMPTY_TEXT")
    if segmentation_status == "rule_extracted":
        occurrence_flags.append("SEGMENT_EXTRACTED_BY_EXPLICIT_JIANGXING_RULE")

    occurrence = {
        "schema_version": "1.0.0",
        "source_occurrence_id": occurrence_id,
        "source_record_id": record_id,
        "occurrence_kind": occurrence_kind,
        "segmentation_status": segmentation_status,
        "occurrence_locator": {
            "json_pointer": json_pointer,
            "fragment_index_zero_based": fragment_index,
            "fragment_field_name": fragment_field_name,
            "source_sequence_label": sequence_label,
            "source_title_as_recorded": title,
            "source_volume_as_recorded": source_volume,
        },
        "title_as_recorded": title,
        "author_name_as_recorded": author_name,
        "author_metadata_as_recorded": author_metadata,
        "part_index": part_index,
        "total_parts": total_parts,
        "text_version_ids": [raw_version_id, normalized_version_id],
        "candidate_work_id": None,
        "quality_flags": occurrence_flags,
        "created_at": created_at,
    }

    raw_version = {
        "schema_version": "1.0.0",
        "text_version_id": raw_version_id,
        "source_occurrence_id": occurrence_id,
        "version_kind": "source_verbatim",
        "text_content": raw_text,
        "text_segments": segments,
        "text_sha256": raw_hash,
        "is_source_verbatim": True,
        "parent_text_version_id": None,
        "normalization_profile_id": None,
        "normalization_profile": None,
        "created_by": "scripts/import_sources_v1.py",
        "created_at": created_at,
        "transformation_notes": [
            "Text segments are copied from the source record without textual emendation.",
            "Segments are joined with a newline in text_content; the original source_payload and text_segments remain available.",
        ],
    }
    normalized_version = {
        "schema_version": "1.0.0",
        "text_version_id": normalized_version_id,
        "source_occurrence_id": occurrence_id,
        "version_kind": "match_normalized",
        "text_content": normalized_text,
        "text_segments": [normalized_text] if normalized_text else [],
        "text_sha256": normalized_hash,
        "is_source_verbatim": False,
        "parent_text_version_id": raw_version_id,
        "normalization_profile_id": NORMALIZATION_PROFILE_ID,
        "normalization_profile": NORMALIZATION_PROFILE,
        "created_by": "scripts/import_sources_v1.py",
        "created_at": created_at,
        "transformation_notes": [
            "Derived exclusively for exact candidate matching.",
            "Never use this normalized representation as the displayed or quoted source text.",
        ],
    }

    occurrence_info = {
        "source_occurrence_id": occurrence_id,
        "source_record_id": record_id,
        "source_dataset_id": source_record["source_dataset_id"],
        "source_partition_id": source_record["_source_partition_id"],
        "author_name_as_recorded": author_name,
        "title_as_recorded": title,
        "source_sequence_label": sequence_label,
        "raw_text_sha256": raw_hash,
    }
    return occurrence, [raw_version, normalized_version], occurrence_info


def add_record_and_occurrences(
    record: dict[str, Any],
    dataset_id: str,
    release_id: str,
    file_path: str,
    record_index: int,
    source_kind: str,
    file_volume_number: int | None,
    record_stream: Any,
    occurrence_stream: Any,
    text_version_stream: Any,
    validators: dict[str, Any],
    candidate_groups: dict[str, list[dict[str, Any]]],
    counters: Counter,
    created_at: str,
    forced_b2_group_split: bool = False,
) -> None:
    base_pointer = f"/{record_index}"
    source_record, partition_id, segments, record_flags, _ = make_source_record(
        dataset_id=dataset_id,
        release_id=release_id,
        file_path=file_path,
        record_index=record_index,
        json_pointer=base_pointer,
        record=record,
        source_kind=source_kind,
        file_volume_number=file_volume_number,
    )
    source_record["_source_partition_id"] = partition_id
    if forced_b2_group_split:
        source_record["extracted_fields"]["segment_semantics"] = "group_member"
    source_record_for_output = dict(source_record)
    source_record_for_output.pop("_source_partition_id", None)
    errors = validate_object(validators["source_records"], source_record_for_output)
    if errors:
        raise ValueError(
            f"SourceRecord {source_record['source_record_id']} failed schema validation: {errors[:5]}"
        )
    write_jsonl_line(record_stream, source_record_for_output)
    counters[f"{dataset_id}_source_records"] += 1
    counters["source_records"] += 1
    if "MISSING_TITLE" in record_flags:
        counters["records_missing_title"] += 1
    if "MISSING_AUTHOR" in record_flags:
        counters["records_missing_author"] += 1
    if "EMPTY_TEXT" in record_flags:
        counters["records_empty_text"] += 1

    author_name, _, author_metadata = author_values(record)
    title = nonempty_string(record.get("title"))
    volume = scalar_as_recorded(record.get("volume"))
    occurrence_specs = []

    if forced_b2_group_split:
        paragraphs = text_segments(record.get("paragraphs"))
        for fragment_index, paragraph in enumerate(paragraphs):
            occurrence_specs.append({
                "segments": [paragraph],
                "json_pointer": f"/{record_index}/paragraphs/{fragment_index}",
                "fragment_index": fragment_index,
                "fragment_field_name": "paragraphs",
                "sequence_label": str(fragment_index + 1),
                "occurrence_kind": "poem_within_collection_record",
                "segmentation_status": "rule_extracted",
                "part_index": fragment_index + 1,
                "total_parts": len(paragraphs),
            })
    else:
        if source_kind == "openqts":
            fragment_field = "poem"
            sequence_label = nonempty_string(record.get("part_index"))
        elif source_kind == "b1":
            fragment_field = "paragraphs"
            sequence_number = jiangxing_sequence(title)
            sequence_label = str(sequence_number) if sequence_number is not None else None
        else:
            fragment_field = "paragraphs"
            sequence_label = nonempty_string(record.get("no#"))
        occurrence_specs.append({
            "segments": segments,
            "json_pointer": f"{base_pointer}/{fragment_field}",
            "fragment_index": None,
            "fragment_field_name": fragment_field,
            "sequence_label": sequence_label,
            "occurrence_kind": "whole_record_poem",
            "segmentation_status": "source_native_unit",
            "part_index": parse_int(record.get("part_index")),
            "total_parts": parse_int(record.get("total_parts")),
        })

    for spec in occurrence_specs:
        occurrence, versions, info = make_occurrence_and_versions(
            source_record=source_record,
            segments=spec["segments"],
            title=title,
            author_name=author_name,
            author_metadata=author_metadata,
            source_volume=volume,
            json_pointer=spec["json_pointer"],
            fragment_index=spec["fragment_index"],
            fragment_field_name=spec["fragment_field_name"],
            sequence_label=spec["sequence_label"],
            occurrence_kind=spec["occurrence_kind"],
            segmentation_status=spec["segmentation_status"],
            part_index=spec["part_index"],
            total_parts=spec["total_parts"],
            created_at=created_at,
        )
        errors = validate_object(validators["source_occurrences"], occurrence)
        if errors:
            raise ValueError(
                f"SourceOccurrence {occurrence['source_occurrence_id']} failed schema validation: {errors[:5]}"
            )
        for version in versions:
            errors = validate_object(validators["text_versions"], version)
            if errors:
                raise ValueError(
                    f"TextVersion {version['text_version_id']} failed schema validation: {errors[:5]}"
                )
            write_jsonl_line(text_version_stream, version)
            counters["text_versions"] += 1

        write_jsonl_line(occurrence_stream, occurrence)
        counters["source_occurrences"] += 1
        if "MISSING_TITLE" in occurrence["quality_flags"]:
            counters["occurrences_missing_title"] += 1
        if "MISSING_AUTHOR" in occurrence["quality_flags"]:
            counters["occurrences_missing_author"] += 1
        if "EMPTY_TEXT" in occurrence["quality_flags"]:
            counters["occurrences_empty_text"] += 1

        normalized_text = versions[1]["text_content"]
        if normalized_text:
            candidate_groups[normalized_text].append(info)


def write_jsonl_line(stream: Any, value: dict[str, Any]) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def make_candidate(
    normalized_text: str,
    members: list[dict[str, Any]],
    created_at: str,
) -> dict[str, Any]:
    occurrence_ids = sorted({item["source_occurrence_id"] for item in members})
    record_ids = sorted({item["source_record_id"] for item in members})
    dataset_ids = sorted({item["source_dataset_id"] for item in members})
    partition_ids = sorted({item["source_partition_id"] for item in members})
    authors = sorted({
        item["author_name_as_recorded"]
        for item in members if item["author_name_as_recorded"]
    })
    titles = sorted({
        item["title_as_recorded"]
        for item in members if item["title_as_recorded"]
    })
    sequence_labels = sorted({
        item["source_sequence_label"]
        for item in members if item["source_sequence_label"] is not None
    })
    raw_hashes = {item["raw_text_sha256"] for item in members}

    flags = []
    if len(authors) > 1:
        flags.append("AUTHOR_METADATA_CONFLICT")
    if len(sequence_labels) > 1:
        flags.append("CROSS_SEQUENCE_ALIGNMENT")
    if len(titles) > 1:
        flags.append("TITLE_VARIANT")
    if len(raw_hashes) > 1:
        flags.append("TEXT_VARIANT")
    if len(partition_ids) == 1:
        flags.append("SINGLE_SOURCE_ONLY")

    if len(authors) > 1 or len(sequence_labels) > 1:
        priority = "HIGH"
    elif len(partition_ids) == 1:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    normalized_hash = sha256_text(normalized_text)
    candidate_hash = sha256_text(
        NORMALIZATION_PROFILE_ID + "\0" + normalized_text
    ).upper()
    candidate_id = "WKC-" + candidate_hash
    return {
        "schema_version": "1.0.0",
        "candidate_work_id": candidate_id,
        "candidate_status": "unverified",
        "candidate_basis": (
            "exact_normalized_text_match"
            if len(partition_ids) > 1 else "single_source_only"
        ),
        "normalization_profile_id": NORMALIZATION_PROFILE_ID,
        "normalized_text_sha256": normalized_hash,
        "normalized_text": normalized_text,
        "source_occurrence_ids": occurrence_ids,
        "source_record_ids": record_ids,
        "source_dataset_ids": dataset_ids,
        "source_partition_ids": partition_ids,
        "author_names_as_recorded": authors,
        "title_variants_as_recorded": titles,
        "conflict_flags": flags,
        "historical_identity_confirmed": False,
        "resolved_work_id": None,
        "review": {
            "priority": priority,
            "status": "UNREVIEWED",
            "reviewer": None,
            "reviewed_at": None,
            "decision": None,
            "rationale": None,
            "evidence_ids": [],
        },
        "algorithm_id": "exact_normalized_text_candidate_cluster",
        "algorithm_version": "1.0.0",
        "created_at": created_at,
    }


def finalize_candidates(
    candidate_groups: dict[str, list[dict[str, Any]]],
    candidate_stream: Any,
    occurrence_path: Path,
    validators: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    occurrence_to_candidate: dict[str, str] = {}
    shared_count = 0
    single_partition_count = 0
    author_conflict_count = 0
    sequence_conflict_count = 0
    text_variant_count = 0
    pairwise_edges = 0
    priority_counts = Counter()

    for normalized_text in sorted(candidate_groups):
        members = candidate_groups[normalized_text]
        candidate = make_candidate(normalized_text, members, created_at)
        errors = validate_object(validators["work_candidates"], candidate)
        if errors:
            raise ValueError(
                f"WorkCandidate {candidate['candidate_work_id']} failed schema validation: {errors[:5]}"
            )
        write_jsonl_line(candidate_stream, candidate)
        for occurrence_id in candidate["source_occurrence_ids"]:
            occurrence_to_candidate[occurrence_id] = candidate["candidate_work_id"]

        partition_count = len(candidate["source_partition_ids"])
        if partition_count > 1:
            shared_count += 1
        else:
            single_partition_count += 1
        if "AUTHOR_METADATA_CONFLICT" in candidate["conflict_flags"]:
            author_conflict_count += 1
        if "CROSS_SEQUENCE_ALIGNMENT" in candidate["conflict_flags"]:
            sequence_conflict_count += 1
        if "TEXT_VARIANT" in candidate["conflict_flags"]:
            text_variant_count += 1
        partition_counts = Counter(item["source_partition_id"] for item in members)
        partition_sizes = [partition_counts[key] for key in sorted(partition_counts)]
        for left_index, left_size in enumerate(partition_sizes):
            for right_size in partition_sizes[left_index + 1:]:
                pairwise_edges += min(left_size, right_size)
        priority_counts[candidate["review"]["priority"]] += 1

    temporary_path = occurrence_path.with_suffix(occurrence_path.suffix + ".tmp")
    with occurrence_path.open("r", encoding="utf-8") as source, temporary_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as target:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            occurrence = json.loads(line)
            occurrence["candidate_work_id"] = occurrence_to_candidate.get(
                occurrence["source_occurrence_id"]
            )
            errors = validate_object(validators["source_occurrences"], occurrence)
            if errors:
                raise ValueError(
                    f"Updated SourceOccurrence at line {line_number} failed schema validation: {errors[:5]}"
                )
            write_jsonl_line(target, occurrence)
    temporary_path.replace(occurrence_path)

    return {
        "candidate_count": len(candidate_groups),
        "shared_across_partitions": shared_count,
        "single_partition": single_partition_count,
        "author_conflict_candidates": author_conflict_count,
        "cross_sequence_candidates": sequence_conflict_count,
        "text_variant_candidates": text_variant_count,
        "pairwise_exact_match_edges": pairwise_edges,
        "review_priority_counts": dict(priority_counts),
        "occurrences_linked_to_candidates": len(occurrence_to_candidate),
    }


def parse_file_volume_number(path: Path, source_kind: str) -> int | None:
    if source_kind == "b2" and path.stem.isdigit():
        return int(path.stem)
    return None


def process_openqts(
    archive_path: Path,
    dataset: dict[str, Any],
    limit: int | None,
    streams: tuple[Any, Any, Any],
    validators: dict[str, Any],
    groups: dict[str, list[dict[str, Any]]],
    counters: Counter,
    created_at: str,
) -> None:
    record_stream, occurrence_stream, text_stream = streams
    file_path = relative_path(archive_path) + "!/" + OPENQTS_MEMBER
    release_id = dataset["source_release_id"]
    partition_id = source_partition_id("openqts", release_id, file_path)
    count = 0

    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        if OPENQTS_MEMBER not in names:
            raise FileNotFoundError(
                f"{OPENQTS_MEMBER} not found inside {archive_path}"
            )
        with archive.open(OPENQTS_MEMBER) as stream:
            value = json.loads(stream.read().decode("utf-8-sig"))
    items, skipped = extract_record_items(value)
    counters["non_object_rows_skipped"] += skipped

    for record_index, record, map_key in items:
        if limit is not None and count >= limit:
            break
        pointer = f"/{record_index}"
        if map_key is not None:
            pointer = "/" + json_pointer_token(map_key)
        add_record_and_occurrences(
            record=record,
            dataset_id="openqts",
            release_id=release_id,
            file_path=file_path,
            record_index=record_index,
            source_kind="openqts",
            file_volume_number=None,
            record_stream=record_stream,
            occurrence_stream=occurrence_stream,
            text_version_stream=text_stream,
            validators=validators,
            candidate_groups=groups,
            counters=counters,
            created_at=created_at,
        )
        count += 1
    counters["openqts_files"] = 1
    counters["openqts_non_object_rows_skipped"] += skipped


def process_chinese_poetry_directory(
    root: Path,
    dataset_id: str,
    release_id: str,
    source_kind: str,
    limit: int | None,
    streams: tuple[Any, Any, Any],
    validators: dict[str, Any],
    groups: dict[str, list[dict[str, Any]]],
    counters: Counter,
    created_at: str,
) -> None:
    record_stream, occurrence_stream, text_stream = streams
    files = source_json_files(root, source_kind)
    processed = 0
    skipped_total = 0

    for path in files:
        file_path = relative_path(path)
        file_volume_number = parse_file_volume_number(path, source_kind)
        rows, skipped = extract_record_items(load_json(path))
        skipped_total += skipped

        for record_index, record, map_key in rows:
            if limit is not None and processed >= limit:
                break
            forced_split = (
                source_kind == "b2"
                and path.name in {"239.json", "712.json"}
                and record.get("title") == JIANGXING_PREFIX
                and record.get("author") in {"錢起", "錢珝"}
                and isinstance(record.get("paragraphs"), list)
                and len(record["paragraphs"]) == 100
            )
            add_record_and_occurrences(
                record=record,
                dataset_id=dataset_id,
                release_id=release_id,
                file_path=file_path,
                record_index=record_index,
                source_kind=source_kind,
                file_volume_number=file_volume_number,
                record_stream=record_stream,
                occurrence_stream=occurrence_stream,
                text_version_stream=text_stream,
                validators=validators,
                candidate_groups=groups,
                counters=counters,
                created_at=created_at,
                forced_b2_group_split=forced_split,
            )
            processed += 1

        if limit is not None and processed >= limit:
            break

    counters[f"{dataset_id}_files"] = len(files)
    counters["non_object_rows_skipped"] += skipped_total
    counters[f"{dataset_id}_non_object_rows_skipped"] += skipped_total


def iter_jiangxing_regression_records(
    b1_root: Path, b2_root: Path
) -> Iterable[dict[str, Any]]:
    b1_specs = [
        (b1_root / "poet.tang.12000.json", "錢起"),
        (b1_root / "poet.tang.40000.json", "錢珝"),
    ]
    for path, expected_author in b1_specs:
        if not path.is_file():
            raise FileNotFoundError(f"Regression source file not found: {path}")
        rows, _ = extract_record_items(load_json(path))
        matches = [
            (index, row) for index, row, _ in rows
            if str(row.get("title") or "").startswith(JIANGXING_PREFIX)
            and row.get("author") == expected_author
        ]
        if len(matches) != 100:
            raise ValueError(
                f"{path.name}: expected 100 江行無題 records by {expected_author}; got {len(matches)}"
            )
        for index, row in matches:
            yield {
                "dataset_id": "chinese_poetry_b1",
                "release_kind": "b1",
                "path": path,
                "record_index": index,
                "record": row,
                "source_kind": "b1",
                "forced_split": False,
            }

    b2_specs = [
        (b2_root / "239.json", "錢起"),
        (b2_root / "712.json", "錢珝"),
    ]
    for path, expected_author in b2_specs:
        if not path.is_file():
            raise FileNotFoundError(f"Regression source file not found: {path}")
        rows, _ = extract_record_items(load_json(path))
        matches = [
            (index, row) for index, row, _ in rows
            if row.get("title") == JIANGXING_PREFIX
            and row.get("author") == expected_author
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{path.name}: expected one B2 collection record by {expected_author}; got {len(matches)}"
            )
        index, row = matches[0]
        if not isinstance(row.get("paragraphs"), list) or len(row["paragraphs"]) != 100:
            raise ValueError(
                f"{path.name}: expected 100 paragraphs for the known Jiangxing collection record."
            )
        yield {
            "dataset_id": "chinese_poetry_b2",
            "release_kind": "b2",
            "path": path,
            "record_index": index,
            "record": row,
            "source_kind": "b2",
            "forced_split": True,
        }


def run_import(args: argparse.Namespace) -> dict[str, Any]:
    retrieved_at = utc_now()
    created_at = retrieved_at
    validators = load_validators(args.schemas_dir)
    out_dir = args.out_dir.resolve()
    output_paths = {key: out_dir / filename for key, filename in SCHEMA_TO_FILE.items()}
    report_json = out_dir / "import_report.json"
    report_md = out_dir / "import_report.md"

    existing = [path for path in [*output_paths.values(), report_json, report_md] if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output files already exist. Choose another --out-dir or pass --overwrite. "
            f"Existing example: {existing[0]}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_entries: dict[str, dict[str, Any]] = {}
    dataset_snapshots: dict[str, dict[str, Any]] = {}
    if args.jiangxing_regression:
        dataset_entries["chinese_poetry_b1"], dataset_snapshots["chinese_poetry_b1"] = (
            chinese_poetry_dataset_info(
                "chinese_poetry_b1", "chinese-poetry B1 全唐诗",
                args.b1_dir, retrieved_at, "b1"
            )
        )
        dataset_entries["chinese_poetry_b2"], dataset_snapshots["chinese_poetry_b2"] = (
            chinese_poetry_dataset_info(
                "chinese_poetry_b2", "chinese-poetry B2 御定全唐詩",
                args.b2_dir, retrieved_at, "b2"
            )
        )
    else:
        selected = [item.strip() for item in args.sources.split(",") if item.strip()]
        unknown = set(selected) - {"openqts", "b1", "b2"}
        if unknown or not selected:
            raise ValueError(f"Unknown or empty --sources selection: {sorted(unknown)}")
        if "openqts" in selected:
            dataset_entries["openqts"], dataset_snapshots["openqts"] = openqts_dataset_info(
                args.openqts_archive, args.openqts_metadata, retrieved_at
            )
        if "b1" in selected:
            dataset_entries["chinese_poetry_b1"], dataset_snapshots["chinese_poetry_b1"] = (
                chinese_poetry_dataset_info(
                    "chinese_poetry_b1", "chinese-poetry B1 全唐诗",
                    args.b1_dir, retrieved_at, "b1"
                )
            )
        if "b2" in selected:
            dataset_entries["chinese_poetry_b2"], dataset_snapshots["chinese_poetry_b2"] = (
                chinese_poetry_dataset_info(
                    "chinese_poetry_b2", "chinese-poetry B2 御定全唐詩",
                    args.b2_dir, retrieved_at, "b2"
                )
            )

    with (
        output_paths["source_datasets"].open("w", encoding="utf-8", newline="\n") as datasets_stream,
        output_paths["source_records"].open("w", encoding="utf-8", newline="\n") as records_stream,
        output_paths["source_occurrences"].open("w", encoding="utf-8", newline="\n") as occurrences_stream,
        output_paths["text_versions"].open("w", encoding="utf-8", newline="\n") as text_stream,
        output_paths["work_candidates"].open("w", encoding="utf-8", newline="\n") as candidates_stream,
    ):
        for dataset_id in sorted(dataset_entries):
            dataset = dataset_entries[dataset_id]
            errors = validate_object(validators["source_datasets"], dataset)
            if errors:
                raise ValueError(f"SourceDataset {dataset_id} failed schema validation: {errors[:5]}")
            write_jsonl_line(datasets_stream, dataset)

        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        counters = Counter()

        if args.jiangxing_regression:
            for item in iter_jiangxing_regression_records(args.b1_dir, args.b2_dir):
                dataset_id = item["dataset_id"]
                snapshot = dataset_snapshots[dataset_id]
                path = item["path"]
                file_path = relative_path(path)
                record = item["record"]
                add_record_and_occurrences(
                    record=record,
                    dataset_id=dataset_id,
                    release_id=dataset_entries[dataset_id]["source_release_id"],
                    file_path=file_path,
                    record_index=item["record_index"],
                    source_kind=item["source_kind"],
                    file_volume_number=parse_file_volume_number(path, item["source_kind"]),
                    record_stream=records_stream,
                    occurrence_stream=occurrences_stream,
                    text_version_stream=text_stream,
                    validators=validators,
                    candidate_groups=groups,
                    counters=counters,
                    created_at=created_at,
                    forced_b2_group_split=item["forced_split"],
                )
        else:
            selected = [item.strip() for item in args.sources.split(",") if item.strip()]
            if "openqts" in selected:
                process_openqts(
                    args.openqts_archive,
                    dataset_entries["openqts"],
                    args.limit_per_source,
                    (records_stream, occurrences_stream, text_stream),
                    validators, groups, counters, created_at,
                )
            if "b1" in selected:
                process_chinese_poetry_directory(
                    args.b1_dir, "chinese_poetry_b1",
                    dataset_entries["chinese_poetry_b1"]["source_release_id"],
                    "b1", args.limit_per_source,
                    (records_stream, occurrences_stream, text_stream),
                    validators, groups, counters, created_at,
                )
            if "b2" in selected:
                process_chinese_poetry_directory(
                    args.b2_dir, "chinese_poetry_b2",
                    dataset_entries["chinese_poetry_b2"]["source_release_id"],
                    "b2", args.limit_per_source,
                    (records_stream, occurrences_stream, text_stream),
                    validators, groups, counters, created_at,
                )

        records_stream.flush()
        occurrences_stream.flush()
        text_stream.flush()
        candidates_stream.flush()
        occurrences_stream.close()
        candidate_stats = finalize_candidates(
            groups, candidates_stream, output_paths["source_occurrences"],
            validators, created_at,
        )

    validation_results = {}
    for entity_name, path in output_paths.items():
        validation_results[entity_name] = validate_jsonl_file(
            path, validators[entity_name], max_errors=20
        )
        if validation_results[entity_name]["invalid_records"]:
            raise ValueError(
                f"Post-write validation failed for {entity_name}: "
                f"{validation_results[entity_name]['errors'][:3]}"
            )

    summary = {
        "schema_version": "1.0.0",
        "mode": "jiangxing_regression" if args.jiangxing_regression else "full_or_selected_sources",
        "created_at": created_at,
        "normalization_profile_id": NORMALIZATION_PROFILE_ID,
        "normalization_profile": NORMALIZATION_PROFILE,
        "source_datasets": [
            {
                "source_dataset_id": key,
                "source_release_id": value["source_release_id"],
                "file_count": dataset_snapshots[key].get("file_count", 1),
                "snapshot_sha256": value["source_archive"]["sha256"],
                "license_status": value["license"]["status"],
            }
            for key, value in sorted(dataset_entries.items())
        ],
        "source_record_count": counters["source_records"],
        "source_occurrence_count": counters["source_occurrences"],
        "text_version_count": counters["text_versions"],
        "candidate_count": candidate_stats["candidate_count"],
        "candidate_clusters_shared_across_partitions": candidate_stats["shared_across_partitions"],
        "candidate_clusters_single_partition": candidate_stats["single_partition"],
        "author_conflict_candidates": candidate_stats["author_conflict_candidates"],
        "cross_sequence_candidates": candidate_stats["cross_sequence_candidates"],
        "text_variant_candidates": candidate_stats["text_variant_candidates"],
        "pairwise_exact_match_edges": candidate_stats["pairwise_exact_match_edges"],
        "review_priority_counts": candidate_stats["review_priority_counts"],
        "occurrences_linked_to_candidates": candidate_stats["occurrences_linked_to_candidates"],
        "quality_counts": {
            key: value for key, value in counters.items()
            if key.startswith("records_")
            or key.startswith("occurrences_")
            or key.endswith("_source_records")
            or key.endswith("_files")
            or key.endswith("_non_object_rows_skipped")
            or key == "non_object_rows_skipped"
        },
        "validation": {
            "status": "passed",
            "files": {
                key: {
                    "records": value["records"],
                    "valid_records": value["valid_records"],
                    "invalid_records": value["invalid_records"],
                }
                for key, value in validation_results.items()
            },
        },
        "interpretation_limits": [
            "SourceRecord count is not a unique poem count.",
            "SourceOccurrence count is a count of extracted poem-sized or candidate text units; unresolved segmentation remains explicitly marked.",
            "WorkCandidate is an algorithmic exact-text cluster, not a historically confirmed WorkEntity.",
            "The B2 江行無題一百首 exception is split into 100 child occurrences only for the two known records in files 239.json and 712.json when each has exactly 100 paragraphs.",
            "The raw_record_sha256 is a hash of canonical JSON serialization of the parsed payload, not a byte-range hash of the original JSON token in the file.",
            "Full source payloads, derived JSONL and all reports remain local; do not upload them to the public repository by default.",
        ],
        "files": {key: str(value) for key, value in output_paths.items()},
        "report_json": str(report_json),
        "report_markdown": str(report_md),
    }

    if args.jiangxing_regression:
        expected = {
            "source_record_count": 202,
            "source_occurrence_count": 400,
            "candidate_count": 205,
            "candidate_clusters_shared_across_partitions": 134,
            "candidate_clusters_single_partition": 71,
            "author_conflict_candidates": 73,
            "cross_sequence_candidates": 38,
            "pairwise_exact_match_edges": 282,
        }
        actual = {key: summary[key] for key in expected}
        summary["regression_expected"] = expected
        summary["regression_actual"] = actual
        summary["regression_status"] = "passed" if actual == expected else "failed"
        if actual != expected:
            raise ValueError(
                "江行無題一百首 V1.0 regression failed. "
                f"Expected {expected}; got {actual}."
            )

    report_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_lines = [
        "# 唐诗知识库统一导入报告（V1.0）",
        "",
        f"- 模式：{summary['mode']}",
        f"- 生成时间：{created_at}",
        f"- 规范化配置：{NORMALIZATION_PROFILE_ID}",
        "",
        "## 一、导入规模",
        "",
        "| 指标 | 数量 |",
        "|---|---:|",
        f"| SourceRecord | {summary['source_record_count']:,} |",
        f"| SourceOccurrence | {summary['source_occurrence_count']:,} |",
        f"| TextVersion | {summary['text_version_count']:,} |",
        f"| WorkCandidate | {summary['candidate_count']:,} |",
        f"| 多来源分区候选簇 | {summary['candidate_clusters_shared_across_partitions']:,} |",
        f"| 单来源分区候选簇 | {summary['candidate_clusters_single_partition']:,} |",
        f"| 作者字段冲突候选 | {summary['author_conflict_candidates']:,} |",
        f"| 跨序号候选 | {summary['cross_sequence_candidates']:,} |",
        f"| 两两精确匹配边 | {summary['pairwise_exact_match_edges']:,} |",
        "",
        "## 二、质量提示",
        "",
        f"- 空题名来源记录：{counters['records_missing_title']:,}",
        f"- 空作者来源记录：{counters['records_missing_author']:,}",
        f"- 空正文来源记录：{counters['records_empty_text']:,}",
        f"- 空题名来源单元：{counters['occurrences_missing_title']:,}",
        f"- 空作者来源单元：{counters['occurrences_missing_author']:,}",
        f"- 空正文来源单元：{counters['occurrences_empty_text']:,}",
        f"- 非对象型记录跳过数：{counters['non_object_rows_skipped']:,}",
        "",
        "## 三、Schema 验证",
        "",
        "所有已生成 JSONL 文件均通过 JSON Schema Draft 2020-12 验证。",
        "",
        "## 四、解释限制",
        "",
        *[f"- {item}" for item in summary["interpretation_limits"]],
        "",
    ]
    if args.jiangxing_regression:
        report_lines.extend([
            "## 五、《江行無題一百首》回归验证",
            "",
            f"- 回归状态：{summary['regression_status']}",
            f"- 期望统计：{json.dumps(expected, ensure_ascii=False)}",
            f"- 实际统计：{json.dumps(actual, ensure_ascii=False)}",
            "",
        ])
    report_md.write_text("\n".join(report_lines), encoding="utf-8")

    print("Tang poetry V1.0 import completed.")
    print(f"SourceRecord: {summary['source_record_count']:,}")
    print(f"SourceOccurrence: {summary['source_occurrence_count']:,}")
    print(f"TextVersion: {summary['text_version_count']:,}")
    print(f"WorkCandidate: {summary['candidate_count']:,}")
    print(f"Schema validation: {summary['validation']['status']}")
    if args.jiangxing_regression:
        print(f"江行無題一百首 regression: {summary['regression_status']}")
    print(f"Output directory: {out_dir}")
    print("Original source data was not modified.")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import OpenQTS and chinese-poetry B1/B2 into the V1.0 model."
    )
    parser.add_argument("--openqts-archive", type=Path, default=DEFAULT_OPENQTS_ARCHIVE)
    parser.add_argument("--openqts-metadata", type=Path, default=DEFAULT_OPENQTS_METADATA)
    parser.add_argument("--b1-dir", type=Path, default=DEFAULT_B1_DIR)
    parser.add_argument("--b2-dir", type=Path, default=DEFAULT_B2_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--schemas-dir", type=Path, default=REPO_ROOT / "schemas")
    parser.add_argument(
        "--sources", default="openqts,b1,b2",
        help="Comma-separated source selection: openqts,b1,b2 (default: all).",
    )
    parser.add_argument(
        "--limit-per-source", type=int, default=None,
        help="Optional maximum number of top-level records per selected source; for smoke tests only.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace the known V1 output files in --out-dir.",
    )
    parser.add_argument(
        "--jiangxing-regression", action="store_true",
        help="Run the 400-occurrence four-source Jiangxing regression instead of full import.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.limit_per_source is not None and args.limit_per_source < 1:
        parser.error("--limit-per-source must be positive")
    try:
        run_import(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
