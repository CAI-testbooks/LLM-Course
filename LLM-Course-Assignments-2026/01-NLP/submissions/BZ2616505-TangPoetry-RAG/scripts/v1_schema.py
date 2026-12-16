"""Shared JSON Schema loading and JSONL validation helpers for data model v1.0."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_FILES = {
    "source_datasets": "source_dataset.schema.json",
    "source_records": "source_record.schema.json",
    "source_occurrences": "source_occurrence.schema.json",
    "text_versions": "text_version.schema.json",
    "work_candidates": "work_candidate.schema.json",
    "work_entities": "work_entity.schema.json",
    "author_entities": "author_entity.schema.json",
    "evidence": "evidence.schema.json",
    "rag_documents": "rag_document.schema.json",
}


def _jsonschema_classes():
    try:
        from jsonschema import Draft202012Validator, FormatChecker
    except ImportError as exc:
        raise RuntimeError(
            "The jsonschema package is required. Install it with: "
            "python -m pip install -r requirements.txt"
        ) from exc
    return Draft202012Validator, FormatChecker


def load_validators(schema_dir: Path | str) -> dict[str, Any]:
    Draft202012Validator, FormatChecker = _jsonschema_classes()
    schema_root = Path(schema_dir)
    validators: dict[str, Any] = {}

    for entity_name, filename in SCHEMA_FILES.items():
        schema_path = schema_root / filename
        if not schema_path.is_file():
            raise FileNotFoundError(f"Schema file not found: {schema_path}")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        validators[entity_name] = Draft202012Validator(
            schema, format_checker=FormatChecker()
        )
    return validators


def format_error(error: Any) -> str:
    location = "$"
    for part in error.absolute_path:
        if isinstance(part, int):
            location += f"[{part}]"
        else:
            location += f".{part}"
    return f"{location}: {error.message}"


def validate_object(validator: Any, instance: dict[str, Any]) -> list[str]:
    errors = sorted(
        validator.iter_errors(instance),
        key=lambda error: (list(map(str, error.absolute_path)), error.message),
    )
    return [format_error(error) for error in errors]


def validate_jsonl_file(
    path: Path | str,
    validator: Any,
    max_errors: int = 100,
) -> dict[str, Any]:
    file_path = Path(path)
    result: dict[str, Any] = {
        "path": str(file_path),
        "status": "valid",
        "records": 0,
        "valid_records": 0,
        "invalid_records": 0,
        "errors": [],
    }

    with file_path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            result["records"] += 1
            try:
                instance = json.loads(line)
            except json.JSONDecodeError as exc:
                result["invalid_records"] += 1
                result["status"] = "invalid"
                if len(result["errors"]) < max_errors:
                    result["errors"].append({
                        "line": line_number,
                        "error": f"Invalid JSON: {exc.msg} (column {exc.colno})",
                    })
                continue

            errors = validate_object(validator, instance)
            if errors:
                result["invalid_records"] += 1
                result["status"] = "invalid"
                if len(result["errors"]) < max_errors:
                    result["errors"].append({
                        "line": line_number,
                        "errors": errors[:20],
                    })
            else:
                result["valid_records"] += 1

    return result
