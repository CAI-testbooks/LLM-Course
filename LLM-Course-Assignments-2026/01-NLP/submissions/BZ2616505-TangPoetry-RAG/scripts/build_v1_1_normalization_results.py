import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from pathlib import Path
from datetime import datetime, timezone

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path.cwd()

SOURCE_FILE = ROOT / "data/processed/v1/text_versions.jsonl"

BASE_DIR = ROOT / "data/processed/v1_1/normalization"
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

PROFILE_FILE = BASE_DIR / "normalization_profiles.jsonl"
RULE_FILE = BASE_DIR / "normalization_rules.jsonl"
SCHEMA_FILE = ROOT / "schemas/v1.1_v0.2/normalization_results.schema.json"

OUTPUT_FILE = BASE_DIR / "normalization_results.jsonl"

EXPECTED_SOURCE_COUNT = 149208
APPROVED_PROFILE_NAME = "NFKC Exact Candidate Matching"

def now():
    return datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")

def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def canonical_json(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

def stable_result_id(text_version_id, profile_id):
    key = (
        "TangPoetry-RAG|NormalizationResult|1.1|"
        + text_version_id + "|" + profile_id
    )
    return "NRM-" + hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()[:32]

def read_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, raw in enumerate(f, 1):
            if not raw.strip():
                continue

            try:
                records.append(json.loads(raw))
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSON: {path}, line {line_no}: {exc}"
                )

    return records

def load_catalog():
    for path in (PROFILE_FILE, RULE_FILE, SCHEMA_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    profiles = read_jsonl(PROFILE_FILE)
    rules = read_jsonl(RULE_FILE)

    profile_map = {p["profile_id"]: p for p in profiles}
    rule_map = {r["rule_id"]: r for r in rules}

    if len(profile_map) != len(profiles):
        raise RuntimeError("Duplicate Profile IDs.")

    if len(rule_map) != len(rules):
        raise RuntimeError("Duplicate Rule IDs.")

    approved = [
        p for p in profiles
        if p["status"] == "APPROVED"
    ]

    if len(approved) != 1:
        raise RuntimeError(
            f"Expected one APPROVED profile, found {len(approved)}."
        )

    profile = approved[0]

    if profile["profile_name"] != APPROVED_PROFILE_NAME:
        raise RuntimeError("Unexpected approved Profile.")

    if profile["output_policy"] != "CANDIDATE_ONLY":
        raise RuntimeError("Unexpected output policy.")

    # Verify Profile content hash.
    profile_without_hash = dict(profile)
    supplied_hash = profile_without_hash.pop("profile_sha256")

    expected_hash = hashlib.sha256(
        canonical_json(profile_without_hash).encode("utf-8")
    ).hexdigest()

    if supplied_hash != expected_hash:
        raise RuntimeError("Profile SHA256 mismatch.")

    operations = []

    expected_types = {
        "UNICODE_NFKC": "UNICODE_NORMALIZATION",
        "REMOVE_WHITESPACE": "WHITESPACE",
        "REMOVE_PUNCTUATION": "PUNCTUATION"
    }

    for operation in profile["operations"]:
        op_name = operation["operation"]
        order = operation["order"]
        rule_ids = operation.get("rule_ids", [])

        if op_name not in expected_types:
            raise RuntimeError(
                f"Unsupported operation: {op_name}"
            )

        if len(rule_ids) != 1:
            raise RuntimeError(
                f"Expected one Rule for operation {op_name}."
            )

        rule_id = rule_ids[0]
        rule = rule_map.get(rule_id)

        if rule is None:
            raise RuntimeError(f"Missing Rule: {rule_id}")

        if rule["profile_id"] != profile["profile_id"]:
            raise RuntimeError("Rule/Profile mismatch.")

        if rule["rule_order"] != order:
            raise RuntimeError("Rule execution order mismatch.")

        if rule["rule_type"] != expected_types[op_name]:
            raise RuntimeError("Rule type mismatch.")

        if rule["approval_status"] != "APPROVED":
            raise RuntimeError("Unapproved Rule in production pipeline.")

        if canonical_json(rule["rule_parameters"]) != canonical_json(
            operation.get("parameters", {})
        ):
            raise RuntimeError("Rule parameters mismatch.")

        operations.append({
            "name": op_name,
            "rule_id": rule_id,
            "parameters": operation.get("parameters", {})
        })

    if [x["name"] for x in operations] != [
        "UNICODE_NFKC",
        "REMOVE_WHITESPACE",
        "REMOVE_PUNCTUATION"
    ]:
        raise RuntimeError("Unexpected normalization pipeline.")

    schema = json.loads(
        SCHEMA_FILE.read_text(encoding="utf-8-sig")
    )

    Draft202012Validator.check_schema(schema)

    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker()
    )

    return profile, operations, validator

def apply_operation(text, operation):
    name = operation["name"]

    if name == "UNICODE_NFKC":
        return unicodedata.normalize("NFKC", text)

    if name == "REMOVE_WHITESPACE":
        return "".join(
            ch for ch in text if not ch.isspace()
        )

    if name == "REMOVE_PUNCTUATION":
        return "".join(
            ch for ch in text
            if not unicodedata.category(ch).startswith("P")
        )

    raise RuntimeError(f"Unsupported operation: {name}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Publish normalization results."
    )
    args = parser.parse_args()

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE_FILE.is_file():
        raise FileNotFoundError(SOURCE_FILE)

    if args.apply and OUTPUT_FILE.exists():
        raise RuntimeError(
            "Output already exists. Refusing to overwrite."
        )

    profile, operations, validator = load_catalog()

    run_time = now()

    counts = {
        "total_input_records": 0,
        "source_verbatim_records": 0,
        "match_normalized_records_skipped": 0,
        "generated_results": 0,
        "schema_validated": 0,
        "input_hash_mismatches": 0,
        "duplicate_source_ids": 0,
        "duplicate_result_ids": 0
    }

    seen_source_ids = set()
    seen_result_ids = set()

    output_hasher = hashlib.sha256()
    output_bytes = 0

    samples = []

    temp_path = None
    writer = None

    try:
        if args.apply:
            fd, temp_path = tempfile.mkstemp(
                prefix="normalization_results_",
                suffix=".tmp",
                dir=str(BASE_DIR)
            )
            writer = os.fdopen(fd, "wb")

        with SOURCE_FILE.open(
            "r",
            encoding="utf-8-sig"
        ) as source:

            for line_no, raw in enumerate(source, 1):

                if not raw.strip():
                    continue

                counts["total_input_records"] += 1

                try:
                    row = json.loads(raw)
                except Exception as exc:
                    raise RuntimeError(
                        f"Invalid source JSON at line {line_no}: {exc}"
                    )

                kind = row.get("version_kind")

                if kind == "match_normalized":
                    counts["match_normalized_records_skipped"] += 1
                    continue

                if kind != "source_verbatim":
                    raise RuntimeError(
                        f"Unexpected version_kind at line {line_no}: {kind}"
                    )

                text_version_id = row.get("text_version_id")
                occurrence_id = row.get("source_occurrence_id")
                text = row.get("text_content")

                if not isinstance(text_version_id, str):
                    raise RuntimeError("Invalid text_version_id.")

                if not isinstance(occurrence_id, str):
                    raise RuntimeError("Invalid source_occurrence_id.")

                if not isinstance(text, str):
                    raise RuntimeError("Invalid text_content.")

                if text_version_id in seen_source_ids:
                    counts["duplicate_source_ids"] += 1
                    raise RuntimeError(
                        f"Duplicate source ID: {text_version_id}"
                    )

                seen_source_ids.add(text_version_id)

                input_hash = sha256(text)

                if row.get("text_sha256") != input_hash:
                    counts["input_hash_mismatches"] += 1
                    raise RuntimeError(
                        f"Input SHA256 mismatch: {text_version_id}"
                    )

                if row.get("is_source_verbatim") is not True:
                    raise RuntimeError(
                        f"Source flag mismatch: {text_version_id}"
                    )

                if row.get("parent_text_version_id") is not None:
                    raise RuntimeError(
                        f"Source parent must be null: {text_version_id}"
                    )

                normalized = text
                summary = []

                for operation in operations:
                    normalized = apply_operation(
                        normalized,
                        operation
                    )

                    summary.append({
                        "rule_id": operation["rule_id"],
                        "operation": operation["name"]
                    })

                output_hash = sha256(normalized)

                result_id = stable_result_id(
                    text_version_id,
                    profile["profile_id"]
                )

                if result_id in seen_result_ids:
                    counts["duplicate_result_ids"] += 1
                    raise RuntimeError(
                        f"Duplicate result ID: {result_id}"
                    )

                seen_result_ids.add(result_id)

                result = {
                    "schema_version": "1.1",
                    "normalization_result_id": result_id,
                    "text_version_id": text_version_id,
                    "source_occurrence_id": occurrence_id,
                    "profile_id": profile["profile_id"],
                    "input_text_sha256": input_hash,
                    "output_text_sha256": output_hash,
                    "normalized_text": normalized,
                    "transformation_summary": summary,
                    "created_at": run_time
                }

                errors = list(validator.iter_errors(result))

                if errors:
                    raise RuntimeError(
                        f"Schema error at source line {line_no}: "
                        + "; ".join(e.message for e in errors[:5])
                    )

                counts["source_verbatim_records"] += 1
                counts["generated_results"] += 1
                counts["schema_validated"] += 1

                encoded = (
                    canonical_json(result) + "\n"
                ).encode("utf-8")

                output_hasher.update(encoded)
                output_bytes += len(encoded)

                if writer is not None:
                    writer.write(encoded)

                if len(samples) < 3:
                    samples.append({
                        "normalization_result_id": result_id,
                        "text_version_id": text_version_id,
                        "input_sha256": input_hash,
                        "output_sha256": output_hash,
                        "normalized_text_preview": normalized[:100]
                    })

                if counts["generated_results"] % 25000 == 0:
                    print(
                        "Generated:",
                        f"{counts['generated_results']:,}"
                    )

        if counts["source_verbatim_records"] != EXPECTED_SOURCE_COUNT:
            raise RuntimeError(
                "Unexpected source_verbatim count: "
                f"{counts['source_verbatim_records']}"
            )

        if counts["generated_results"] != EXPECTED_SOURCE_COUNT:
            raise RuntimeError("Generated result count mismatch.")

        if counts["match_normalized_records_skipped"] != EXPECTED_SOURCE_COUNT:
            raise RuntimeError("Unexpected legacy normalized count.")

        if writer is not None:
            writer.flush()
            os.fsync(writer.fileno())
            writer.close()
            writer = None

            os.replace(temp_path, OUTPUT_FILE)
            temp_path = None

        report = {
            "project": "TangPoetry-RAG",
            "stage": "M2.3_Normalization_Result_Generation",
            "generated_at": run_time,
            "mode": "APPLY" if args.apply else "DRY_RUN",
            "status": "SUCCESS" if args.apply else "DRY_RUN_SUCCESS",
            "input": str(SOURCE_FILE),
            "profile": {
                "profile_id": profile["profile_id"],
                "profile_name": profile["profile_name"],
                "profile_version": profile["profile_version"],
                "status": profile["status"],
                "output_policy": profile["output_policy"]
            },
            "counts": counts,
            "output": {
                "path": str(OUTPUT_FILE) if args.apply else None,
                "records": counts["generated_results"],
                "bytes": output_bytes,
                "sha256": output_hasher.hexdigest()
            },
            "schema_validation": "PASSED",
            "character_map": (
                "OMITTED: no verified positional alignment generated"
            ),
            "samples": samples,
            "v1_0_modified": False,
            "errors": []
        }

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        report_path = REPORT_DIR / (
            f"m2_normalization_results_{timestamp}.json"
        )

        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        print("\n" + "=" * 65)
        print("TangPoetry-RAG M2.3 Normalization Results")
        print("=" * 65)
        print("Mode:", report["mode"])
        print("Status:", report["status"])
        print("Profile:", profile["profile_name"])
        print("Source records:", counts["source_verbatim_records"])
        print("Legacy records skipped:", counts["match_normalized_records_skipped"])
        print("Generated results:", counts["generated_results"])
        print("Schema validated:", counts["schema_validated"])
        print("Output bytes:", output_bytes)
        print("Output SHA256:", output_hasher.hexdigest())
        print("Report:", report_path)

        if args.apply:
            print("Published:", OUTPUT_FILE)
        else:
            print("No normalization result file published.")
            print("Use --apply after reviewing this result.")

        print("V1.0: READ-ONLY / NOT MODIFIED")
        print("=" * 65)

    finally:
        if writer is not None:
            writer.close()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    main()
