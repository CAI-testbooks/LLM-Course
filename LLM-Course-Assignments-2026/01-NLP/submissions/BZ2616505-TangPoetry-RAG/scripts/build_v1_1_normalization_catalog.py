import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from datetime import datetime, timezone

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path.cwd()

SCHEMA_DIR = ROOT / "schemas/v1.1_v0.2"
OUTPUT_DIR = ROOT / "data/processed/v1_1/normalization"
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

PROFILE_FILE = OUTPUT_DIR / "normalization_profiles.jsonl"
RULE_FILE = OUTPUT_DIR / "normalization_rules.jsonl"

def now():
    return datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")

def canonical_json(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def stable_id(prefix, namespace, key):
    return prefix + "-" + digest(namespace + "|" + key)[:32]

def build_catalog():
    timestamp = now()

    specs = [
        {
            "key": "nfc_search_preserve_layout_v1",
            "name": "NFC Canonical Search",
            "status": "DRAFT",
            "output_policy": "SEARCH_ONLY",
            "purpose": (
                "Unicode canonical normalization for search. "
                "Preserve punctuation, whitespace, line breaks, "
                "traditional/simplified distinctions and compatibility "
                "character distinctions."
            ),
            "operations": [
                {
                    "operation": "UNICODE_NFC",
                    "rule_type": "UNICODE_NORMALIZATION",
                    "source_value": "Original Unicode code-point sequence",
                    "target_value": "Unicode NFC canonical form",
                    "parameters": {
                        "form": "NFC",
                        "preserve_whitespace": True,
                        "preserve_punctuation": True,
                        "preserve_line_breaks": True,
                        "script_conversion": "none",
                        "variant_character_mapping": "none"
                    },
                    "approval": "PROPOSED",
                    "note": (
                        "Canonical normalization only. "
                        "No punctuation removal, whitespace removal, "
                        "script conversion or explicit variant mapping."
                    )
                }
            ],
            "notes": (
                "Draft profile. Intended for canonical-equivalence search. "
                "Original source_verbatim remains authoritative."
            )
        },
        {
            "key": "nfkc_search_preserve_layout_v1",
            "name": "NFKC Compatibility Search",
            "status": "DRAFT",
            "output_policy": "SEARCH_ONLY",
            "purpose": (
                "Compatibility normalization for expanded retrieval. "
                "Preserve punctuation, whitespace and line breaks."
            ),
            "operations": [
                {
                    "operation": "UNICODE_NFKC",
                    "rule_type": "UNICODE_NORMALIZATION",
                    "source_value": "Original Unicode code-point sequence",
                    "target_value": "Unicode NFKC compatibility-normalized form",
                    "parameters": {
                        "form": "NFKC",
                        "preserve_whitespace": True,
                        "preserve_punctuation": True,
                        "preserve_line_breaks": True,
                        "script_conversion": "none",
                        "explicit_variant_character_mapping": "none"
                    },
                    "approval": "PROPOSED",
                    "note": (
                        "Compatibility normalization may fold Unicode "
                        "compatibility characters. Never use as source text."
                    )
                }
            ],
            "notes": (
                "Draft profile. Expanded search only. "
                "Compatibility-character changes must be evaluated."
            )
        },
        {
            "key": "nfkc_exact_candidate_v1",
            "name": "NFKC Exact Candidate Matching",
            "status": "APPROVED",
            "output_policy": "CANDIDATE_ONLY",
            "purpose": (
                "Reproduce the V1.0 exact candidate matching normalization. "
                "This representation generates candidates and does not "
                "establish confirmed Work identity."
            ),
            "operations": [
                {
                    "operation": "UNICODE_NFKC",
                    "rule_type": "UNICODE_NORMALIZATION",
                    "source_value": "Original Unicode code-point sequence",
                    "target_value": "Unicode NFKC form",
                    "parameters": {
                        "form": "NFKC"
                    },
                    "approval": "APPROVED",
                    "note": "Parity verified against V1.0 by M2.1."
                },
                {
                    "operation": "REMOVE_WHITESPACE",
                    "rule_type": "WHITESPACE",
                    "source_value": "Unicode whitespace characters",
                    "target_value": "Removed",
                    "parameters": {
                        "policy": "remove_all",
                        "implementation": "Python str.isspace"
                    },
                    "approval": "APPROVED",
                    "note": "Reproduces the V1.0 matching algorithm."
                },
                {
                    "operation": "REMOVE_PUNCTUATION",
                    "rule_type": "PUNCTUATION",
                    "source_value": "Unicode general category P*",
                    "target_value": "Removed",
                    "parameters": {
                        "policy": "remove_all",
                        "unicode_category_prefix": "P"
                    },
                    "approval": "APPROVED",
                    "note": "Reproduces the V1.0 matching algorithm."
                }
            ],
            "notes": (
                "V1.0 parity verified on 149208 source text versions. "
                "Candidate generation only; never use to confirm Work identity "
                "or display quoted source text. Legacy profile: "
                "match_nfkc_remove_whitespace_punctuation_v1."
            )
        }
    ]

    profiles = []
    rules = []

    for spec in specs:
        profile_id = stable_id(
            "NPR",
            "TangPoetry-RAG-V1.1-Profile",
            spec["key"]
        )

        operation_records = []

        for order, op in enumerate(spec["operations"], 1):
            rule_key = (
                spec["key"] + "|" +
                str(order) + "|" +
                op["operation"]
            )

            rule_id = stable_id(
                "NRL",
                "TangPoetry-RAG-V1.1-Rule",
                rule_key
            )

            rule = {
                "schema_version": "1.1",
                "rule_id": rule_id,
                "profile_id": profile_id,
                "rule_order": order,
                "rule_type": op["rule_type"],
                "source_value": op["source_value"],
                "target_value": op["target_value"],
                "scope": "GLOBAL",
                "approval_status": op["approval"],
                "rule_parameters": op["parameters"],
                "note": op["note"],
                "created_at": timestamp
            }

            rules.append(rule)

            operation_records.append({
                "order": order,
                "operation": op["operation"],
                "parameters": op["parameters"],
                "rule_ids": [rule_id]
            })

        profile = {
            "schema_version": "1.1",
            "profile_id": profile_id,
            "profile_name": spec["name"],
            "profile_version": "1.0.0",
            "purpose": spec["purpose"],
            "status": spec["status"],
            "input_scope": "TEXT_VERSION",
            "output_policy": spec["output_policy"],
            "reversible": False,
            "operations": operation_records,
            "notes": spec["notes"],
            "created_at": timestamp
        }

        profile["profile_sha256"] = digest(
            canonical_json(profile)
        )

        profiles.append(profile)

    return profiles, rules

def validate_catalog(profiles, rules):
    profile_schema_path = (
        SCHEMA_DIR / "normalization_profiles.schema.json"
    )
    rule_schema_path = (
        SCHEMA_DIR / "normalization_rules.schema.json"
    )

    for path in (profile_schema_path, rule_schema_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    profile_schema = json.loads(
        profile_schema_path.read_text(encoding="utf-8-sig")
    )
    rule_schema = json.loads(
        rule_schema_path.read_text(encoding="utf-8-sig")
    )

    Draft202012Validator.check_schema(profile_schema)
    Draft202012Validator.check_schema(rule_schema)

    pv = Draft202012Validator(
        profile_schema,
        format_checker=FormatChecker()
    )
    rv = Draft202012Validator(
        rule_schema,
        format_checker=FormatChecker()
    )

    errors = []

    for i, obj in enumerate(profiles):
        for err in pv.iter_errors(obj):
            errors.append(f"Profile[{i}]: {err.message}")

    for i, obj in enumerate(rules):
        for err in rv.iter_errors(obj):
            errors.append(f"Rule[{i}]: {err.message}")

    profile_ids = [x["profile_id"] for x in profiles]
    rule_ids = [x["rule_id"] for x in rules]

    if len(profile_ids) != len(set(profile_ids)):
        errors.append("Duplicate profile IDs.")

    if len(rule_ids) != len(set(rule_ids)):
        errors.append("Duplicate rule IDs.")

    profile_map = {x["profile_id"]: x for x in profiles}
    rule_map = {x["rule_id"]: x for x in rules}

    for profile in profiles:
        expected_ids = []

        for operation in profile["operations"]:
            expected_ids.extend(operation.get("rule_ids", []))

        for rule_id in expected_ids:
            rule = rule_map.get(rule_id)

            if rule is None:
                errors.append(
                    f"Missing rule reference: {rule_id}"
                )
            elif rule["profile_id"] != profile["profile_id"]:
                errors.append(
                    f"Rule/profile mismatch: {rule_id}"
                )

    for rule in rules:
        if rule["profile_id"] not in profile_map:
            errors.append(
                f"Orphan rule: {rule['rule_id']}"
            )

    if len(profiles) != 3:
        errors.append("Expected exactly 3 profiles.")

    if len(rules) != 5:
        errors.append("Expected exactly 5 rules.")

    return errors

def write_jsonl_atomic(path, records):
    fd, temp_path = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent)
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for record in records:
                f.write(canonical_json(record) + "\n")
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, path)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Publish validated catalog files."
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if args.apply and (PROFILE_FILE.exists() or RULE_FILE.exists()):
        raise RuntimeError(
            "Output already exists. Refusing to overwrite."
        )

    profiles, rules = build_catalog()

    errors = validate_catalog(profiles, rules)

    if errors:
        for err in errors:
            print("ERROR:", err)
        raise SystemExit(2)

    report = {
        "project": "TangPoetry-RAG",
        "stage": "M2.2_Normalization_Catalog",
        "generated_at": now(),
        "mode": "APPLY" if args.apply else "DRY_RUN",
        "status": "VALIDATED" if args.apply else "DRY_RUN_SUCCESS",
        "profile_count": len(profiles),
        "rule_count": len(rules),
        "schema_validation": "PASSED",
        "cross_reference_validation": "PASSED",
        "profiles": [
            {
                "profile_id": p["profile_id"],
                "profile_name": p["profile_name"],
                "status": p["status"],
                "output_policy": p["output_policy"]
            }
            for p in profiles
        ],
        "rules": [
            {
                "rule_id": r["rule_id"],
                "profile_id": r["profile_id"],
                "rule_order": r["rule_order"],
                "rule_type": r["rule_type"]
            }
            for r in rules
        ],
        "errors": errors,
        "v1_0_modified": False
    }

    if args.apply:
        write_jsonl_atomic(PROFILE_FILE, profiles)
        write_jsonl_atomic(RULE_FILE, rules)
        report["status"] = "SUCCESS"
        report["outputs"] = {
            "profiles": str(PROFILE_FILE),
            "rules": str(RULE_FILE)
        }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_path = REPORT_DIR / (
        f"m2_normalization_catalog_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("=" * 65)
    print("TangPoetry-RAG M2.2 Normalization Catalog")
    print("=" * 65)
    print("Mode:", report["mode"])
    print("Status:", report["status"])
    print("Profiles:", len(profiles))
    print("Rules:", len(rules))
    print("Schema validation: PASS")
    print("Cross-reference validation: PASS")

    for p in profiles:
        print(
            p["profile_name"],
            "|",
            p["status"],
            "|",
            p["profile_id"]
        )

    print("Report:", report_path)

    if args.apply:
        print("Profiles published:", PROFILE_FILE)
        print("Rules published:", RULE_FILE)
    else:
        print("No catalog JSONL files published.")
        print("Use --apply only after reviewing this result.")

    print("V1.0: READ-ONLY / NOT MODIFIED")
    print("=" * 65)

if __name__ == "__main__":
    main()
