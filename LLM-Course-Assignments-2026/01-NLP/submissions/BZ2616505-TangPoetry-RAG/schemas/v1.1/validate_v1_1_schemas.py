# -*- coding: utf-8 -*-
"""Validate the syntax/meta-schema of all V1.1 JSON Schema files."""
from pathlib import Path
import json
from jsonschema import Draft202012Validator

SCHEMA_DIR = Path(__file__).resolve().parent
files = sorted(p for p in SCHEMA_DIR.glob("*.schema.json"))

if not files:
    raise SystemExit("No *.schema.json files found.")

errors = []
for path in files:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        print(f"PASS  {path.name}")
    except Exception as exc:
        errors.append((path.name, str(exc)))
        print(f"FAIL  {path.name}: {exc}")

print(f"\nSchemas checked: {len(files)}")
print(f"Invalid schemas: {len(errors)}")
if errors:
    raise SystemExit(1)
