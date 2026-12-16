# -*- coding: utf-8 -*-
"""Validate JSON Schema Draft 2020-12 syntax for the V1.1 V0.2 pack."""
from pathlib import Path
import json
import sys
try:
    from jsonschema import Draft202012Validator
except ImportError:
    raise SystemExit('Missing dependency. Run: python -m pip install "jsonschema>=4.23,<5"')

SCHEMA_DIR = Path(__file__).resolve().parent
files = sorted(SCHEMA_DIR.glob('*.schema.json'))
if not files:
    raise SystemExit(f'No schemas found in {SCHEMA_DIR}')
errors=[]
ids={}
for path in files:
    try:
        schema=json.loads(path.read_text(encoding='utf-8-sig'))
        Draft202012Validator.check_schema(schema)
        sid=schema.get('$id')
        if not sid:
            raise ValueError('missing $id')
        if sid in ids:
            raise ValueError(f'duplicate $id also used by {ids[sid]}')
        ids[sid]=path.name
        print(f'PASS  {path.name}')
    except Exception as exc:
        errors.append((path.name,str(exc)))
        print(f'FAIL  {path.name}: {exc}')
print(f'\nSchemas checked: {len(files)}')
print(f'Invalid schemas: {len(errors)}')
if len(files)!=19:
    errors.append(('schema_count',f'expected 19 schemas, found {len(files)}'))
if errors:
    raise SystemExit(1)
