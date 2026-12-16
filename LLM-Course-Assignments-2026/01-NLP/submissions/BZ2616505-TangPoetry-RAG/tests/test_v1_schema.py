from __future__ import annotations

import unittest
from pathlib import Path

from scripts.v1_schema import SCHEMA_FILES, load_validators, validate_object

ROOT = Path(__file__).resolve().parents[1]


class V1SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validators = load_validators(ROOT / "schemas")

    def test_all_nine_schemas_load(self):
        self.assertEqual(len(self.validators), 9)
        self.assertEqual(set(self.validators), set(SCHEMA_FILES))

    def test_empty_source_record_is_rejected(self):
        errors = validate_object(self.validators["source_records"], {})
        self.assertTrue(errors)

    def test_work_candidate_cannot_claim_historical_identity(self):
        candidate = {
            "schema_version": "1.0.0",
            "candidate_work_id": "WKC-" + "a" * 64,
            "historical_identity_confirmed": True,
        }
        errors = validate_object(self.validators["work_candidates"], candidate)
        self.assertTrue(any("historical_identity_confirmed" in item for item in errors))


if __name__ == "__main__":
    unittest.main()
