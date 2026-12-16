# -*- coding: utf-8 -*-
"""Focused regression tests for the V1.1 V0.2 contract pack."""
import json
import tempfile
import unittest
from pathlib import Path
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"

def schema(name):
    return json.loads((SCHEMAS / name).read_text(encoding="utf-8"))

class ContractSchemaTests(unittest.TestCase):
    def test_attribution_unattributed_cannot_name_author(self):
        s=schema("attribution_assertions.schema.json")
        row={"schema_version":"1.1","attribution_assertion_id":"ATA-"+"a"*32,
             "subject_type":"SOURCE_OCCURRENCE","subject_id":"occ-1",
             "author_name_id":"AUN-"+"b"*32,"assertion_kind":"SOURCE_RECORDED",
             "stance":"UNATTRIBUTED","assessment_status":"UNASSESSED",
             "evidence_strength":"UNASSESSED","created_at":"2026-12-13T00:00:00Z"}
        self.assertTrue(list(Draft202012Validator(s).iter_errors(row)))

    def test_attribution_supported_requires_evidence(self):
        s=schema("attribution_assertions.schema.json")
        row={"schema_version":"1.1","attribution_assertion_id":"ATA-"+"a"*32,
             "subject_type":"SOURCE_OCCURRENCE","subject_id":"occ-1",
             "author_name_id":"AUN-"+"b"*32,"assertion_kind":"SOURCE_RECORDED",
             "stance":"ATTRIBUTED_TO","assessment_status":"SUPPORTED",
             "evidence_strength":"STRONG","created_at":"2026-12-13T00:00:00Z"}
        self.assertTrue(list(Draft202012Validator(s).iter_errors(row)))

    def test_candidate_split_requires_two_works(self):
        s=schema("candidate_decisions.schema.json")
        row={"schema_version":"1.1","candidate_decision_id":"CDS-"+"a"*32,
             "candidate_work_id":"candidate-1","outcome":"SPLIT_INTO_MULTIPLE_WORKS",
             "resulting_work_entity_ids":["WKE-"+"b"*32],
             "affected_source_occurrence_ids":["occ-1"],"rationale":"test",
             "reviewer":"reviewer","decision_status":"PROPOSED",
             "decided_at":"2026-12-13T00:00:00Z","created_at":"2026-12-13T00:00:00Z"}
        self.assertTrue(list(Draft202012Validator(s).iter_errors(row)))

    def test_segment_outcome_requires_segment(self):
        s=schema("segmentation_decisions.schema.json")
        row={"schema_version":"1.1","segmentation_decision_id":"SGD-"+"a"*32,
             "source_occurrence_id":"occ-1","outcome":"SEGMENT","rationale":"test",
             "reviewer":"reviewer","decided_at":"2026-12-13T00:00:00Z",
             "created_at":"2026-12-13T00:00:00Z"}
        self.assertTrue(list(Draft202012Validator(s).iter_errors(row)))

    def test_candidate_membership_schema_valid_baseline_edge(self):
        s=schema("candidate_memberships.schema.json")
        row={"schema_version":"1.1","candidate_membership_id":"CBM-"+"a"*32,
             "candidate_work_id":"candidate-1","source_occurrence_id":"occ-1",
             "membership_basis":"V1_BASELINE_IMPORT","membership_status":"CANDIDATE",
             "created_at":"2026-12-13T00:00:00Z"}
        self.assertEqual([], list(Draft202012Validator(s).iter_errors(row)))


    def test_confirmed_author_requires_evidence(self):
        s=schema("author_entities.schema.json")
        row={"schema_version":"1.1","author_entity_id":"AUE-"+"a"*32,
             "preferred_name":"李白","identity_status":"CONFIRMED",
             "created_at":"2026-12-13T00:00:00Z"}
        self.assertTrue(list(Draft202012Validator(s).iter_errors(row)))

    def test_documentary_evidence_requires_source_and_locator(self):
        s=schema("evidence.schema.json")
        row={"schema_version":"1.1","evidence_id":"EVD-"+"a"*32,
             "evidence_type":"PRIMARY_SOURCE","evidence_scope":["WORK_IDENTITY"],
             "created_at":"2026-12-13T00:00:00Z"}
        self.assertTrue(list(Draft202012Validator(s).iter_errors(row)))

    def test_source_specific_membership_requires_occurrence(self):
        s=schema("collection_memberships.schema.json")
        row={"schema_version":"1.1","collection_membership_id":"CLM-"+"a"*32,
             "parent_work_entity_id":"WKE-"+"b"*32,
             "child_work_entity_id":"WKE-"+"c"*32,
             "membership_status":"PROVISIONAL","sequence_scope":"SOURCE_SPECIFIC",
             "created_at":"2026-12-13T00:00:00Z"}
        self.assertTrue(list(Draft202012Validator(s).iter_errors(row)))

    def test_accepted_candidate_membership_requires_decision(self):
        s=schema("candidate_memberships.schema.json")
        row={"schema_version":"1.1","candidate_membership_id":"CBM-"+"a"*32,
             "candidate_work_id":"candidate-1","source_occurrence_id":"occ-1",
             "membership_basis":"MANUAL_REVIEW","membership_status":"ACCEPTED",
             "created_at":"2026-12-13T00:00:00Z"}
        self.assertTrue(list(Draft202012Validator(s).iter_errors(row)))

    def test_work_version_text_link_exactly_one_target(self):
        s=schema("work_version_text_links.schema.json")
        base={"schema_version":"1.1","work_version_text_link_id":"WVL-"+"a"*32,
              "work_version_id":"WKV-"+"b"*32,"link_role":"SOURCE_WITNESS",
              "link_status":"PROVISIONAL","created_at":"2026-12-13T00:00:00Z"}
        both=dict(base,text_version_id="tv-1",text_segment_id="TSG-"+"c"*32)
        self.assertTrue(list(Draft202012Validator(s).iter_errors(both)))
        one=dict(base,text_version_id="tv-1")
        self.assertEqual([], list(Draft202012Validator(s).iter_errors(one)))

if __name__ == "__main__":
    unittest.main(verbosity=2)
