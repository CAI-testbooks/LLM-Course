"""Synthetic, non-historical fixtures. Run before the real data Gate 3A."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gate3", ROOT / "scripts/build_pr04_gate3_review.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
NOW = "2026-12-17T00:00:00Z"
SCHEMAS = Path(os.environ.get("PR04_TEST_SCHEMA_DIR", ROOT / "schemas/v1.1"))

def fixture():
    ct = "测试文本"
    profile = "profile-test"
    cidh = g.sha_text(ct)
    v10 = {k: {} for k in g.V10}
    v11 = {k: {} for k in g.V11}
    for i in (1, 2):
        rid, oid, ds = f"r{i}", f"o{i}", f"dataset{i}"
        raw = f"测试文本。{i}"
        a, title, seq = f"测试作者{i}", f"测试题名{i}", str(i)
        file = f"example{i}.json"
        e = "EVD-" + f"{i:032x}"
        aid = "AUN-" + f"{i:032x}"
        v10["source_datasets"][ds] = {}
        v10["source_records"][rid] = {
            "source_dataset_id": ds, "source_release_id": "test",
            "raw_record_sha256": g.sha_text(rid),
            "source_locator": {"source_file_path": file, "json_pointer": f"/{i}"}
        }
        rawid, normid = f"raw{i}", f"norm{i}"
        v10["source_occurrences"][oid] = {
            "source_occurrence_id": oid, "source_record_id": rid, "candidate_work_id": "c1",
            "text_version_ids": [rawid, normid], "occurrence_kind": "whole_record_poem" if i == 1 else "poem_within_collection_record",
            "occurrence_locator": {"source_sequence_label": seq, "json_pointer": f"/{i}/paragraphs/0"},
            "author_name_as_recorded": a, "title_as_recorded": title,
        }
        for kind, ident, value in (("source_verbatim", rawid, raw), ("match_normalized", normid, ct)):
            v10["text_versions"][ident] = {
                "text_version_id": ident, "version_kind": kind, "source_occurrence_id": oid,
                "text_content": value, "text_sha256": g.sha_text(value),
                "normalization_profile_id": profile if kind == "match_normalized" else None,
                "parent_text_version_id": rawid if kind == "match_normalized" else None,
            }
        v11["author_names"][aid] = {"name_as_recorded": a}
        v11["evidence"][e] = {
            "evidence_id": e, "source_record_id": rid, "content_hash": g.sha_text(rid), "locator": {"json_pointer": f"/{i}"},
            "evidence_type": "OTHER", "evidence_scope": ["SOURCE_PROVENANCE"],
        }
        v11["attribution_assertions"][f"a{i}"] = {
            "attribution_assertion_id": f"a{i}", "subject_type": "SOURCE_OCCURRENCE",
            "subject_id": oid, "source_record_id": rid, "evidence_ids": [e], "assessment_status": "UNASSESSED",
            "evidence_strength": "UNASSESSED", "assertion_kind": "SOURCE_RECORDED", "author_name_id": aid,
        }
        v11["title_assertions"][f"t{i}"] = {
            "title_assertion_id": f"t{i}", "subject_type": "SOURCE_OCCURRENCE", "subject_id": oid,
            "source_record_id": rid, "evidence_ids": [e], "status": "UNASSESSED",
            "title_type": "SOURCE_RECORDED", "title_as_recorded": title,
        }
    v10["work_candidates"]["c1"] = {
        "candidate_status": "unverified", "historical_identity_confirmed": False, "resolved_work_id": None,
        "source_occurrence_ids": ["o1", "o2"], "normalized_text": ct, "normalized_text_sha256": cidh,
        "normalization_profile_id": profile, "source_partition_ids": ["dataset1@test:example1.json", "dataset2@test:example2.json"],
        "source_record_ids": ["r1", "r2"], "source_dataset_ids": ["dataset1", "dataset2"],
        "author_names_as_recorded": ["测试作者1", "测试作者2"], "title_variants_as_recorded": ["测试题名1", "测试题名2"],
        "conflict_flags": ["AUTHOR_METADATA_CONFLICT", "CROSS_SEQUENCE_ALIGNMENT", "TITLE_VARIANT", "TEXT_VARIANT"],
        "review": {"priority": "HIGH"},
    }
    return v10, v11

class Gate3Tests(unittest.TestCase):
    def test_proposed_not_approved(self):
        v10,v11=fixture()
        initial=copy.deepcopy((v10,v11))
        q,d,e,s=g.prepare_review(v10,v11,NOW)
        self.assertEqual((v10,v11), initial)
        self.assertEqual(len(q),1)
        self.assertEqual(q[0]["priority"],"HIGH")
        self.assertEqual(d[0]["outcome"],"UNRESOLVED")
        self.assertEqual(d[0]["decision_status"],"PROPOSED")
        self.assertNotIn("resulting_work_entity_ids", d[0])
        self.assertEqual(e[0]["evidence_type"],"ALGORITHM")
        self.assertEqual(len(d[0]["evidence_ids"]),3)
        self.assertEqual(s["pairwise_edges"],1)
        self.assertEqual(q[0]["members"][1]["metadata_scope"],"COLLECTION_INHERITED")
        self.assertEqual(g.prepare_review(v10,v11,NOW),(q,d,e,s))
    def test_generated_rows_validate_against_existing_schemas(self):
        from jsonschema import Draft202012Validator, FormatChecker
        v10,v11=fixture()
        _,decisions,evidence,_=g.prepare_review(v10,v11,NOW)
        for filename,rows in (("candidate_decisions.schema.json", decisions),("evidence.schema.json",evidence)):
            schema=json.loads((SCHEMAS/filename).read_text(encoding="utf-8-sig"))
            for row in rows:
                Draft202012Validator(schema, format_checker=FormatChecker()).validate(row)
    def test_tampered_text(self):
        v10,v11=fixture()
        v10["text_versions"]["norm1"]["text_content"]="Different"
        with self.assertRaisesRegex(ValueError,"TextVersion identity/hash"):
            g.prepare_review(v10,v11,NOW)
    def test_wrong_candidate_membership(self):
        v10,v11=fixture()
        v10["work_candidates"]["c1"]["source_occurrence_ids"]=["o2"]
        with self.assertRaisesRegex(ValueError,"Candidate/member"):
            g.prepare_review(v10,v11,NOW)
    def test_forged_author_confirmation(self):
        v10,v11=fixture()
        v11["attribution_assertions"]["a1"]["assessment_status"]="SUPPORTED"
        with self.assertRaisesRegex(ValueError,"assertion status"):
            g.prepare_review(v10,v11,NOW)
    def test_conflict_flags_must_be_recomputed(self):
        v10,v11=fixture()
        v10["work_candidates"]["c1"]["conflict_flags"].remove("AUTHOR_METADATA_CONFLICT")
        with self.assertRaisesRegex(ValueError,"conflict flags"):
            g.prepare_review(v10,v11,NOW)
    def test_wrong_evidence_link(self):
        v10,v11=fixture()
        v11["title_assertions"]["t1"]["evidence_ids"]=["EVD-"+"2".zfill(32)]
        with self.assertRaisesRegex(ValueError,"evidence/record link"):
            g.prepare_review(v10,v11,NOW)
    def test_manifest_and_exact_file_match(self):
        m=g.verify_manifest(g.read_json(ROOT/"docs/pr04/PR03_ACCEPTED_ARTIFACT_MANIFEST.json"))
        self.assertEqual(len(m),11)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            path=p/"test.jsonl"
            path.write_bytes(b"{}\n")
            spec={"test.jsonl":{"sha256":g.sha_file(path),"bytes":3,"records":1}}
            self.assertTrue(g.matches(p,spec,["test"]))
            path.write_bytes(b"[]\n")
            self.assertFalse(g.matches(p,spec,["test"]))
            with self.assertRaises(ValueError):
                g.select_baseline(p,p,"test","",spec,["test"])
    def test_duplicate_identifiers(self):
        with self.assertRaises(ValueError):
            g.index([{"id":"1"},{"id":"1"}],"id")
    def test_evidence_is_not_independent(self):
        v10,v11=fixture()
        _,_,es,_=g.prepare_review(v10,v11,NOW)
        self.assertIn("not a new independent",es[0]["independence_note"])
        self.assertEqual(es[0]["content_hash"],v10["work_candidates"]["c1"]["normalized_text_sha256"])

if __name__=="__main__":
    unittest.main(verbosity=2)
