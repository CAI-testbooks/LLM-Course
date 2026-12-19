"""Isolated synthetic tests; the runner separately validates real accepted data."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
spec=importlib.util.spec_from_file_location("gate3b04",ROOT/"scripts/build_pr04_gate3b04_candidate_relations.py")
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
SCHEMAS=Path(os.environ.get("PR04_TEST_SCHEMA_DIR",ROOT/"schemas/v1.1"))
NOW="2026-12-17T00:00:00Z"

def fixture():
    queue=[];decisions=[];evidence=[]
    for i,(cid,ds) in enumerate([("a","chinese_poetry_b1"),("b","chinese_poetry_b2")],1):
        prov="EVD-"+f"{i:032x}";alg="EVD-"+f"{i+10:032x}";oid=f"o{i}";rid=f"r{i}"
        n_hash=g.text_audit.sha_text(f"example{i}")
        m={"source_occurrence_id":oid,"source_record_id":rid,"source_dataset_id":ds,
           "author_as_recorded":"錢起","sequence_as_recorded":"1","source_verbatim_text_version_id":f"v{i}",
           "provenance_evidence_id":prov}
        queue.append({"candidate_work_id":cid,"candidate_decision_id":f"d{i}","algorithm_evidence_id":alg,
                      "normalized_text_sha256":n_hash,"members":[m],"conflict_flags":[]})
        decisions.append({"candidate_work_id":cid,"candidate_decision_id":f"d{i}","decision_status":"PROPOSED",
                          "outcome":"UNRESOLVED","affected_source_occurrence_ids":[oid]})
        evidence.extend([{"evidence_id":prov,"evidence_type":"OTHER","source_record_id":rid},
                         {"evidence_id":alg,"evidence_type":"ALGORITHM","content_hash":n_hash}])
    pair={"left_candidate_work_id":"a","right_candidate_work_id":"b",
          "left_source_occurrence_id":"o1","right_source_occurrence_id":"o2",
          "left_dataset":"chinese_poetry_b1","right_dataset":"chinese_poetry_b2",
          "left_author_as_recorded":"錢起","right_author_as_recorded":"錢起",
          "left_sequence_as_recorded":"1","right_sequence_as_recorded":"1",
          "left_raw_version_id":"v1","right_raw_version_id":"v2",
          "left_provenance_evidence_id":"EVD-"+"1".zfill(32),"right_provenance_evidence_id":"EVD-"+"2".zfill(32),
          "raw_difference_category":"NORMALIZED_CHAR_SEQUENCE_DIFFERS","left_normalized_length":20,
          "right_normalized_length":20,"normalized_edit_distance":1,"normalized_similarity":0.95}
    proposals=[{"left_candidate_work_id":"a","right_candidate_work_id":"b","proposal_class":"SAME_RECORDED_AUTHOR_AND_SEQUENCE_REVIEW_ONLY",
                "review_status":"PENDING","pair_count":1,"minimum_normalized_edit_distance":1,
                "maximum_normalized_similarity":0.95,"supporting_pair_comparisons":[pair]}]
    return queue,decisions,evidence,proposals

class Tests(unittest.TestCase):
    def test_proposed_relation_and_evidence(self):
        fixture_data=fixture()
        before=copy.deepcopy(fixture_data)
        rel,ev,review=g.verify_and_build(*fixture_data,NOW)
        self.assertEqual(before,fixture_data)
        self.assertEqual(rel[0]["status"],"PROPOSED")
        self.assertEqual(rel[0]["relation_type"],"TEXT_VARIANT_CANDIDATE")
        self.assertEqual(ev[0]["evidence_type"],"ALGORITHM")
        self.assertEqual(len(rel[0]["evidence_ids"]),5)
        self.assertEqual(g.canonical_hash(review[0]["payload"]),ev[0]["content_hash"])
        self.assertEqual(review[0]["review_status"],"PENDING")
        self.assertEqual(g.verify_and_build(*fixture_data,NOW),(rel,ev,review))
    def test_real_schemas(self):
        from jsonschema import Draft202012Validator,FormatChecker
        rs,es,_=g.verify_and_build(*fixture(),NOW)
        for name,rows in [("candidate_relations.schema.json",rs),("evidence.schema.json",es)]:
            schema=json.loads((SCHEMAS/name).read_text(encoding="utf-8-sig"))
            validator=Draft202012Validator(schema,format_checker=FormatChecker())
            for row in rows:validator.validate(row)
    def test_bad_source_metadata(self):
        q,d,e,p=fixture()
        p[0]["supporting_pair_comparisons"][0]["left_sequence_as_recorded"]="8"
        with self.assertRaisesRegex(ValueError,"metadata mismatch"):g.verify_and_build(q,d,e,p,NOW)
    def test_bad_evidence(self):
        q,d,e,p=fixture();e[0]["source_record_id"]="other"
        with self.assertRaisesRegex(ValueError,"Invalid source evidence"):g.verify_and_build(q,d,e,p,NOW)
    def test_bad_distance(self):
        q,d,e,p=fixture();p[0]["supporting_pair_comparisons"][0]["normalized_edit_distance"]=2
        with self.assertRaisesRegex(ValueError,"Distance/similarity"):g.verify_and_build(q,d,e,p,NOW)
    def test_invalid_aggregate(self):
        q,d,e,p=fixture();p[0]["maximum_normalized_similarity"]=1.0
        with self.assertRaisesRegex(ValueError,"aggregate mismatch"):g.verify_and_build(q,d,e,p,NOW)
    def test_duplicate_relation(self):
        q,d,e,p=fixture();p.append(copy.deepcopy(p[0]))
        with self.assertRaisesRegex(ValueError,"Duplicate relation"):g.verify_and_build(q,d,e,p,NOW)
    def test_no_approved_decisions(self):
        q,d,e,p=fixture();d[0]["decision_status"]="APPROVED"
        with self.assertRaisesRegex(ValueError,"preapproved"):g.verify_and_build(q,d,e,p,NOW)
    def test_no_self_or_reverse_relation(self):
        for edge in [("a","a"),("b","a")]:
            with self.assertRaises(ValueError):g.graph_components([edge])
    def test_component_no_transitive_edge(self):
        keys=[("a","b"),("b","c"),("d","e")]
        comp=g.graph_components(keys)
        self.assertEqual(comp["a"],comp["c"])
        self.assertEqual(comp["a"]["node_count"],3)
        self.assertNotEqual(comp["a"],comp["d"])
        self.assertEqual(len(keys),3)
        self.assertNotIn(("a","c"),keys)
    def test_noncanonical_evidence_hash(self):
        self.assertEqual(g.canonical_hash({"b":2,"a":1}),g.canonical_hash({"a":1,"b":2}))
        self.assertNotEqual(g.canonical_hash({"a":1,"b":2}),g.canonical_hash({"a":1,"b":3}))

if __name__=="__main__":unittest.main(verbosity=2)
