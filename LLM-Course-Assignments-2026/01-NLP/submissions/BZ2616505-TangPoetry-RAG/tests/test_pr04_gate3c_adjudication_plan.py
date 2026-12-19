"""Synthetic test cases for structural review gates and source-bounded plans."""
import importlib.util
import sys
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
spec=importlib.util.spec_from_file_location("gate3c",ROOT/"scripts/build_pr04_gate3c_adjudication_plan.py")
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)

def case():
    return g.make_case("RELATION","r",["alg"],[],3)
def request(c):
    return {"case_id":c["case_id"],"dimension":"WORK_IDENTITY","requested_action":"REQUEST_CONFIRMATION",
            "rationale":"Synthetic documented review procedure","reviewer":"test reviewer","reviewed_at":"2026-12-17T12:00:00Z",
            "claim":"Synthetic claim for test only","claim_supported_by_evidence_ids":["doc"],
            "documentary_source_checked":True,"conflicts_addressed":True,"component_reviewed":True}
def document():
    return {"evidence_type":"SCHOLARLY_EDITION","evidence_scope":["WORK_IDENTITY"],
            "bibliographic_ref":{"title":"Synthetic test edition"},"locator":{"page":1}}

def fixture():
    q=[];d=[];e=[];names=[{"author_name_id":"an","name_as_recorded":"测试作者"}];ats=[];titles=[]
    for i,cid in enumerate(("a","b"),1):
        oid=f"o{i}";rid=f"s{i}";ev=f"e{i}";aid=f"a{i}";tid=f"t{i}"
        m={"source_occurrence_id":oid,"source_record_id":rid,"source_dataset_id":"b1",
           "source_partition_id":"partition1","source_locator":{"json_pointer":f"/{i}"},
           "author_as_recorded":"测试作者","title_as_recorded":"测试题名","sequence_as_recorded":str(i),
           "metadata_scope":"SOURCE_OCCURRENCE","source_verbatim_text_version_id":f"v{i}",
           "source_verbatim_sha256":str(i)*64,"normalized_text_version_id":f"n{i}",
           "attribution_assertion_id":aid,"title_assertion_id":tid,"provenance_evidence_id":ev}
        q.append({"candidate_work_id":cid,"candidate_decision_id":f"d{i}","priority":"LOW","members":[m],"conflict_flags":[]})
        d.append({"candidate_work_id":cid,"candidate_decision_id":f"d{i}","decision_status":"PROPOSED","outcome":"UNRESOLVED",
                  "affected_source_occurrence_ids":[oid],"evidence_ids":[ev]})
        e.append({"evidence_id":ev,"evidence_type":"OTHER","evidence_scope":["SOURCE_PROVENANCE"],"source_record_id":rid})
        ats.append({"attribution_assertion_id":aid,"subject_type":"SOURCE_OCCURRENCE","subject_id":oid,
                    "assertion_kind":"SOURCE_RECORDED","assessment_status":"UNASSESSED","evidence_strength":"UNASSESSED",
                    "author_name_id":"an","evidence_ids":[ev]})
        titles.append({"title_assertion_id":tid,"subject_type":"SOURCE_OCCURRENCE","subject_id":oid,
                       "title_type":"SOURCE_RECORDED","status":"UNASSESSED","title_as_recorded":"测试题名","evidence_ids":[ev]})
    rel=[{"candidate_relation_id":"r","source_candidate_work_id":"a","target_candidate_work_id":"b","status":"PROPOSED",
          "relation_type":"TEXT_VARIANT_CANDIDATE","evidence_ids":["e1","e2"]}]
    comp=[{"component_id":"co","candidate_work_ids":["a","b"],"node_count":2}]
    return q,d,rel,e,comp,names,ats,titles

class Tests(unittest.TestCase):
    def test_algorithm_not_documentary(self):
        c=case();r=request(c)
        out=g.evaluate_request(r,c,{"doc":{"evidence_type":"ALGORITHM","evidence_scope":["WORK_IDENTITY"],"locator":{"page":1},"url":"https://example.com"}})
        self.assertEqual(out["status"],"BLOCKED")
        self.assertIn("SCOPE_MATCHED_LOCATABLE_DOCUMENTARY_EVIDENCE_REQUIRED",out["reasons"])
    def test_wrong_scope(self):
        c=case();doc=document();doc["evidence_scope"]=["AUTHOR_IDENTITY"]
        self.assertEqual(g.evaluate_request(request(c),c,{"doc":doc})["status"],"BLOCKED")
    def test_missing_locator(self):
        c=case();doc=document();doc.pop("locator")
        self.assertEqual(g.evaluate_request(request(c),c,{"doc":doc})["status"],"BLOCKED")
    def test_missing_human(self):
        c=case();r=request(c);r["reviewer"]="algorithm:fake"
        self.assertIn("IDENTIFIED_HUMAN_REVIEWER_REQUIRED",g.evaluate_request(r,c,{"doc":document()})["reasons"])
    def test_component_review_required(self):
        c=case();r=request(c);r["component_reviewed"]=False
        self.assertIn("MULTI_NODE_COMPONENT_REVIEW_REQUIRED",g.evaluate_request(r,c,{"doc":document()})["reasons"])
    def test_no_auto_approval_even_ready(self):
        c=case();out=g.evaluate_request(request(c),c,{"doc":document()})
        self.assertEqual(out["status"],"READY_FOR_HUMAN_APPROVAL_REVIEW")
        self.assertFalse(out["historical_approval"])
    def test_defer_open_review(self):
        c=case();r=request(c);r["requested_action"]="DEFER"
        self.assertEqual(g.evaluate_request(r,c,{})["status"],"DEFERRED")
        r["requested_action"]="OPEN_REVIEW"
        self.assertEqual(g.evaluate_request(r,c,{})["status"],"UNDER_REVIEW")
    def test_unknown_evidence(self):
        c=case();self.assertIn("EVIDENCE_REFERENCE_NOT_FOUND",g.evaluate_request(request(c),c,{})["reasons"])
    def test_conflict_attestation(self):
        c=case();r=request(c);r["conflicts_addressed"]=False
        self.assertIn("CONFLICT_REVIEW_ATTESTATION_REQUIRED",g.evaluate_request(r,c,{"doc":document()})["reasons"])
    def test_candidate_plan_no_auto_merge(self):
        cases,entities,witnesses,relations=g.build_plan(*fixture())
        self.assertEqual(len(cases),4)
        self.assertEqual(len(entities),3)
        self.assertEqual(len(witnesses),2)
        self.assertEqual(len(relations),1)
        self.assertEqual(relations[0]["planned_status"],"PROPOSED")
        self.assertTrue(all(x["planned_entity_status"]=="PROVISIONAL" for x in entities))
        self.assertEqual(len({x["planned_child_work_entity_id"] for x in witnesses}),2)
        self.assertEqual(len({x["planned_parent_collection_id"] for x in witnesses}),1)
        self.assertTrue(all(x["historical_confirmation_readiness"]=="BLOCKED_NO_ELIGIBLE_DOCUMENTARY_EVIDENCE" for x in cases))
    def test_preapproved_candidate_rejected(self):
        args=list(fixture());args[1][0]["decision_status"]="APPROVED"
        with self.assertRaises(ValueError):g.build_plan(*args)
    def test_invalid_author_assertion_rejected(self):
        args=list(fixture());args[6][0]["assessment_status"]="SUPPORTED"
        with self.assertRaises(ValueError):g.build_plan(*args)
    def test_claim_scope_validation(self):
        c=case();r=request(c);r["dimension"]="AUTHOR_IDENTITY"
        self.assertEqual(g.evaluate_request(r,c,{"doc":document()})["status"],"BLOCKED")

if __name__=="__main__":unittest.main(verbosity=2)
