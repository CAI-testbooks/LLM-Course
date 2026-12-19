"""Unit and contract tests for provisional Gate 4 materialization."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from jsonschema import Draft202012Validator, FormatChecker

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import build_pr04_gate4_work_entities as g

AT="2026-12-17T00:00:00Z"

def fixture():
    es=[];ws=[];rs=[]
    def sid(prefix,*key):return g.prior.stable_id(prefix,g.prior.METHOD,*key)
    parent=sid("WKE","SOURCE_COLLECTION","p")
    for i in range(1,4):
        cid=f"candidate-{i}";oid=f"occurrence-{i}";ev=f"evidence-{i}";tv=f"TV-{i}"
        wid=sid("WKE","EXACT_CANDIDATE",cid);vid=sid("WKV","SOURCE_WITNESS",wid,oid)
        es.append({"planned_work_entity_id":wid,"plan_kind":"EXACT_NORMALIZED_CANDIDATE",
                   "planned_work_type":"SINGLE_POEM","planned_entity_status":"PROVISIONAL",
                   "candidate_work_id":cid,"preferred_title_policy":"NO_CANONICAL_TITLE_SELECTION",
                   "source_occurrence_ids":[oid],"evidence_ids":[ev],"identity_scope":"Synthetic candidate boundary",
                   "historical_approval":False})
        ws.append({"candidate_work_id":cid,"source_occurrence_id":oid,"planned_child_work_entity_id":wid,
                   "planned_parent_collection_id":parent,"source_partition_id":"p","source_dataset_id":"B1",
                   "author_as_recorded":"source label","sequence_as_recorded":str(i),
                   "planned_version_type":"SOURCE_ATTESTED","planned_version_status":"PROVISIONAL",
                   "planned_link_role":"SOURCE_WITNESS","planned_link_status":"PROVISIONAL",
                   "planned_membership_status":"PROVISIONAL","planned_sequence_scope":"SOURCE_SPECIFIC",
                   "planned_work_version_id":vid,"planned_work_version_text_link_id":sid("WVL",vid,tv),
                   "planned_collection_membership_id":sid("CLM",parent,wid,oid),
                   "source_verbatim_text_version_id":tv,"normalized_text_version_id":f"N-{i}",
                   "source_verbatim_sha256":str(i)*64,"provenance_evidence_id":ev})
    es.append({"planned_work_entity_id":parent,"plan_kind":"SOURCE_SPECIFIC_COLLECTION",
               "planned_work_type":"POEM_SEQUENCE","planned_entity_status":"PROVISIONAL",
               "source_partition_id":"p","source_dataset_id":"B1","identity_scope":"Source collection only",
               "source_occurrence_ids":[w["source_occurrence_id"] for w in ws],
               "evidence_ids":[w["provenance_evidence_id"] for w in ws],"historical_approval":False})
    for i,j in ((0,1),(1,2)):
        a,b=sorted([es[i]["planned_work_entity_id"],es[j]["planned_work_entity_id"]])
        rs.append({"planned_source_work_entity_id":a,"planned_target_work_entity_id":b,
                   "planned_status":"PROPOSED","planned_relation_type":"POSSIBLE_SAME_WORK",
                   "planned_work_relation_id":sid("WKR","POSSIBLE_SAME_WORK",a,b),
                   "candidate_relation_id":f"r-{i}-{j}","review_case_id":f"case-{i}-{j}",
                   "evidence_ids":[f"evidence-{i+1}",f"evidence-{j+1}"],"historical_approval":False})
    return es,ws,rs

class Tests(unittest.TestCase):
    def test_materialization_counts_and_source_boundaries(self):
        plan=fixture();copy_plan=copy.deepcopy(plan);out,mapping=g.materialize(*plan,AT)
        self.assertEqual(plan,copy_plan)
        self.assertEqual({k:len(v) for k,v in out.items()},{"work_entities":4,"work_versions":3,
            "work_version_text_links":3,"collection_memberships":3,"work_relations":2})
        self.assertTrue(all(r["entity_status"]=="PROVISIONAL" and "preferred_title" not in r and "decision_id" not in r for r in out["work_entities"]))
        self.assertTrue(all(r["version_status"]=="PROVISIONAL" for r in out["work_versions"]))
        self.assertTrue(all(r["membership_status"]=="PROVISIONAL" and r["sequence_scope"]=="SOURCE_SPECIFIC" for r in out["collection_memberships"]))
        self.assertTrue(all(r["status"]=="PROPOSED" for r in out["work_relations"]))
        self.assertEqual(len(mapping),2)
    def test_actual_schemas(self):
        out,_=g.materialize(*fixture(),AT)
        for name,rows in out.items():
            schema=json.loads((ROOT/"schemas/v1.1"/(name+".schema.json")).read_text(encoding="utf-8-sig"))
            validator=Draft202012Validator(schema,format_checker=FormatChecker())
            for row in rows:validator.validate(row)
    def test_link_verbatim_and_hash(self):
        plan=fixture();out,_=g.materialize(*plan,AT)
        for w,v,l in zip(plan[1],out["work_versions"],out["work_version_text_links"]):
            self.assertEqual(v["text_content_hash"],w["source_verbatim_sha256"])
            self.assertEqual(l["text_version_id"],w["source_verbatim_text_version_id"])
            self.assertNotIn("text_segment_id",l)
            self.assertEqual(l["work_version_id"],v["work_version_id"])
            self.assertEqual(v["evidence_ids"],[w["provenance_evidence_id"]])
    def test_relation_id_mapping(self):
        plan=fixture();out,mapping=g.materialize(*plan,AT)
        for p,r,m in zip(plan[2],out["work_relations"],mapping):
            self.assertEqual(r["work_relation_id"],"WRL-"+p["planned_work_relation_id"][4:])
            self.assertEqual(m["planned_work_relation_id"],p["planned_work_relation_id"])
            self.assertEqual(m["candidate_relation_id"],p["candidate_relation_id"])
    def test_no_transitive_edges(self):
        plan=fixture();out,_=g.materialize(*plan,AT)
        a,c=sorted([plan[0][0]["planned_work_entity_id"],plan[0][2]["planned_work_entity_id"]])
        self.assertNotIn((a,c),[(x["source_work_entity_id"],x["target_work_entity_id"]) for x in out["work_relations"]])
    def test_determinism(self):
        self.assertEqual(g.materialize(*fixture(),AT),g.materialize(*fixture(),AT))
    def test_preapproved_entity_rejected(self):
        plan=fixture();plan[0][0]["historical_approval"]=True
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_confirmed_relation_rejected(self):
        plan=fixture();plan[2][0]["planned_status"]="CONFIRMED"
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_wrong_relation_id_rejected(self):
        plan=fixture();plan[2][0]["planned_work_relation_id"]="WKR-"+"0"*32
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_reverse_edge_rejected(self):
        plan=fixture();r=plan[2][0]
        r["planned_source_work_entity_id"],r["planned_target_work_entity_id"]=r["planned_target_work_entity_id"],r["planned_source_work_entity_id"]
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_duplicate_relation_rejected(self):
        plan=fixture();plan[2].append(copy.deepcopy(plan[2][0]))
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_duplicate_source_slot_rejected(self):
        plan=fixture();plan[1][1]["sequence_as_recorded"]=plan[1][0]["sequence_as_recorded"]
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_wrong_candidate_rejected(self):
        plan=fixture();plan[1][0]["candidate_work_id"]="other"
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_non_source_sequence_rejected(self):
        plan=fixture();plan[1][0]["planned_sequence_scope"]="EDITORIAL"
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_normalized_link_rejected(self):
        plan=fixture();w=plan[1][0];w["source_verbatim_text_version_id"]=w["normalized_text_version_id"]
        w["planned_work_version_text_link_id"]=g.prior.stable_id("WVL",g.prior.METHOD,w["planned_work_version_id"],w["source_verbatim_text_version_id"])
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_missing_witness_rejected(self):
        plan=fixture();plan[1].pop()
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_missing_evidence_rejected(self):
        plan=fixture();plan[1][0]["provenance_evidence_id"]="different"
        with self.assertRaises(ValueError):g.materialize(*plan,AT)
    def test_pin_rejects_modified_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.jsonl";p.write_bytes(b"original")
            pins={p.name:g.sha_file(p)}
            self.assertTrue(g.prev.match(Path(d),pins))
            p.write_bytes(b"tampered")
            self.assertFalse(g.prev.match(Path(d),pins))
    def test_export_verified_and_nonoverwriting(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/"pr04_gate4_example";out.mkdir()
            p=out/"one.jsonl";p.write_bytes(b"example")
            g.write_json(out/"gate4_report.json",{"output_artifact_sha256":{p.name:g.sha_file(p)}})
            zip_path=g.export_evidence(out,root/"exports")
            self.assertTrue(zip_path.is_file())
            with self.assertRaises(ValueError):g.export_evidence(out,root/"exports")
            p.write_bytes(b"tampered")
            with self.assertRaises(ValueError):g.export_evidence(out,root/"another")

if __name__=="__main__":unittest.main(verbosity=2)
