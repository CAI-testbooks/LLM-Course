"""Synthetic unit tests; not actual source-data validation."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("g3b",ROOT/"scripts/audit_pr04_gate3b_text_alignment.py")
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)

def fixture():
    raw="測試，\n甲。"; norm=g.match_normalize(raw)
    m={"source_occurrence_id":"o","source_verbatim_text_version_id":"r","normalized_text_version_id":"n",
       "source_verbatim_sha256":g.sha_text(raw),"source_dataset_id":g.B1,"author_as_recorded":"錢起",
       "sequence_as_recorded":"1","source_partition_id":"p","provenance_evidence_id":"e"}
    q=[{"candidate_work_id":"c","source_occurrence_count":1,"normalized_text_sha256":g.sha_text(norm),"members":[m]}]
    v=[{"text_version_id":"r","text_content":raw,"text_sha256":g.sha_text(raw),"source_occurrence_id":"o","version_kind":"source_verbatim"},
       {"text_version_id":"n","text_content":norm,"text_sha256":g.sha_text(norm),"source_occurrence_id":"o","version_kind":"match_normalized","parent_text_version_id":"r"}]
    return q,v

class Tests(unittest.TestCase):
    def test_raw_exact(self):
        self.assertEqual(g.raw_category("甲。","甲。"),"RAW_IDENTICAL")
    def test_whitespace(self):
        self.assertEqual(g.raw_category("甲，\n乙。","甲，乙。"),"WHITESPACE_ONLY")
    def test_punctuation(self):
        self.assertEqual(g.raw_category("甲，乙。","甲乙"),"PUNCTUATION_OR_WHITESPACE")
    def test_nfkc(self):
        self.assertEqual(g.raw_category("Ａ","A"),"NFKC_PUNCTUATION_WHITESPACE_EQUIVALENT")
    def test_transcription_difference(self):
        self.assertEqual(g.raw_category("甲乙","甲丙"),"NORMALIZED_CHAR_SEQUENCE_DIFFERS")
        self.assertNotEqual(g.match_normalize("錢"),g.match_normalize("钱"))
    def test_distance(self):
        for x,y,d in [("甲乙","甲丙",1),("abc","ab",1),("","ab",2),("kitten","sitting",3),("","",0),("甲乙","甲乙",0)]:
            self.assertEqual(g.edit_distance(x,y),d)
            self.assertEqual(g.edit_distance(y,x),d)
    def test_verified_lineage(self):
        q,v=fixture()
        slots,c=g.validated_members(q,g.version_index(v))
        self.assertEqual(len(slots),1)
        item=c["c"][0]
        self.assertEqual(g.comparison(item,item)["normalized_edit_distance"],0)
    def test_hash_tampering(self):
        q,v=fixture()
        v[0]["text_content"]="tampered"
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            g.version_index(v)
    def test_invalid_normalization(self):
        q,v=fixture()
        v[1]["text_content"]="different";v[1]["text_sha256"]=g.sha_text("different")
        q[0]["normalized_text_sha256"]=g.sha_text("different")
        with self.assertRaisesRegex(ValueError,"Normalization/hash"):
            g.validated_members(q,g.version_index(v))
    def test_components(self):
        self.assertEqual(g.components([("a","b"),("c","d"),("d","e")]),(5,{"2":1,"3":1}))
        with self.assertRaises(ValueError):g.components([("a","a")])

if __name__=="__main__":unittest.main(verbosity=2)
