"""Small deterministic synthetic tests; no real model or real corpus required."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import probe_pr05_03_embedding as p
import build_pr05_03b_vector_index as b


def fixture(i,s):
    raw="原文"+str(i)
    return dict(chunk_id=f"c{i}", document_id=f"d{i}",source_dataset_id="openqts",
                source_occurrence_id=f"o{i}",source_verbatim_text_version_id=f"t{i}",
                candidate_work_id=f"w{i}",start_char=0,end_char_exclusive=len(raw),
                source_text_sha256=p.text_hash(raw),source_text=raw,
                search_text=s,historical_approval=False)


def vec(i=0):
    return [float(k==i) for k in range(p.DIM)]


class FakeClient:
    def __init__(self):
        self.seen=[]
    def tokenize(self,text):
        self.seen.append(text)
        return [0,2,3]
    def embed_tokens(self,groups):
        return [vec(i % p.DIM) for i in range(len(groups))], [1.0]*len(groups), {}


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.dir=Path(self.tmp.name)
        self.cp=self.dir/"chunks.jsonl"
        self.records=[fixture(0,"同一检索文本"),fixture(1,"其他检索文本"),
                      fixture(2,"同一检索文本")]
        self.write_rows()
        self.c=b.open_db(self.dir/b.DB)
        self.pins={"schema":b.SCHEMA,"mock":True}
    def tearDown(self):
        self.c.close()
        self.tmp.cleanup()
    def write_rows(self):
        self.cp.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in self.records),encoding="utf-8")
    def init(self):
        self.assertTrue(b.initialize(self.c,self.cp,self.pins,len(self.records)))
    def test_exact_reuse_not_source_merge(self):
        self.init()
        self.assertEqual(b.verify_mapping(self.c,self.cp,3),(3,2))
        self.assertEqual(self.c.execute("SELECT vector_id FROM chunks ORDER BY source_row_zero_based").fetchall(),[(0,),(1,),(0,)])
        self.assertEqual(b.count(self.c,"chunks"),3)
    def test_resume_only_missing(self):
        self.init()
        b.save_batch(self.c,[{"vector_id":0,"tokens":[1,2]}],[vec()])
        self.c.close()
        self.c=b.open_db(self.dir/b.DB)
        self.assertFalse(b.initialize(self.c,self.cp,self.pins,3))
        self.assertEqual(b.audit_vectors(self.c)["unique_vectors_verified"],1)
        old=self.c.execute("SELECT embedding FROM unique_texts WHERE vector_id=0").fetchone()
        client=FakeClient()
        summary=b.embed_pending(self.c,client,self.dir,0)
        self.assertEqual(summary["resumed_vectors"],1)
        self.assertEqual(client.seen,["其他检索文本"])
        self.assertEqual(b.get_state(self.c),(2,2))
        self.assertEqual(old,self.c.execute("SELECT embedding FROM unique_texts WHERE vector_id=0").fetchone())
        self.assertEqual(b.audit_vectors(self.c,True)["unique_vectors_verified"],2)
    def test_checkpoint_pins_changed(self):
        self.init()
        with self.assertRaises(ValueError): b.initialize(self.c,self.cp,{"schema":"other"},3)
    def test_ingestion_rollback(self):
        self.records[2]["chunk_id"]=self.records[0]["chunk_id"]
        self.write_rows()
        import sqlite3
        with self.assertRaises(sqlite3.IntegrityError): self.init()
        self.assertEqual(b.count(self.c,"chunks"),0)
        self.assertEqual(b.count(self.c,"unique_texts"),0)
        self.assertEqual(b.count(self.c,"metadata"),0)
    def test_batch_rollback_and_no_overwrite(self):
        self.init()
        b.save_batch(self.c,[{"vector_id":0,"tokens":[1]}],[vec()])
        with self.assertRaises(ValueError):
            b.save_batch(self.c,[{"vector_id":1,"tokens":[1]},{"vector_id":0,"tokens":[1]}],[vec(1),vec(2)])
        self.assertEqual(b.get_state(self.c),(2,1))
        stored=self.c.execute("SELECT embedding FROM unique_texts WHERE vector_id=0").fetchone()[0]
        self.assertEqual(stored,b.PACK.pack(*vec()))
    def test_tampered_mapping(self):
        self.init()
        with self.c: self.c.execute("UPDATE chunks SET vector_id=1 WHERE source_row_zero_based=2")
        with self.assertRaises(ValueError): b.verify_mapping(self.c,self.cp,3)
    def test_tampered_vector(self):
        self.init()
        b.save_batch(self.c,[{"vector_id":0,"tokens":[1]}],[vec()])
        with self.c: self.c.execute("UPDATE unique_texts SET embedding=? WHERE vector_id=0",(b.PACK.pack(*vec(1)),))
        with self.assertRaises(ValueError): b.audit_vectors(self.c)
    def test_overlong_rejected(self):
        self.init()
        c=FakeClient()
        c.tokenize=lambda s:[1]*(p.TOKEN_LIMIT+1)
        with self.assertRaises(ValueError): b.embed_pending(self.c,c,self.dir)
        self.assertEqual(b.get_state(self.c),(2,0))
    def test_source_text_hash_and_approval(self):
        self.records[0]["source_text"]="bad"
        with self.assertRaises(ValueError): b.source_record(self.records[0])
        self.records[0]=fixture(0,"x")
        self.records[0]["historical_approval"]=True
        with self.assertRaises(ValueError): b.source_record(self.records[0])
    def test_faiss_real_small_index(self):
        # This test runs on the target machine after installing the pinned dependencies.
        try:
            import faiss
            import numpy as np
        except ImportError:
            self.skipTest("FAISS/numpy not installed in this test environment")
        self.init()
        b.save_batch(self.c,[{"vector_id":0,"tokens":[1]},{"vector_id":1,"tokens":[2]}],[vec(),vec(1)])
        report=b.export_faiss(self.c,self.dir,np,faiss)
        self.assertEqual(report["ntotal"],2)
        self.assertEqual(report["reconstructed_vectors_verified"],2)
        self.assertEqual(report["self_id_in_top5"],2)

if __name__=="__main__":
    unittest.main(verbosity=2)
