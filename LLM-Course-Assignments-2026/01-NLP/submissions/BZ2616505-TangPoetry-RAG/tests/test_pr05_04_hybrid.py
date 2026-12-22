"""Synthetic lineage + real SQLite FTS5 tests; no corpus/model needed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import probe_pr05_03_embedding as p
import build_pr05_03b_vector_index as b
import build_pr05_04_hybrid as h

def conv(s): return s.translate(str.maketrans("靜牀曉錢","静床晓钱"))

def doc(i,title,author,text,ds):
    return dict(document_id=f"d{i}",document_kind="SOURCE_WITNESS",historical_approval=False,
                source_dataset_id=ds,source_text=text,source_text_sha256=p.text_hash(text),
                title_as_recorded=title,author_as_recorded=author,
                source_record_id=f"r{i}",source_occurrence_id=f"o{i}",
                source_verbatim_text_version_id=f"t{i}",candidate_work_id=f"w{i}",
                work_version_id=f"v{i}",provenance_evidence_id=f"e{i}",
                source_record_locator={"volume":i},occurrence_locator={"part":1},
                candidate_conflict_flags=[])

def chunk(i,d):
    s=d["source_text"]
    return dict(chunk_id=f"c{i}",document_id=d["document_id"],historical_approval=False,
                source_dataset_id=d["source_dataset_id"],source_occurrence_id=d["source_occurrence_id"],
                source_verbatim_text_version_id=d["source_verbatim_text_version_id"],
                candidate_work_id=d["candidate_work_id"],source_text=s,source_text_sha256=p.text_hash(s),
                start_char=0,end_char_exclusive=len(s),search_text=h.search_text(d,s))

class FakeIndex:
    ntotal=3;d=p.DIM
    def search(self,q,n):
        return np.array([[0.9,0.7,0.1][:n]],dtype=np.float32),np.array([[0,1,2][:n]],dtype=np.int64)
class FakeClient:
    def tokenize(self,s): return [1,2,3]
    def embed_tokens(self,t): return [[1.0]+[0.0]*(p.DIM-1)],[1.0],{}

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        root=Path(self.tmp.name)
        self.docs=root/"documents.jsonl";self.chunks=root/"chunks.jsonl";self.hybrid=root/"hybrid.sqlite3"
        self.records=[doc(0,"靜夜思","李白","床前明月光，疑是地上霜。","openqts"),
                      doc(1,"靜夜思","李白","床前明月光，疑是地上霜。","chinese_poetry_b1"),
                      doc(2,"春曉","孟浩然","春眠不觉晓，处处闻啼鸟。","openqts"),
                      doc(3,"江行無題","錢起","孤舟行远水。","chinese_poetry_b2")]
        self.write()
        self.source=b.open_db(root/"vectors.sqlite3")
        b.initialize(self.source,self.chunks,{"synthetic":True},4)
        self.pins={"test":True}
        self.engine=None
    def write(self):
        self.docs.write_text("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in self.records),encoding="utf-8")
        self.chunks.write_text("".join(json.dumps(chunk(i,d),ensure_ascii=False)+"\n" for i,d in enumerate(self.records)),encoding="utf-8")
    def tearDown(self):
        if self.engine:self.engine.close()
        self.source.close()
        self.tmp.cleanup()
    def init(self):
        counts=h.build_database(self.hybrid,self.docs,self.source,self.pins,conv,(4,4,3))
        self.assertEqual(counts["chunks"],4)
        self.assertEqual(h.check_database(self.hybrid,self.pins,(4,4,3)),counts)
        self.engine=h.HybridRetriever(self.hybrid,FakeIndex(),FakeClient(),conv)
        return self.engine
    def test_normalization_only_search(self):
        self.assertEqual(h.normalize("《靜夜思》！",conv),"静夜思")
        self.assertEqual(h.normalize("Ａ！ B １２",conv),"ab12")
    def test_tokens_safe(self):
        q=h.match_query("静夜 月光","bigram")
        self.assertEqual(len(q.split(" OR ")),2)
        self.assertNotIn('"',h.match_query(h.normalize('x" OR *',conv),"unigram"))
    def test_rrf_and_ties(self):
        got=h.rrf({"a":[1,2],"b":[2,3]})
        self.assertEqual(got[0][0],2)
        self.assertEqual(got[0][2],{"a":2,"b":1})
        with self.assertRaises(ValueError): h.rrf({"a":[1,1]})
    def test_full_witness_expansion(self):
        r=self.init().retrieve("李白《静夜思》原文",top_k=3)
        self.assertEqual(r["results"][0]["vector_id"],0)
        ev=r["results"][0]["witnesses"]
        self.assertEqual({x["source_dataset_id"] for x in ev},{"openqts","chinese_poetry_b1"})
        self.assertEqual(ev[0]["title_as_recorded"],"靜夜思")
        self.assertEqual(ev[0]["excerpt"],"床前明月光，疑是地上霜。")
    def test_strict_source_filter(self):
        e=self.init()
        r=e.retrieve("静夜思",{"title":"静夜思","author":"李白","dataset":"chinese_poetry_b1"},3)
        self.assertEqual(len(r["results"]),1)
        self.assertEqual(r["results"][0]["source_witness_count"],1)
        self.assertEqual(r["results"][0]["witnesses"][0]["source_dataset_id"],"chinese_poetry_b1")
    def test_quote_filter(self):
        e=self.init()
        r=e.retrieve("床前明月光",{"quote":"牀前明月光"},3)
        self.assertEqual([x["vector_id"] for x in r["results"]],[0])
    def test_no_eligible_sources(self):
        r=self.init().retrieve("静夜思",{"author":"不存在的人"},3)
        self.assertEqual(r["results"],[])
        self.assertEqual(r["eligible_vector_count"],0)
    def test_real_bm25(self):
        e=self.init()
        r=e.retrieve("春眠不觉晓",top_k=3,mode="bm25")
        self.assertEqual(r["results"][0]["vector_id"],1)
        self.assertEqual(r["results"][0]["channel_ranks"],{"bm25":1})
    def test_structured_only(self):
        r=self.init().retrieve("《静夜思》",top_k=3,mode="structured")
        self.assertEqual([x["vector_id"] for x in r["results"]],[0])
    def test_document_tampering(self):
        self.records[0]["source_text"]="伪造"; self.write()
        with self.assertRaises(ValueError):
            h.build_database(self.hybrid,self.docs,self.source,self.pins,conv,(4,4,3))
    def test_database_check_releases_connection(self):
        import sqlite3
        from unittest.mock import patch
        h.build_database(self.hybrid,self.docs,self.source,self.pins,conv,(4,4,3))
        for valid in (True,False):
            connection=h.rodb(self.hybrid)
            try:
                with patch.object(h,"rodb",return_value=connection):
                    if valid:
                        h.check_database(self.hybrid,self.pins,(4,4,3))
                    else:
                        with self.assertRaises(ValueError):
                            h.check_database(self.hybrid,{"wrong":True},(4,4,3))
                with self.assertRaises(sqlite3.ProgrammingError):
                    connection.execute("SELECT 1")
            finally:
                connection.close()
    def test_opencc_real(self):
        try: from opencc import OpenCC
        except ImportError: self.skipTest("OpenCC not installed in this test environment")
        self.assertEqual(h.normalize("《靜夜思》",OpenCC("t2s").convert),"静夜思")

if __name__=="__main__": unittest.main(verbosity=2)
