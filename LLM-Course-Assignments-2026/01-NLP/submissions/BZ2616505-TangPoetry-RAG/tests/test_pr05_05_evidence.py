"""Synthetic source fixtures + real FTS5; fake dense client; no real model."""
import copy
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
import build_pr05_05_evidence as e

def conv(s):
    return s.translate(str.maketrans("靜牀曉錢無題長詩","静床晓钱无题长诗"))
def doc(i,title,author,text,ds):
    return dict(document_id=f"d{i}",document_kind="SOURCE_WITNESS",historical_approval=False,
                source_dataset_id=ds,source_text=text,source_text_sha256=p.text_hash(text),
                title_as_recorded=title,author_as_recorded=author,
                source_record_id=f"r{i}",source_occurrence_id=f"o{i}",source_verbatim_text_version_id=f"t{i}",
                candidate_work_id=f"w{i}",work_version_id=f"v{i}",provenance_evidence_id=f"e{i}",
                source_record_locator={"volume":i},occurrence_locator={"part":1},candidate_conflict_flags=[],
                work_type="UNKNOWN_COMPOSITE")
def chunk(i,d,start,end):
    s=d["source_text"][start:end]
    return dict(chunk_id=f"c{i}",document_id=d["document_id"],historical_approval=False,
                source_dataset_id=d["source_dataset_id"],source_occurrence_id=d["source_occurrence_id"],
                source_verbatim_text_version_id=d["source_verbatim_text_version_id"],
                candidate_work_id=d["candidate_work_id"],source_text=s,source_text_sha256=p.text_hash(s),
                start_char=start,end_char_exclusive=end,search_text=h.search_text(d,s))
class FakeIndex:
    d=p.DIM
    def __init__(self,n): self.ntotal=n
    def search(self,q,n):
        return np.array([[1.0-i/(self.ntotal+1) for i in range(n)]],dtype=np.float32),np.array([list(range(n))],dtype=np.int64)
class Client:
    def tokenize(self,text): return [1,2,3]
    def embed_tokens(self,groups): return [[1.0]+[0.0]*(p.DIM-1)],[1.0],{}

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        root=Path(self.tmp.name)
        dp=root/"documents.jsonl";cp=root/"chunks.jsonl";hp=root/"hybrid.sqlite3"
        self.docs=[
            doc(0,"靜夜思","李白","牀前看月光，疑是地上霜。","chinese_poetry_b1"),
            doc(1,"靜夜思 唐詩三百首","李白","牀前明月光，疑是地上霜。","openqts"),
            doc(2,"靜夜思 唐詩三百首","李白","牀前明月光，疑是地上霜。","chinese_poetry_b2"),
            doc(3,"江行無題一百首","錢起","孤舟行远水。","openqts"),
            doc(4,"江行無題一百首","錢珝","孤舟行远水。","chinese_poetry_b2"),
            doc(5,"春曉","孟浩然","春眠不觉晓，处处闻啼鸟。","openqts"),
            doc(6,"長詩","甲","甲乙丙丁"*250,"openqts"),
        ]
        chunks=[]
        for d in self.docs:
            if len(d["source_text"])>768:
                chunks.append(chunk(len(chunks),d,0,384))
                chunks.append(chunk(len(chunks),d,384,768))
                chunks.append(chunk(len(chunks),d,768,1000))
            else: chunks.append(chunk(len(chunks),d,0,len(d["source_text"])))
        dp.write_text("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in self.docs),encoding="utf-8")
        cp.write_text("".join(json.dumps(c,ensure_ascii=False)+"\n" for c in chunks),encoding="utf-8")
        s=b.open_db(root/"vectors.sqlite3")
        try:
            b.initialize(s,cp,{"mock":True},len(chunks))
            n=s.execute("SELECT COUNT(*) FROM unique_texts").fetchone()[0]
            h.build_database(hp,dp,s,{"mock":True},conv,(len(self.docs),len(chunks),n))
        finally:s.close()
        self.engine=h.HybridRetriever(hp,FakeIndex(n),Client(),conv)
    def tearDown(self):
        self.engine.close()
        self.tmp.cleanup()
    def run_pack(self,q,filters=None,**kwargs):
        return e.prepare_evidence(self.engine,q,filters,**kwargs)
    def test_title_family_and_different_original_texts(self):
        pack=self.run_pack("李白《静夜思》的不同版本",{"author":"李白"})
        self.assertEqual(pack["status"],"DIRECT_EVIDENCE_RETRIEVED")
        self.assertEqual(pack["selected_citation_count"],3)
        self.assertEqual(pack["evidence_summary"]["distinct_search_normalized_passage_count"],2)
        self.assertEqual({x["source_dataset_id"] for x in pack["citations"]},h.DATASETS)
        self.assertEqual({x["passage"] for x in pack["citations"]},{self.docs[0]["source_text"],self.docs[1]["source_text"]})
    def test_strict_title_is_not_prefix(self):
        pack=self.run_pack("《静夜思》",{"title":"静夜思"})
        self.assertEqual(len(pack["citations"]),1)
        self.assertEqual(pack["citations"][0]["title_as_recorded"],"靜夜思")
    def test_automatic_quote_hint(self):
        pack=self.run_pack("床前明月光出自哪首唐诗？")
        self.assertEqual(pack["query_hints"]["quotes"],["床前明月光"])
        self.assertEqual(len(pack["citations"]),2)
        self.assertTrue(all("牀前明月光" in x["passage"] for x in pack["citations"]))
    def test_strict_quote_filter(self):
        pack=self.run_pack("春眠不觉晓出自哪里？",{"quote":"春眠不觉晓"})
        self.assertEqual(len(pack["citations"]),1)
        self.assertEqual(pack["citations"][0]["author_as_recorded"],"孟浩然")
    def test_recorded_authors_kept_separate(self):
        pack=self.run_pack("《江行无题》的作者归属")
        self.assertEqual(set(pack["evidence_summary"]["recorded_author_names"]),{"钱起","钱珝"})
        self.assertEqual(len(pack["citations"]),2)
        self.assertFalse(pack["historical_adjudication_completed"])
    def test_no_source_abstains(self):
        pack=self.run_pack("《静夜思》",{"author":"不存在"})
        self.assertEqual(pack["status"],"NO_ELIGIBLE_SOURCE")
        self.assertEqual(pack["citations"],[])
    def test_no_direct_abstains(self):
        pack=self.run_pack("《完全不存在的标题》")
        self.assertEqual(pack["status"],"NO_DIRECT_EVIDENCE")
        self.assertEqual(pack["model_context"],[])
    def test_semantic_candidates_not_verified_answer(self):
        pack=self.run_pack("咏月思乡")
        self.assertEqual(pack["status"],"RETRIEVAL_CANDIDATES_ONLY")
        self.assertEqual(pack["generation_policy"],"USE_ONLY_CITED_EVIDENCE_OR_ABSTAIN")
    def test_long_occurrence_not_full_poem(self):
        pack=self.run_pack("《长诗》")
        self.assertGreater(len(pack["citations"]),0)
        self.assertTrue(all(x["passage_scope"]=="VERBATIM_CHUNK" for x in pack["citations"]))
        self.assertLessEqual(pack["selected_passage_characters"],e.TEXT_BUDGET)
    def test_small_budget(self):
        pack=self.run_pack("《静夜思》",max_chars=1)
        self.assertEqual(pack["status"],"EVIDENCE_BUDGET_EXHAUSTED")
        self.assertEqual(pack["citations"],[])
    def test_citation_tampering(self):
        pack=self.run_pack("《静夜思》")
        for field,value in [("passage","伪造"),("author_as_recorded","伪造"),("retrieved_chunk_id","c999"),("citation_id","E99")]:
            x=copy.deepcopy(pack);x["citations"][0][field]=value
            with self.assertRaises(ValueError):e.validate_pack(self.engine,x)
    def test_context_tampering(self):
        pack=self.run_pack("《静夜思》")
        pack["model_context"][0]["passage"]="伪造"
        with self.assertRaises(ValueError):e.validate_pack(self.engine,pack)
    def test_citation_limit_and_determinism(self):
        a=self.run_pack("《静夜思》",max_citations=2)
        b2=self.run_pack("《静夜思》",max_citations=2)
        self.assertEqual(a["citations"],b2["citations"])
        self.assertEqual(len(a["citations"]),2)
        self.assertEqual(a["evidence_summary"]["distinct_search_normalized_passage_count"],2)
    def test_supplement_author_diversity(self):
        # Exercise a direct match beyond the original top retrieved vector.
        base=self.engine.retrieve("《江行无题》",top_k=1)["results"]
        qh=e.hints("《江行无题》",{},self.engine.norm)
        direct=e.direct_groups(self.engine,qh,None)
        pool=e.candidate_pool(base,direct,self.engine,{},100)
        self.assertEqual({x["vector_id"] for x in pool},set(direct))
        self.assertTrue(any(x.get("supplemental_direct_match") for x in pool))

if __name__=="__main__":unittest.main(verbosity=2)
