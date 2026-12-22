"""Synthetic unit tests for input budgeting and embedding response validation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import probe_pr05_03_embedding as p

class Tests(unittest.TestCase):
    def vec(self):
        return [1.0]+[0.0]*(p.DIM-1)
    def test_norm_dim(self):
        self.assertEqual(p.validate_vector(self.vec()),1.0)
        for bad in ([1.0], [0.0]*p.DIM, [float("nan")]*p.DIM):
            with self.assertRaises(ValueError): p.validate_vector(bad)
    def test_cosine(self):
        v=self.vec()
        self.assertAlmostEqual(p.cosine(v,v),1.0)
        self.assertAlmostEqual(p.cosine(v,[0.0,1.0]+[0.0]*(p.DIM-2)),0.0)
    def test_batches_budget(self):
        items=[{"tokens":[1]*n} for n in (1000,1000,1000,48)]
        groups=list(p.batches(items))
        self.assertEqual([len(g) for g in groups],[2,2])
        self.assertTrue(all(sum(len(r["tokens"]) for r in g)<=p.BATCH_TOKENS for g in groups))
    def test_overlong_rejected(self):
        with self.assertRaises(ValueError):
            list(p.batches([{"tokens":[0]*(p.TOKEN_LIMIT+1)}]))
    def test_sample_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"chunks.jsonl"
            path.write_text("".join(json.dumps({"search_text":"x"*(i+1),"chunk_id":str(i)})+"\n"
                                    for i in range(20)),encoding="utf-8")
            sample=p.choose_sample(path,20,4,3)
            ids=[r["source_row_zero_based"] for r in sample]
            self.assertEqual(ids,sorted(set(ids)))
            self.assertEqual(ids[0],0)
            self.assertTrue({17,18,19}<=set(ids))
    def test_response_order_and_token_count(self):
        c=p.LocalEmbeddingClient("http://127.0.0.1:8082")
        v=self.vec()
        c.request=lambda *a,**k: {"data":[{"index":1,"embedding":v},{"index":0,"embedding":v}],
                                 "usage":{"prompt_tokens":4}}
        result,norms,usage=c.embed_tokens([[0,2],[0,2]])
        self.assertEqual(len(result),2);self.assertEqual(norms,[1.0,1.0])
        with self.assertRaises(ValueError): c.embed_tokens([[0,2],[0,1,2]])
    def test_duplicate_indices_rejected(self):
        c=p.LocalEmbeddingClient("http://127.0.0.1:8082")
        c.request=lambda *a,**k: {"data":[{"index":0,"embedding":self.vec()},{"index":0,"embedding":self.vec()}],
                                 "usage":{"prompt_tokens":4}}
        with self.assertRaises(ValueError): c.embed_tokens([[0,2],[0,2]])

if __name__=="__main__":
    unittest.main(verbosity=2)
