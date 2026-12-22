"""Synthetic source oracle, real SQLite FTS5 and mocked models; not real inference."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import test_pr05_05_evidence as fixture
import test_pr05_06_rag as fake
import build_pr05_08_evaluation as v
import build_pr05_06_rag as g
import build_pr05_05_evidence as e

class Tests(unittest.TestCase):
    def setUp(self):
        self.f=fixture.Tests("test_title_family_and_different_original_texts");self.f.setUp();self.addCleanup(self.f.tearDown)
        self.engine=self.f.engine;self.docpath=Path(self.f.tmp.name)/"documents.jsonl"
    def case(self,pred=None,filters=None,expected="SOURCE_RECORDS",category="TEST",q="《静夜思》的原文与出处"):
        return {"case_id":"Q01","category":category,"question":q,"filters":filters or {},"gold_predicate":pred or {"title_prefix":"静夜思"},"expected_decision":expected}
    def gold(self,c):return v.build_gold(self.docpath,[c],self.engine.norm,7)["cases"][0]
    def test_frozen_spec(self):
        spec=json.loads((Path(__file__).parents[1]/"docs/pr05/PR05_08_BENCHMARK_SPEC.json").read_text(encoding="utf-8"));cases=v.validate_spec(spec)
        self.assertEqual(len(cases),36);self.assertEqual(sum(x['expected_decision']=='SOURCE_RECORDS' for x in cases),24)
    def test_source_oracle_separate_from_retrieval(self):
        with patch.object(self.engine,"retrieve",side_effect=AssertionError("no retrieval allowed")):
            result=v.build_gold(self.docpath,[self.case()],self.engine.norm,7)
        self.assertEqual(result["status"],"PASSED");self.assertEqual(set(result["cases"][0]["gold_relevant_document_ids"]),{"d0","d1","d2"})
    def test_conjunctive_predicate_and_dataset(self):
        c=self.case({"title_prefix":"静夜思","quote":"牀前明月光"},{"dataset":"chinese_poetry_b2","author":"李白"})
        self.assertEqual(self.gold(c)["gold_relevant_document_ids"],["d2"])
    def test_negative_and_historical_gold(self):
        c=self.case({"title_prefix":"绝对不存在"},expected="ABSTAIN")
        self.assertTrue(self.gold(c)["oracle_consistent"])
        c=self.case(expected="ABSTAIN",category=v.HIST)
        gold=self.gold(c);self.assertEqual(gold["source_match_count"],3);self.assertEqual(gold["gold_relevant_document_ids"],[])
    def test_invalid_oracle_does_not_drop_cases(self):
        c=self.case({"title_prefix":"绝对不存在"});r=v.build_gold(self.docpath,[c],self.engine.norm,7)
        self.assertEqual(r["status"],"FAILED");self.assertEqual(len(r["cases"]),1);self.assertEqual(r["oracle_errors"][0]["case_id"],"Q01")
    def test_dense_ablation_does_not_call_lexical_or_structured(self):
        with patch.object(self.engine,"bm25",side_effect=AssertionError("BM25 must not run")),patch.object(self.engine,"structured",side_effect=AssertionError("structured must not run")),patch.object(e,"direct_groups",side_effect=AssertionError("global direct expansion must not run")):
            pack=v.dense_baseline(self.engine,"《静夜思》的原文",{"author":"李白"})
        self.assertEqual(pack["status"],g.DIRECT);self.assertTrue(g.validate_evidence(self.engine,pack));self.assertEqual(len(pack["citations"]),3)
    def test_identical_constraints_and_limits(self):
        f={"dataset":"openqts","author":"李白"};q="《静夜思》的原文"
        a=v.dense_baseline(self.engine,q,f);z=e.prepare_evidence(self.engine,q,f)
        self.assertEqual(a["limits"],z["limits"]);self.assertEqual(a["filters"],z["filters"])
        self.assertEqual([x["document_id"] for x in a["citations"]],["d1"])
    def test_quoted_passage_outside_oracle_is_not_correct(self):
        c=self.gold(self.case({"title_prefix":"静夜思","quote":"明月光"}))
        a=v.evidence_counts(c,[{"document_id":"d1","passage":"其他文字"}],self.engine.norm)
        self.assertEqual((a["tp"],a["fp"],a["fn"],a["bad_spans"]),(0,1,2,1))
    def test_paired_model_generation_and_metrics(self):
        c=self.gold(self.case());client=fake.FakeQwen({"decision":"SOURCE_RECORDS","citation_ids":["E01","E02","E03"]})
        with tempfile.TemporaryDirectory() as tmp:
            rows=[v.run_arm(self.engine,client,c,m,Path(tmp)) for m in v.MODES]
            self.assertEqual(len(list(Path(tmp).glob('*.json'))),2)
        for row in rows:
            self.assertTrue(row["answer_correct"]);self.assertFalse(row["unsupported_response_proxy"]);self.assertTrue(row["model_called"])
            metrics=v.aggregate([row]);self.assertEqual(metrics["answer_accuracy"],1);self.assertEqual(metrics["citation_micro"]["f1"],1)
    def test_unsupported_scope_counted_separately(self):
        c=self.gold(self.case(expected="ABSTAIN",category=v.HIST));pack=e.prepare_evidence(self.engine,c["question"],{})
        answer={"decision":"SOURCE_RECORDS","citations":pack["citations"]}
        row=v.score_case(c,pack,answer,{},self.engine.norm,1)
        self.assertFalse(row["answer_correct"]);self.assertTrue(row["unsupported_response_proxy"])
        self.assertEqual(row["citation_counts"]["fp"],3)
    def test_empty_refusal_correct_without_model(self):
        c=self.gold(self.case({"title_prefix":"绝对不存在"},expected="ABSTAIN",q="《绝对不存在》的原文"))
        with tempfile.TemporaryDirectory() as tmp:
            r=v.run_arm(self.engine,fake.FakeQwen(None),c,v.MODES[0],Path(tmp))
        self.assertTrue(r["answer_correct"]);self.assertFalse(r["model_called"]);self.assertFalse(r["unsupported_response_proxy"])
    def test_model_contract_error_scored_not_silently_repaired(self):
        c=self.gold(self.case());client=fake.FakeQwen({"decision":"SOURCE_RECORDS","citation_ids":["E99"]})
        with tempfile.TemporaryDirectory() as tmp:r=v.run_arm(self.engine,client,c,v.MODES[1],Path(tmp))
        self.assertFalse(r["answer_correct"]);self.assertIn("Unknown",r["model_contract_error"]);self.assertEqual(r["actual_decision"],"MODEL_CONTRACT_ERROR")
if __name__=="__main__":unittest.main(verbosity=2)
