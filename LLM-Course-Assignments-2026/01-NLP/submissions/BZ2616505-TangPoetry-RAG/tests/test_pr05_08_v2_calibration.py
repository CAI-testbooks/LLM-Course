"""Synthetic source-only calibration tests; no full corpus or inference."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import calibrate_pr05_08_v2 as c
import build_pr05_08_evaluation as v

def norm(s):
    return "".join(ch for ch in s if ch.isalnum())

def row(did, title, author, body, ds="openqts"):
    return {"document_id": did, "source_occurrence_id": did, "source_dataset_id":ds,
            "title_as_recorded":title, "author_as_recorded":author, "source_text":body,
            "source_text_sha256":hashlib.sha256(body.encode("utf-8")).hexdigest(), "historical_approval":False}

class Tests(unittest.TestCase):
    def setUp(self):
        repo = Path(__file__).resolve().parents[1]
        specpath = repo / "docs/pr05/PR05_08_BENCHMARK_SPEC.json"
        # Optional sibling fixture only in the development packaging workspace.
        if not specpath.exists():
            specpath = repo.parent / "pr05_08_bundle/docs/pr05/PR05_08_BENCHMARK_SPEC.json"
        self.spec = json.loads(specpath.read_text(encoding="utf-8"))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.docs = Path(self.temp.name) / "docs.jsonl"
        self.rows = [
            row("q10", "送杜少府之任蜀州", "王勃", "海内存知已，天涯若比邻。"),
            row("q16", "辋川集 竹里馆", "王维", "独坐幽篁里，弹琴复长啸。"),
            row("q18", "辋川集 鹿柴", "王维", "空山不见人，但闻人语响。"),
            row("q21", "凉州词", "王翰", "蒲萄美酒夜光杯，欲饮琵琶马上催。", "chinese_poetry_b2"),
        ]
    def found(self, rows=None):
        rows = self.rows if rows is None else rows
        self.docs.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
        return c.collect_source_candidates(self.docs, norm, len(rows))
    def test_exactly_five_changes_and_fixed_categories(self):
        audit = {}
        result = c.calibrate(self.spec, self.found(), norm, audit)
        self.assertEqual({x["case_id"] for x in audit["changes"]}, c.ALLOWED)
        self.assertEqual(len(v.validate_spec(result)), 36)
        self.assertEqual(result["benchmark_version"], "pr05-08-fixed-source-oracle-36-v2")
        for x, y in zip(result["cases"], self.spec["cases"]):
            self.assertEqual(x["filters"], y["filters"])
            self.assertEqual(x["expected_decision"], y["expected_decision"])
            if x["case_id"] not in c.ALLOWED:self.assertEqual(x, y)
    def test_paired_contradictory_control(self):
        result = c.calibrate(self.spec, self.found(), norm, {})["cases"]
        self.assertEqual(result[9]["gold_predicate"], result[30]["gold_predicate"])
        self.assertEqual(result[30]["filters"], {"author":"孟郊"})
        self.assertEqual(result[30]["expected_decision"], "ABSTAIN")
    def test_source_title_not_guessed(self):
        result = c.calibrate(self.spec, self.found(), norm, {})["cases"]
        self.assertEqual(result[15]["gold_predicate"]["title_prefix"], "辋川集 竹里馆")
        self.assertEqual(result[17]["gold_predicate"]["title_prefix"], "辋川集 鹿柴")
    def test_dataset_and_author_filters_do_not_relax(self):
        rows = self.rows[:3] + [row("different", "凉州词", "王翰", "蒲萄美酒夜光杯。", "openqts")]
        found = self.found(rows)
        self.assertTrue(found["diagnostic_only"]["Q21"])
        with self.assertRaisesRegex(ValueError, "Q21"):
            c.calibrate(self.spec, found, norm, {})
    def test_wrong_author_control_not_false_negative(self):
        rows = self.rows + [row("control", "另一题", "孟郊", "海内存知已，天涯若比邻。")]
        with self.assertRaisesRegex(ValueError, "Q10"):
            c.calibrate(self.spec, self.found(rows), norm, {})
    def test_no_invented_source_matches(self):
        found = self.found(self.rows[:2] + self.rows[3:])
        with self.assertRaisesRegex(ValueError, "Q18"):
            c.calibrate(self.spec, found, norm, {})
    def test_duplicate_or_tampered_source_rejected(self):
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.found(self.rows + [self.rows[0]])
        bad=dict(self.rows[0]);bad["source_text"]="changed"
        with self.assertRaisesRegex(ValueError,"hash"):
            self.found([bad]+self.rows[1:])
    def test_v1_spec_not_mutated_and_deterministic(self):
        old = json.dumps(self.spec, sort_keys=True)
        a = c.calibrate(self.spec, self.found(), norm, {})
        z = c.calibrate(self.spec, self.found(list(reversed(self.rows))), norm, {})
        self.assertEqual(a,z)
        self.assertEqual(old, json.dumps(self.spec, sort_keys=True))
if __name__ == "__main__":
    unittest.main(verbosity=2)
