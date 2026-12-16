from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.import_sources_v1 import make_candidate, normalize_match_text, source_json_files, source_record_id
from scripts.v1_schema import load_validators, validate_object

ROOT = Path(__file__).resolve().parents[1]
B1_DIR = ROOT / "data/raw/chinese-poetry/全唐诗"
B2_DIR = ROOT / "data/raw/chinese-poetry/御定全唐詩/json"
REGRESSION_FILES = [
    B1_DIR / "poet.tang.12000.json",
    B1_DIR / "poet.tang.40000.json",
    B2_DIR / "239.json",
    B2_DIR / "712.json",
]


class V1ImporterUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validators = load_validators(ROOT / "schemas")

    def test_match_normalization_is_narrow_and_deterministic(self):
        self.assertEqual(normalize_match_text("Ａ，B\nC！"), "ABC")
        self.assertEqual(normalize_match_text("繁體與简体"), "繁體與简体")

    def test_candidate_object_conforms_to_v1_schema(self):
        members = [
            {
                "source_occurrence_id": "OCC-1",
                "source_record_id": "REC-1",
                "source_dataset_id": "chinese_poetry_b1",
                "source_partition_id": "B1:part-1",
                "author_name_as_recorded": "李白",
                "title_as_recorded": "靜夜思",
                "source_sequence_label": "1",
                "raw_text_sha256": "a" * 64,
            },
            {
                "source_occurrence_id": "OCC-2",
                "source_record_id": "REC-2",
                "source_dataset_id": "chinese_poetry_b2",
                "source_partition_id": "B2:part-2",
                "author_name_as_recorded": "李白",
                "title_as_recorded": "靜夜思",
                "source_sequence_label": "1",
                "raw_text_sha256": "a" * 64,
            },
        ]
        candidate = make_candidate("床前明月光", members, "2026-12-13T00:00:00Z")
        errors = validate_object(self.validators["work_candidates"], candidate)
        self.assertEqual(errors, [])
        self.assertFalse(candidate["historical_identity_confirmed"])
        self.assertEqual(len(candidate["source_partition_ids"]), 2)


    def test_source_record_id_remains_unique_when_native_id_repeats(self):
        first = source_record_id("b1", "release", "poet.tang.12000.json", "duplicate-id", 10)
        second = source_record_id("b1", "release", "poet.tang.12000.json", "duplicate-id", 11)
        self.assertNotEqual(first, second)

    def test_source_file_filters_exclude_non_poem_json(self):
        with tempfile.TemporaryDirectory(prefix="tangpoetry-source-filter-") as temp_dir:
            root = Path(temp_dir)
            b1 = root / "b1"
            b2 = root / "b2"
            b1.mkdir()
            b2.mkdir()
            (b1 / "poet.tang.12000.json").write_text("[]", encoding="utf-8")
            (b1 / "authors.tang.json").write_text("[]", encoding="utf-8")
            (b2 / "239.json").write_text("[]", encoding="utf-8")
            (b2 / "readme.json").write_text("{}", encoding="utf-8")
            self.assertEqual(
                [path.name for path in source_json_files(b1, "b1")],
                ["poet.tang.12000.json"],
            )
            self.assertEqual(
                [path.name for path in source_json_files(b2, "b2")],
                ["239.json"],
            )

    def test_single_partition_candidate_is_not_promoted_to_a_work(self):
        member = {
            "source_occurrence_id": "OCC-1",
            "source_record_id": "REC-1",
            "source_dataset_id": "openqts",
            "source_partition_id": "OpenQTS:all_poems",
            "author_name_as_recorded": None,
            "title_as_recorded": None,
            "source_sequence_label": None,
            "raw_text_sha256": "b" * 64,
        }
        candidate = make_candidate("春眠不覺曉", [member], "2026-12-13T00:00:00Z")
        self.assertEqual(candidate["candidate_basis"], "single_source_only")
        self.assertEqual(candidate["candidate_status"], "unverified")
        self.assertFalse(candidate["historical_identity_confirmed"])


@unittest.skipUnless(
    all(path.is_file() for path in REGRESSION_FILES)
    and B1_DIR.is_dir() and B2_DIR.is_dir(),
    "Local chinese-poetry B1/B2 source files are required for the Jiangxing regression.",
)
class JiangxingV1RegressionTests(unittest.TestCase):
    def test_400_occurrence_regression(self):
        with tempfile.TemporaryDirectory(prefix="tangpoetry-v1-regression-") as temp_dir:
            output_dir = Path(temp_dir) / "v1_regression"
            script = ROOT / "scripts/import_sources_v1.py"
            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--jiangxing-regression",
                    "--out-dir",
                    str(output_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(
                result.returncode,
                0,
                msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            report = json.loads(
                (output_dir / "import_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["regression_status"], "passed")
            self.assertEqual(report["source_record_count"], 202)
            self.assertEqual(report["source_occurrence_count"], 400)
            self.assertEqual(report["text_version_count"], 800)
            self.assertEqual(report["candidate_count"], 205)
            self.assertEqual(report["candidate_clusters_shared_across_partitions"], 134)
            self.assertEqual(report["candidate_clusters_single_partition"], 71)
            self.assertEqual(report["author_conflict_candidates"], 73)
            self.assertEqual(report["cross_sequence_candidates"], 38)
            self.assertEqual(report["pairwise_exact_match_edges"], 282)


if __name__ == "__main__":
    unittest.main()
