"""Synthetic tests; no real corpus is claimed by these tests."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import build_pr05_02_corpus as m
import audit_pr05_01d_result as review

def fixture(text):
    oid="source-1::self"; rawhash=m.sha_text(text); norm="".join(text.split())
    return {
        "schema_version":"1.0.0","source_text":text,"source_text_sha256":rawhash,
        "match_normalized_text":norm,"normalized_text_sha256":m.sha_text(norm),
        "document_id":m.doc_id(oid,rawhash),"source_occurrence_id":oid,
        "source_verbatim_text_version_id":"TV-1","source_dataset_id":"dataset",
        "candidate_work_id":"candidate","title_as_recorded":"测试题名",
        "author_as_recorded":"测试作者","historical_approval":False
    }

class CorpusTests(unittest.TestCase):
    def test_short_poem_one_chunk(self):
        d=fixture("山光水色\n清风明月。")
        chunks=list(m.make_chunks(d))
        self.assertEqual(len(chunks),1)
        self.assertEqual(chunks[0]["source_text"],d["source_text"])
        self.assertEqual(m.check_chunks(d,chunks),1)

    def test_long_text_coverage_and_overlap(self):
        d=fixture(("文本片段。\n"*120)+"结尾")
        chunks=list(m.make_chunks(d))
        self.assertGreater(len(chunks),1)
        self.assertEqual(chunks[-1]["end_char_exclusive"],len(d["source_text"]))
        self.assertEqual(m.check_chunks(d,chunks),len(chunks))
        for a,b in zip(chunks,chunks[1:]):
            self.assertEqual(a["end_char_exclusive"]-b["start_char"],48)
        self.assertEqual(chunks,list(m.make_chunks(d)))

    def test_long_no_punctuation_unicode(self):
        d=fixture("𠮷"*1000)
        ch=list(m.make_chunks(d))
        self.assertEqual(m.check_chunks(d,ch),len(ch))
        self.assertTrue(all(len(x["source_text"])<=384 for x in ch))

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            list(m.chunk_spans(""))

    def test_tampered_text_rejected(self):
        d=fixture("abc"*200); ch=list(m.make_chunks(d))
        ch[0]["source_text"]="tampered"
        with self.assertRaises(ValueError):
            m.check_chunks(d,ch)

    def test_missing_chunk_rejected(self):
        d=fixture("abc"*300); ch=list(m.make_chunks(d))
        with self.assertRaises(ValueError):
            m.check_chunks(d,ch[:-1])

    def test_wrong_source_pointer_rejected(self):
        d=fixture("abc"); ch=list(m.make_chunks(d))
        ch[0]["source_occurrence_id"]="other"
        with self.assertRaises(ValueError):
            m.check_chunks(d,ch)

    def test_readback_and_exclusion(self):
        d=fixture("试"*1000)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with (p/"documents.jsonl").open("w",encoding="utf-8") as f:
                m.write(f,d)
            with (p/"chunks.jsonl").open("w",encoding="utf-8") as f:
                for c in m.make_chunks(d): m.write(f,c)
            with (p/"excluded_sources.jsonl").open("w",encoding="utf-8") as f:
                m.write(f,{"source_occurrence_id":"excluded","candidate_work_id":None})
            a=m.verify_output(p)
            self.assertEqual(a["documents"],1)
            self.assertEqual(a["excluded_sources"],1)
            self.assertTrue(a["exact_chunk_coverage"])

    def test_duplicate_doc_detected(self):
        d=fixture("诗")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with (p/"documents.jsonl").open("w",encoding="utf-8") as f:
                m.write(f,d); m.write(f,d)
            with (p/"chunks.jsonl").open("w",encoding="utf-8") as f:
                for c in m.make_chunks(d): m.write(f,c)
            (p/"excluded_sources.jsonl").write_text("",encoding="utf-8")
            with self.assertRaises(ValueError): m.verify_output(p)

    def test_sources_not_merged(self):
        one=fixture("同一段原文")
        two=copy.deepcopy(one)
        two["source_occurrence_id"]="source-2"
        two["document_id"]=m.doc_id(two["source_occurrence_id"],two["source_text_sha256"])
        self.assertNotEqual(one["document_id"],two["document_id"])
        self.assertNotEqual(list(m.make_chunks(one))[0]["chunk_id"],list(m.make_chunks(two))[0]["chunk_id"])

    def test_full_source_witness_join(self):
        source="甲，乙。"; normal="甲乙"
        loc={"json_pointer":"/0/paragraphs","source_sequence_label":None}
        ds={"source_dataset_id":"test","source_release_id":"r1","dataset_name":"Fixture"}
        rec={"source_dataset_id":"test","source_release_id":"r1",
             "source_locator":{"source_file_path":"fixture.json","json_pointer":"/0"},
             "raw_record_sha256":m.sha_text("fixture"),"quality_flags":[],
             "author":"甲作者","title":"甲题名"}
        occ={"source_record_id":"record","candidate_work_id":"candidate",
             "occurrence_locator":loc,"author_name_as_recorded":"甲作者","title_as_recorded":"甲题名",
             "text_version_ids":["raw","norm"],"occurrence_kind":"whole_record_poem",
             "segmentation_status":"source_native_unit","part_index":None,"total_parts":None,"quality_flags":[]}
        raw={"source_occurrence_id":"o","version_kind":"source_verbatim","text_content":source,
             "text_sha256":m.sha_text(source),"parent_text_version_id":None}
        norm={"source_occurrence_id":"o","version_kind":"match_normalized","text_content":normal,
              "text_sha256":m.sha_text(normal),"parent_text_version_id":"raw",
              "normalization_profile_id":"test-profile"}
        witness={"source_occurrence_id":"o","source_record_id":"record","source_dataset_id":"test",
                 "source_partition_id":"partition","source_locator":loc,"historical_approval":False,
                 "candidate_work_id":"candidate","source_verbatim_text_version_id":"raw",
                 "normalized_text_version_id":"norm","source_verbatim_sha256":raw["text_sha256"],
                 "normalized_text_sha256":norm["text_sha256"],"author_as_recorded":"甲作者",
                 "title_as_recorded":"甲题名","work_entity_id":"entity","work_version_id":"version",
                 "work_version_text_link_id":"link","provenance_evidence_id":"evidence",
                 "collection_membership_id":None,"author_name_id":"name","attribution_assertion_id":"assert",
                 "title_assertion_id":"title","segmentation_decision_id":"segment"}
        candidate={"candidate_work_id":"candidate","normalized_text_sha256":norm["text_sha256"],
                   "historical_approval":False,"work_entity_id":"entity","source_dataset_ids":["test"],
                   "candidate_decision_id":"decision","prior_gate4_candidate":False,"conflict_flags":["TITLE_VARIANT"],
                   "priority":"LOW","occurrence_count":1}
        d=m.make_doc(witness,occ,rec,ds,raw,norm,candidate)
        self.assertEqual(d["source_text"],source)
        self.assertEqual(d["match_normalized_text"],normal)
        self.assertEqual(d["work_type"],"UNKNOWN_COMPOSITE")
        self.assertEqual(d["candidate_conflict_flags"],["TITLE_VARIANT"])
        self.assertEqual(d["source_record_locator"],rec["source_locator"])
        self.assertEqual(m.check_chunks(d,list(m.make_chunks(d))),1)
        bad=copy.deepcopy(witness); bad["source_verbatim_sha256"]="bad"
        with self.assertRaises(ValueError):
            m.make_doc(bad,occ,rec,ds,raw,norm,candidate)
        bad=copy.deepcopy(candidate); bad["historical_approval"]=True
        with self.assertRaises(ValueError):
            m.make_doc(witness,occ,rec,ds,raw,norm,bad)

    def test_supplemental_review_preserves_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            expected={"START":"S72841","MIDDLE":"M51963","END":"E30486"}
            q={"messages":[{"content":"S72841 M51963 E30486"}]}
            a={"choices":[{"message":{"content":"{000000: S72841, 000397: M51963, 000794: E30486}"},"finish_reason":"stop"}],
               "usage":{"prompt_tokens":34084,"total_tokens":34137,"prompt_tokens_details":{"cached_tokens":0}},
               "timings":{"prompt_n":34084,"prompt_per_second":25.8,"predicted_per_second":1.24}}
            (p/"long_context_request.json").write_text(json.dumps(q),encoding="utf-8")
            (p/"long_context_response.json").write_text(json.dumps(a),encoding="utf-8")
            r={"stage":"PR05-01D","status":"PARTIAL","capacity_passed":True,"retrieval_passed":False,
               "correct_retrievals":0,"expected":expected,"context_size":40960,
               "prepared_prompt_tokens":34084,"actual_prompt_tokens":34084,"evaluated_prompt_tokens":34084,
               "cached_prompt_tokens":0,"elapsed_seconds":1362.085,"finish_reason":"stop",
               "answer":a["choices"][0]["message"]["content"],
               "request_sha256":review.digest(p/"long_context_request.json")}
            rp=p/"pr05_01d_report.json"
            rp.write_text(json.dumps(r),encoding="utf-8")
            before=rp.read_bytes()
            result=review.review(p)
            self.assertEqual(result["original_status"],"PARTIAL")
            self.assertEqual(result["literal_values_unique_and_present"],3)
            self.assertFalse(result["strict_retrieval_passed"])
            self.assertEqual(rp.read_bytes(),before)

if __name__=="__main__":
    unittest.main(verbosity=2)
