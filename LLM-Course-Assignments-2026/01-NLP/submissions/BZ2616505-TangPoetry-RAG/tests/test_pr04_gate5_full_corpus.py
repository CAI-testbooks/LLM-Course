"""Focused real-data replay and isolated synthetic extension tests; no full corpus writes."""
import copy, json, sys, tempfile, unittest
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import build_pr04_gate5_full_corpus as g
AT="2026-12-17T00:00:00Z"

def clone_with_release_change(source,destination):
    """Change only source release namespace in a test copy; recompute dependent IDs."""
    data={k:list(g.read(source/(k+".jsonl"))) for k in g.BASE}
    old="ced4346ba6b80d9f89ffad65f6e34beeda2b0e01";new="1"*40
    def rewrite(x):
        if isinstance(x,str):return x.replace(old,new)
        if isinstance(x,list):return [rewrite(i) for i in x]
        if isinstance(x,dict):return {k:rewrite(v) for k,v in x.items()}
        return x
    data={k:[rewrite(r) for r in rows] for k,rows in data.items()}
    version_alias={}
    for r in data["text_versions"]:
        oid=r["source_occurrence_id"];kind=r["version_kind"]
        v=g.sha_text(oid+"|"+("source" if kind=="source_verbatim" else g.PROFILE)+"|"+r["text_sha256"])[:32].upper()
        version_alias[r["text_version_id"]]="TV-"+v
    for r in data["text_versions"]:
        r["text_version_id"]=version_alias[r["text_version_id"]]
        if r["parent_text_version_id"]:r["parent_text_version_id"]=version_alias[r["parent_text_version_id"]]
    for r in data["source_occurrences"]:r["text_version_ids"]=[version_alias[v] for v in r["text_version_ids"]]
    # The fixture remains a real focused corpus plus two precisely labelled synthetic test records.
    r0=next(r for r in data["source_records"] if r["source_dataset_id"]=="chinese_poetry_b1")
    o0=next(o for o in data["source_occurrences"] if o["source_record_id"]==r0["source_record_id"])
    tv0={t["version_kind"]:t for t in data["text_versions"] if t["source_occurrence_id"]==o0["source_occurrence_id"]}
    def add(i,txt,au,title,openqts=False):
        r=copy.deepcopy(r0);o=copy.deepcopy(o0)
        l=r["source_locator"];l["record_index_zero_based"]=10000+i;l["json_pointer"]="/"+str(10000+i);l["source_native_id"]="synthetic-"+str(i)
        key="poem" if openqts else "paragraphs"
        if openqts:
            r["source_dataset_id"]="openqts";r["source_release_id"]="synthetic-openqts-release"
            l["source_file_path"]="synthetic/OpenQTS.zip!/output/all_poems.json"
        author_value={"recorded":au} if openqts else au
        r["source_payload"]={"id":l["source_native_id"],"title":title,"author":author_value,key:[txt]}
        r["raw_record_sha256"]=g.canonical_hash(r["source_payload"])
        r["source_record_id"]=g.record_id(r)
        f=r["extracted_fields"];f.update(title_as_recorded=title,author_name_as_recorded=au,author_value_as_recorded=author_value,author_metadata_as_recorded=author_value if openqts else None,
         text_segments_as_recorded=[txt],content_field_name=key,volume_as_recorded=None,preface_as_recorded=None,notes_as_recorded=None,variant_fields_as_recorded={})
        o["source_record_id"]=r["source_record_id"];oid=r["source_record_id"]+"::self";o["source_occurrence_id"]=oid
        o["author_name_as_recorded"]=au;o["author_metadata_as_recorded"]=author_value if openqts else None;o["title_as_recorded"]=title
        o["occurrence_locator"].update(json_pointer=l["json_pointer"]+"/"+key,fragment_field_name=key,source_sequence_label=None,source_title_as_recorded=title,source_volume_as_recorded=None)
        n=g.normalize(txt);cid=g.cand_id(n);o["candidate_work_id"]=cid
        ids=[]
        for kind,text in (("source_verbatim",txt),("match_normalized",n)):
            v=copy.deepcopy(tv0[kind]);v["source_occurrence_id"]=oid;v["text_content"]=text;v["text_sha256"]=g.sha_text(text)
            v["text_segments"]=[text] if kind=="source_verbatim" or n else []
            v["text_version_id"]="TV-"+g.sha_text(oid+"|"+("source" if kind=="source_verbatim" else g.PROFILE)+"|"+v["text_sha256"])[:32].upper()
            if kind=="match_normalized":v["parent_text_version_id"]=ids[0]
            ids.append(v["text_version_id"]);data["text_versions"].append(v)
        o["text_version_ids"]=ids;data["source_records"].append(r);data["source_occurrences"].append(o)
        return cid
    # Create one extra eligible witness of a real candidate plus two unindexable source records.
    raw=tv0["source_verbatim"]["text_content"]
    added=add(1,raw,"測試署名","測試題名");add(2,"。",None,None);add(3,"",None,None)
    ds=copy.deepcopy(data["source_datasets"][0]);ds["source_dataset_id"]="openqts";ds["source_release_id"]="synthetic-openqts-release"
    ds["dataset_name"]="Synthetic OpenQTS test only";data["source_datasets"].append(ds)
    new_text="測試用文本甲乙丙丁戊己庚辛"
    new_cid=add(4,new_text,"測試作者","測試題名",openqts=True)
    n_o=data["source_occurrences"][-1];n_r=data["source_records"][-1]
    nc=copy.deepcopy(data["work_candidates"][0]);nc.update(candidate_work_id=new_cid,normalized_text_sha256=g.sha_text(new_text),
      normalized_text=new_text,source_occurrence_ids=[n_o["source_occurrence_id"]],source_record_ids=[n_r["source_record_id"]],
      source_dataset_ids=["openqts"],source_partition_ids=[g.partition(n_r)],author_names_as_recorded=["測試作者"],
      title_variants_as_recorded=["測試題名"],candidate_basis="single_source_only",conflict_flags=["SINGLE_SOURCE_ONLY"])
    nc["review"]["priority"]="MEDIUM";data["work_candidates"].append(nc)
    c=next(r for r in data["work_candidates"] if r["candidate_work_id"]==added)
    occs={x["source_occurrence_id"]:x for x in data["source_occurrences"]}
    recs={x["source_record_id"]:x for x in data["source_records"]}
    raws={x["source_occurrence_id"]:x for x in data["text_versions"] if x["version_kind"]=="source_verbatim"}
    members=[o for o in occs.values() if o["candidate_work_id"]==added]
    c["source_occurrence_ids"]=sorted(o["source_occurrence_id"] for o in members)
    c["source_record_ids"]=sorted({o["source_record_id"] for o in members})
    c["source_dataset_ids"]=sorted({recs[x]["source_dataset_id"] for x in c["source_record_ids"]})
    c["source_partition_ids"]=sorted({g.partition(recs[x]) for x in c["source_record_ids"]})
    c["author_names_as_recorded"]=sorted({o["author_name_as_recorded"] for o in members if o["author_name_as_recorded"]})
    c["title_variants_as_recorded"]=sorted({o["title_as_recorded"] for o in members if o["title_as_recorded"]})
    seqs={o["occurrence_locator"]["source_sequence_label"] for o in members if o["occurrence_locator"]["source_sequence_label"] is not None}
    flags=[]
    if len(c["author_names_as_recorded"])>1:flags.append("AUTHOR_METADATA_CONFLICT")
    if len(seqs)>1:flags.append("CROSS_SEQUENCE_ALIGNMENT")
    if len(c["title_variants_as_recorded"])>1:flags.append("TITLE_VARIANT")
    if len({raws[o["source_occurrence_id"]]["text_sha256"] for o in members})>1:flags.append("TEXT_VARIANT")
    if len(c["source_partition_ids"])==1:flags.append("SINGLE_SOURCE_ONLY")
    c["conflict_flags"]=flags;c["candidate_basis"]="single_source_only" if len(c["source_partition_ids"])==1 else "exact_normalized_text_match"
    c["review"]["priority"]="HIGH" if any(f in flags for f in ("AUTHOR_METADATA_CONFLICT","CROSS_SEQUENCE_ALIGNMENT")) else "MEDIUM" if len(c["source_partition_ids"])==1 else "LOW"
    destination.mkdir()
    for k,rows in data.items():g.g4.write_jsonl(destination/(k+".jsonl"),rows)

class Tests(unittest.TestCase):
    def test_candidate_empty(self):
        self.assertIsNone(g.cand_id(g.normalize("。！？ \n")))
        self.assertIsNone(g.cand_id(g.normalize("")))
    def test_script_conversion_not_performed(self):
        self.assertNotEqual(g.cand_id(g.normalize("錢起")),g.cand_id(g.normalize("钱起")))
    def test_equal_text_group(self):
        self.assertEqual(g.cand_id(g.normalize("雲。 水")),g.cand_id("雲水"))
    def test_author_metadata(self):
        self.assertEqual(g.author({"author":{"recorded":"錢起","other":"x"}}),"錢起")
        self.assertIsNone(g.author({"author":{"other":"x"}}))
    def test_source_slots(self):
        self.assertEqual(g.segments(["甲",None,3]),["甲","","3"])
    def test_raw_containers(self):
        self.assertEqual(g.raw_items({"poems":[{"a":1},None,{"a":2}]}),[(0,{"a":1}),(2,{"a":2})])
    def test_reference_audit_rejects_missing(self):
        with tempfile.TemporaryDirectory() as t:
            db=g.make_db(Path(t)/"a.sqlite")
            try:
                class Dummy:pass
                w=Dummy();w.db=db
                with self.assertRaises(ValueError):g.Writer.ref(w,"source_records","absent")
            finally:db.close()
    def test_duplicate_coordinate_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            db=g.make_db(Path(t)/"a.sqlite")
            try:
                db.execute("INSERT INTO rec VALUES(?,?,?,?,?)",("a","ds","path",0,"{}"))
                with self.assertRaises(g.sqlite3.IntegrityError):db.execute("INSERT INTO rec VALUES(?,?,?,?,?)",("b","ds","path",0,"{}"))
            finally:db.close()
    def test_real_focused_release_reconciliation_and_synthetic_extension(self):
        processed=ROOT/"data/processed"
        g1=g.g4.prev.select([d/"jiangxing_v1_regression" for d in processed.glob("pr03_gate1_*")],g.g4.prev.G1,"Gate 1")
        g4dir,r=g.accepted_gate4(processed)
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);source=t/"extended_fixture";out=t/"out";out.mkdir()
            clone_with_release_change(g1,source)
            db=g.make_db(t/"idx.sqlite")
            try:
                idx=g.index_input(db,source,ROOT/"schemas");stats=g.base_audit(db,strict=False)
                self.assertEqual(stats["source_occurrences"],404)
                self.assertEqual(stats["noncandidate_classification"],{"EMPTY_OR_WHITESPACE":1,"PUNCTUATION_OR_NORMALIZATION_EMPTY":1})
                pilot,groups,prov=g.pilot_mapping(db,g1,g4dir)
                self.assertEqual(len(pilot),400)
                self.assertTrue(all(k!=v["prior_source_occurrence_id"] for k,v in pilot.items()))
                result=g.build(db,out,ROOT/"schemas/v1.1",g4dir,pilot,groups,prov,stats,AT)
                self.assertEqual(result["reference_audit"]["status"],"PASSED")
                self.assertEqual(result["candidate_memberships"],402)
                self.assertEqual(result["output_counts"]["work_versions"],402)
                self.assertEqual(result["output_counts"]["work_relations"],61)
                self.assertEqual(result["work_type_counts"]["UNKNOWN_COMPOSITE"],1)
                self.assertEqual(result["output_counts"]["collection_memberships"],400)
                self.assertEqual(result["metrics"]["noncandidate_exceptions"],2)
                self.assertEqual(result["output_counts"]["title_assertions"],402)
                self.assertEqual(result["output_counts"]["attribution_assertions"],402)
                self.assertEqual(len(list(g.read(out/"lineage/noncandidate_exceptions.jsonl"))),2)
            finally:db.close()

if __name__=="__main__":unittest.main(verbosity=2)
