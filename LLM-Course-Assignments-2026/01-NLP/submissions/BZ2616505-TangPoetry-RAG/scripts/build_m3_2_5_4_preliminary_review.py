# -*- coding: utf-8 -*-
"""
TangPoetry-RAG M3.2.5.4 preliminary evidence review builder.
Read-only with respect to original source JSONL and V1 data.
Writes only review JSON/CSV/Markdown under data/processed/v1_1/reports.
"""
import argparse, json, csv, re, difflib
from pathlib import Path
from collections import Counter
from datetime import datetime

DEFAULT_INPUT = Path("data/processed/v1_1/reports/m3_2_5_3_source_linked_review_20261214_231855_122062.json")
DEFAULT_OUTPUT = Path("data/processed/v1_1/reports")

VARIANT_PAIRS = {
    ("為","爲"), ("只","秖"), ("疏","疎"), ("棹","櫂"), ("映","暎"),
    ("閒","閑"), ("裏","里"), ("鬥","斗"), ("峰","峯"), ("沉","沈"),
    ("獲","穫"), ("採","采"), ("秘","祕"), ("才","纔"), ("箋","牋"),
    ("劍","劒"), ("教","敎"), ("爐","鑪"), ("回","迴"), ("系","繫"),
    ("尊","樽"), ("唯","惟"), ("復","複"), ("游","遊")
}
VARIANT_PAIRS |= {(b,a) for a,b in list(VARIANT_PAIRS)}

def strip_ws(s):
    return re.sub(r"\s+", "", s or "")

def diff_ops(a,b):
    aa,bb=strip_ws(a),strip_ws(b)
    sm=difflib.SequenceMatcher(a=aa,b=bb,autojunk=False)
    out=[]
    for tag,i1,i2,j1,j2 in sm.get_opcodes():
        if tag!="equal":
            out.append({"operation":tag,"text_a":aa[i1:i2],"text_b":bb[j1:j2]})
    return out

def classify(a,b):
    aa,bb=strip_ws(a),strip_ws(b)
    ops=diff_ops(a,b)
    if not ops: return "EXACT"
    pure=all(
        op["operation"]=="replace" and len(op["text_a"])==len(op["text_b"])
        and all((op["text_a"][i],op["text_b"][i]) in VARIANT_PAIRS
                for i in range(min(len(op["text_a"]),len(op["text_b"]))))
        for op in ops
    )
    if pure: return "ORTHOGRAPHIC_VARIANT_CANDIDATE"
    if len(aa)!=len(bb): return "LENGTH_MISMATCH_OR_TRUNCATION_REVIEW"
    if any(op["operation"] in ("insert","delete") for op in ops):
        return "REORDER_OR_ALIGNMENT_VARIANT"
    return "SUBSTANTIVE_TEXT_VARIANT"

def summarize_side(s):
    keys=("source_key","source_dataset_id","author_name_as_recorded","source_record_author",
          "title_as_recorded","source_record_id","source_occurrence_id","source_file_path",
          "record_index_zero_based","source_index","poem_no","uid","source_native_id","json_pointer",
          "occurrence_kind","segmentation_status","part_index","total_parts","text_version_id",
          "candidate_nfc_sha256","source_verbatim_nfc_sha256","source_text_integrity",
          "source_verbatim_char_count")
    return {k:s.get(k) for k in keys}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,default=DEFAULT_INPUT)
    ap.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT)
    args=ap.parse_args()
    src=json.loads(args.input.read_text(encoding="utf-8-sig"))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    candidates=[]
    for x in src["candidates"]:
        a,b=x["source_a"],x["source_b"]
        author_diff=x["author_comparison"]=="DIFFERENT_RECORDED_AUTHOR"
        candidates.append({
            "review_id":x["review_id"],"comparison":x["comparison"],"similarity":x["similarity"],
            "author_comparison":x["author_comparison"],
            "collection_title_a":a.get("title_as_recorded"),"collection_title_b":b.get("title_as_recorded"),
            "collection_relation_screen":"SAME_TITLE_COLLECTION_CANDIDATE",
            "poem_no_a":a.get("poem_no"),"poem_no_b":b.get("poem_no"),
            "poem_no_equal":a.get("poem_no")==b.get("poem_no"),
            "poem_no_offset_b_minus_a":b.get("poem_no")-a.get("poem_no"),
            "source_a":summarize_side(a),"source_b":summarize_side(b),
            "text_a":x["text_a"],"text_b":x["text_b"],
            "text_variation_screen":classify(x["text_a"],x["text_b"]),
            "text_diff_operations":diff_ops(x["text_a"],x["text_b"]),
            "author_attribution_screen":"ATTRIBUTION_CONFLICT_REVIEW_REQUIRED" if author_diff
                else "SAME_RECORDED_AUTHOR_NOT_INDEPENDENT_CONFIRMATION",
            "source_independence":"NOT_ESTABLISHED",
            "review_status":"PRELIMINARY_EVIDENCE_CLASSIFIED_PENDING_HUMAN",
            "review_decision":None,"preferred_source":None,"preferred_author":None,
            "automatic_merge_permitted":False,"manual_review_required":True
        })
    comp=Counter(x["comparison"] for x in candidates)
    authors=Counter(x["author_comparison"] for x in candidates)
    variations=Counter(x["text_variation_screen"] for x in candidates)
    now=datetime.now().astimezone().isoformat(timespec="seconds")
    report={
      "report_type":"TangPoetry-RAG M3.2.5.4 Preliminary Evidence Review",
      "generated_at":now,"input_report":str(args.input),
      "scope":"145 near-match candidates; preliminary classification only, not final adjudication.",
      "source_integrity":{"source_sides":src["counts"]["source_sides"],
        "source_text_integrity_pass":src["counts"]["source_text_integrity_pass"],
        "source_text_integrity_mismatch":src["counts"]["source_text_integrity_mismatch"],
        "original_v1_source_files_modified":False},
      "global_findings":{"collection_title":"江行無題一百首","near_match_candidates":len(candidates),
        "comparison_distribution":dict(comp),"author_comparison_distribution":dict(authors),
        "text_variation_screen_distribution":dict(variations),
        "source_independence":"NOT_ESTABLISHED","author_attribution_status":"ATTRIBUTION_DISPUTED",
        "decision_policy":{"canonical_author":"DO_NOT_SET_YET","source_author_fields":"PRESERVE_AS_RECORDED",
          "original_text_versions":"PRESERVE_AS_VERBATIM","work_merge":"DO_NOT_AUTOMATICALLY_MERGE",
          "candidate_decisions":"ALL_PENDING_HUMAN_REVIEW"}},
      "source_lineage":{"openqts":{"status":"DERIVED_DATASET_FROM_CHINESE_WIKISOURCE",
        "description":"OpenQTS README describes Wikisource (900 volumes) -> Scraper -> Post-Processing -> Validation -> OpenQTS.",
        "repository":"https://github.com/rbnyng/OpenQTS","doi":"10.5281/zenodo.21333337"},
        "chinese_poetry_b2":{"status":"SOURCE_DATASET_SNAPSHOT",
        "description":"239.json and 712.json are from the same recorded snapshot; upstream independence not established."}},
      "external_evidence":{
        "qts_volume_239":{"url":"https://zh.wikisource.org/wiki/全唐詩/卷239",
          "finding":"《江行無題一百首》列在錢起名下，並註記「一作錢珝詩」。"},
        "qts_volume_712":{"url":"https://zh.wikisource.org/wiki/全唐詩/卷712",
          "finding":"《江行無題一百首》列在錢珝名下，卷內編者考證提出其為錢珝詩的理由。"},
        "openqts_readme":{"url":"https://github.com/rbnyng/OpenQTS",
          "finding":"README列出Wikisource抓取、後處理和驗證流程。"},
        "openqts_zenodo":{"url":"https://zenodo.org/records/21333337",
          "finding":"Zenodo記錄介紹OpenQTS為《全唐詩》機器可讀資料集，作者元資料具有來源追蹤及算法推斷特徵。"}},
      "automatic_author_decisions":False,"automatic_work_merging":False,
      "review_decisions_made":False,"v1_source_files_modified":False,"candidates":candidates
    }
    stamp=datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    jp=args.output_dir/f"m3_2_5_4_preliminary_evidence_review_{stamp}.json"
    cp=args.output_dir/f"m3_2_5_4_preliminary_evidence_review_{stamp}.csv"
    mp=args.output_dir/f"m3_2_5_4_preliminary_evidence_review_{stamp}.md"
    jp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    fields=["review_id","comparison","similarity","author_comparison","poem_no_a","poem_no_b",
      "poem_no_equal","poem_no_offset_b_minus_a","text_variation_screen","author_attribution_screen",
      "source_independence","review_status","manual_review_required","automatic_merge_permitted",
      "text_a","text_b","text_diff_operations","source_a","source_b"]
    with cp.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for x in candidates:
            row={k:x.get(k) for k in fields}
            for k in ("text_diff_operations","source_a","source_b"):
                row[k]=json.dumps(row[k],ensure_ascii=False)
            w.writerow(row)
    md=["# M3.2.5.4 初步来源证据审核报告","",f"生成时间：{now}","","## 核心统计",
        f"- 候选：{len(candidates)}",f"- 作者记录冲突：{authors.get('DIFFERENT_RECORDED_AUTHOR',0)}",
        f"- 比较分布：{dict(comp)}",f"- 文本差异筛查：{dict(variations)}",
        "- 自动合并：否","- 自动作者裁决：否","- 原始V1数据修改：否",
        "","## 作者归属与来源谱系",
        "- 《全唐诗》卷239列于钱起名下，并注记“一作钱珝诗”。",
        "- 《全唐诗》卷712列于钱珝名下，并附有支持钱珝归属的编者考证。",
        "- OpenQTS README说明其从中文维基文库抓取《全唐诗》后处理生成，不能作为独立历史文献证据。",
        "- 作者归属暂记 ATTRIBUTION_DISPUTED；保留来源原始作者，不自动选择唯一作者。",
        "","## 处理原则","- 所有候选待人工审核；原文、来源记录、Occurrence ID、版本ID和哈希必须保留。",
        "- 简繁规范化不得覆盖原文；异文校勘与简繁转换分离。",
        "- 不自动合并作品，不自动选择作者。","",
        "## 外部核验来源",
        "- 卷239：https://zh.wikisource.org/wiki/全唐詩/卷239",
        "- 卷712：https://zh.wikisource.org/wiki/全唐詩/卷712",
        "- OpenQTS README：https://github.com/rbnyng/OpenQTS",
        "- OpenQTS Zenodo：https://zenodo.org/records/21333337",""]
    mp.write_text("\n".join(md),encoding="utf-8")
    print("M3.2.5.4 PRELIMINARY REVIEW COMPLETED")
    print("Candidates:",len(candidates))
    print("Comparison:",dict(comp))
    print("Authors:",dict(authors))
    print("Text variation:",dict(variations))
    print("JSON:",jp); print("CSV:",cp); print("Markdown:",mp)
    print("Original V1 source files: NOT MODIFIED")
    print("Automatic decisions: NONE")

if __name__=="__main__":
    main()
