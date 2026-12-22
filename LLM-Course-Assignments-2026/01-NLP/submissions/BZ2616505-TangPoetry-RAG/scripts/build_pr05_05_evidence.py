#!/usr/bin/env python3
"""PR05-05: query-aware reranking, source-diverse evidence and verifiable citation packs."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import probe_pr05_03_embedding as p
import build_pr05_03b_vector_index as b
import build_pr05_04_hybrid as h

METHOD="pr05-05-source-bounded-evidence-v1"
H04_BUILDER="27f68fa0a627ec3d0ed7f2164b044c8dca12f229f403fb2789f21ea0296fb0a7"
H04_HASHES={
    "hybrid.sqlite3":"5214ed86f5ae2b0529055adae444a8a5c6368e8f619fe27f2bf2e8179f789546",
    "retrieval_diagnostics.json":"376b6a388ef948839aff7af789b19d96e3a975efea834dc2d3c90a7fa6dc0c7f",
}
REPORT="pr05_05_report.json"
PACKS="evidence_packs.json"
MAX_CITATIONS=8
TEXT_BUDGET=2400  # Unicode characters in cited passages, NOT a model token count.
FULL_SOURCE_MAX=768
MAX_DIRECT_GROUPS=100
BASE_TOP=50
QUOTE_PREFIX_RE=re.compile(r"^\s*(?:请问)?\s*[“「『]?([^？?，,。！!：《》“”「」『』]{4,48})[”」』]?\s*(?:出自哪首(?:唐)?诗|出自哪里|出自何处|是哪首(?:唐)?诗|是谁写的)[？?。！!\s]*$")
LINEAGE_KEYS=("document_id","source_record_id","source_occurrence_id","source_dataset_id",
              "source_dataset_name","source_release_id","source_partition_id","source_repository_url",
              "source_doi","source_landing_page_url","source_record_locator","occurrence_locator",
              "source_verbatim_text_version_id","source_text_sha256","title_as_recorded","author_as_recorded",
              "candidate_work_id","work_entity_id","work_version_id","work_version_text_link_id",
              "provenance_evidence_id","candidate_conflict_flags","historical_approval")


def req(ok,msg):
    if not ok: raise ValueError(msg)


def verify_inputs(corpus,indexdir,hybriddir,model,server):
    pins04=h.verify_inputs(corpus,indexdir,model,server)
    report=b.read_json(hybriddir/h.REPORT)
    req(p.digest(Path(h.__file__))==H04_BUILDER,"PR05-04 hotfixed builder hash mismatch")
    req(report["stage"]=="PR05-04" and report["status"]=="PASSED"
        and report["input_pins"]==pins04 and report["input_pins"]["builder_sha256"]==H04_BUILDER
        and report["counts"]["documents"]==h.DOC_COUNT
        and report["counts"]["chunks"]==h.CHUNK_COUNT and report["counts"]["vectors"]==h.VECTOR_COUNT
        and report["all_source_chunks_preserved"] is True
        and report["faiss_reused_without_reembedding"] is True
        and report["diagnostic_status"]=="PASSED" and report["diagnostic_cases"]==6
        and report["source_inputs_unchanged"] is True and report["output_artifact_sha256"]==H04_HASHES,
        "Accepted PR05-04 report mismatch")
    for name,sha in H04_HASHES.items():
        req(p.digest(hybriddir/name)==sha,f"Accepted hybrid artifact mismatch: {name}")
    req(not any((hybriddir/(h.HDB+s)).exists() for s in ("-wal","-journal","-shm")),
        "Hybrid database must remain finalized")
    return {"method":METHOD,"pr05_04_report_sha256":p.digest(hybriddir/h.REPORT),
            "pr05_04_artifact_sha256":H04_HASHES,"pr05_04_builder_sha256":H04_BUILDER,
            "accepted_source_pins":pins04,"builder_sha256":p.digest(Path(__file__)),
            "base_top_k":BASE_TOP,"max_direct_groups":MAX_DIRECT_GROUPS,
            "max_citations":MAX_CITATIONS,"passage_character_budget":TEXT_BUDGET,
            "full_source_occurrence_character_limit":FULL_SOURCE_MAX,
            "ranking":"explicit direct title/quote signals + RRF rank + source/author/text diversity; non-learned"}


def hints(question,filters,norm):
    title=list(h.TITLE_RE.findall(question))
    quote=list(h.QUOTE_RE.findall(question))
    if filters.get("title"): title.append(filters["title"])
    if filters.get("quote"): quote.append(filters["quote"])
    if not quote and not title:
        m=QUOTE_PREFIX_RE.fullmatch(question)
        if m: quote.append(m.group(1))
    def make(vals,limit):
        result=[]
        for raw in vals:
            n=norm(raw)
            if 1<=len(n)<=limit and n not in result: result.append(n)
        return result
    return {"titles":make(title,80),"quotes":make(quote,48)}


def match_signals(title,body,query_hints):
    exact=[x for x in query_hints["titles"] if title==x]
    prefix=[x for x in query_hints["titles"] if len(x)>=2 and title.startswith(x) and title!=x]
    quoted=[x for x in query_hints["quotes"] if x in body]
    return {"title_exact":exact,"title_prefix":prefix,"quote_matches":quoted}


def has_direct(sig):
    return bool(sig["title_exact"] or sig["title_prefix"] or sig["quote_matches"])


def match_strength(sig):
    title=2 if sig["title_exact"] else 1 if sig["title_prefix"] else 0
    quote=1 if sig["quote_matches"] else 0
    # Same witness supporting both a title and a quote is preferred.
    return (int(bool(title) and bool(quote)),quote,title)


def direct_groups(engine,query_hints,allowed):
    clauses=[];params=[]
    for q in query_hints["titles"]:
        if len(q)>=2:
            clauses.append("substr(title_norm,1,length(?))=?");params.extend([q,q])
        else:
            clauses.append("title_norm=?");params.append(q)
    for q in query_hints["quotes"]:
        clauses.append("instr(body_norm,?)>0");params.append(q)
    if not clauses: return {}
    sql="SELECT vector_id,title_norm,author_norm,body_norm FROM entries WHERE "+" OR ".join(clauses)
    found={}
    cur=engine.db.execute(sql,params)
    try:
        for vid,t,a,body in cur:
            if allowed is not None and vid not in allowed: continue
            sig=match_signals(t,body,query_hints)
            req(has_direct(sig),"Direct SQL and scoring disagree")
            found[vid]={"vector_id":vid,"title_norm":t,"author_norm":a,"signals":sig}
    finally: cur.close()
    return found


def candidate_pool(base,direct,engine,filters,max_groups):
    byid={g["vector_id"]:g for g in base}
    req(len(byid)==len(base),"Duplicate retrieval vector")
    if not direct: return base[:max_groups]
    # Direct matches from the full index, with retrieval-ranked and then author-diverse representatives.
    def key(vid):
        g=byid.get(vid)
        sig=direct[vid]["signals"]
        return tuple(-x for x in match_strength(sig))+(g["rank"] if g else 10**6,vid)
    ordered=sorted(direct,key=key)
    chosen=[];seen=set();authors=set()
    def add(vid):
        if vid not in seen and len(chosen)<max_groups:
            chosen.append(vid);seen.add(vid);authors.add(direct[vid]["author_norm"])
    # Guarantee a representative for distinct recorded authors when capacity permits.
    if ordered: add(ordered[0])
    for vid in ordered:
        if direct[vid]["author_norm"] not in authors: add(vid)
    for vid in ordered: add(vid)
    result=[]
    for vid in chosen:
        if vid in byid: result.append(byid[vid])
        else:
            ev=engine.evidence(vid,filters)
            result.append({"vector_id":vid,"rank":None,"rrf_score":None,"channel_ranks":{},
                           "source_witness_count":len(ev),"witnesses":ev,
                           "supplemental_direct_match":True})
    return result


def read_verified_witness(engine,group,witness):
    sql="""SELECT c.vector_id,c.document_id,c.source_row,c.start_char,c.end_char,c.excerpt,c.excerpt_sha,d.payload
           FROM chunks c JOIN documents d USING(document_id) WHERE c.chunk_id=?"""
    row=engine.db.execute(sql,(witness["chunk_id"],)).fetchone()
    req(row is not None,"Cited chunk missing from hybrid database")
    vid,did,sr,start,end,frag,fsha,payload=row
    d=json.loads(payload)
    h.validate_doc(d)
    req(vid==group["vector_id"] and did==witness["document_id"]==d["document_id"]
        and sr==witness["source_row_zero_based"] and start==witness["start_char"]
        and end==witness["end_char_exclusive"] and frag==witness["excerpt"]
        and fsha==witness["excerpt_sha256"]==p.text_hash(frag)
        and 0<=start<end<=len(d["source_text"]) and d["source_text"][start:end]==frag,
        "Citation source-span lineage mismatch")
    for k in LINEAGE_KEYS:
        req(witness.get(k)==d.get(k),f"Citation metadata mismatch: {k}")
    return d,row


def hydrate(engine,group,witness,query_hints,filters):
    d,row=read_verified_witness(engine,group,witness)
    vid,did,sr,start,end,frag,fsha,_=row
    norm=engine.norm
    t=norm(d["title_as_recorded"] or "");a=norm(d["author_as_recorded"] or "")
    # Strict filters are witness-level constraints; quote match checks the retrieved chunk before expansion.
    if filters.get("title"): req(t==norm(filters["title"]),"Strict title filter violated")
    if filters.get("author"): req(a==norm(filters["author"]),"Strict author filter violated")
    if filters.get("dataset"): req(d["source_dataset_id"]==filters["dataset"],"Strict dataset filter violated")
    if filters.get("quote"): req(norm(filters["quote"]) in norm(frag),"Strict quote filter violated")
    sig=match_signals(t,norm(frag),query_hints)
    if len(d["source_text"])<=FULL_SOURCE_MAX:
        text=d["source_text"];s,e=0,len(text);scope="FULL_SOURCE_OCCURRENCE"
    else:
        text=frag;s,e=start,end;scope="VERBATIM_CHUNK"
    sha=p.text_hash(text)
    key=p.text_hash(h.compact([did,s,e,sha]))
    item={k:d.get(k) for k in LINEAGE_KEYS}
    item.update({"citation_key":"EV-"+key,"vector_id":vid,"retrieval_rank":group["rank"],
                 "rrf_score":group.get("rrf_score"),"channel_ranks":group.get("channel_ranks",{}),
                 "supplemental_direct_match":group.get("supplemental_direct_match",False),
                 "retrieved_chunk_id":witness["chunk_id"],"retrieved_chunk_span":[start,end],
                 "retrieved_chunk_sha256":fsha,"source_row_zero_based":sr,
                 "passage_scope":scope,"passage_start_char":s,"passage_end_char_exclusive":e,
                 "passage":text,"passage_sha256":sha,"match_signals":sig,
                 "work_type":d.get("work_type"),"occurrence_kind":d.get("occurrence_kind"),
                 "source_sequence_label":d.get("source_sequence_label"),
                 "identity_scope":"SOURCE_BOUNDED_PROVISIONAL"})
    return item,(t,a,norm(text))


def select_citations(candidates,max_citations,max_chars,direct_mode):
    # Each exact citation span remains separate; multiple retrieval chunks for the same full witness collapse only here.
    unique={}
    def base_key(pair):
        x,_=pair;sig=x["match_signals"]
        rank=x["retrieval_rank"] if x["retrieval_rank"] is not None else 10**6
        return tuple(-q for q in match_strength(sig))+(rank,x["source_row_zero_based"],x["citation_key"])
    for item,signature in candidates:
        key=item["citation_key"]
        previous=unique.get(key)
        if previous is None or base_key((item,signature))<base_key(previous):
            unique[key]=(item,signature)
    pending=sorted(unique.values(),key=base_key)
    selected=[];chars=0;authors=set();texts=set();datasets=set();targets=set();vector_seen=set()
    while pending and len(selected)<max_citations:
        eligible=[(x,sig) for x,sig in pending if chars+len(x["passage"])<=max_chars]
        if not eligible:break
        def key(pair):
            x,(t,a,body)=pair
            sig=x["match_signals"]
            target=tuple(sig["title_exact"]+sig["title_prefix"]+sig["quote_matches"])
            # Diversity is explicitly for presenting evidence, not assessing historical source reliability.
            if direct_mode:
                return (0 if not selected else -int(bool(set(target)-targets)),
                        -int(a not in authors),-int((a,body) not in texts),
                        -int(x["source_dataset_id"] not in datasets),*base_key(pair))
            return (-int(x["vector_id"] not in vector_seen),*base_key(pair))
        best=min(eligible,key=key)
        pending.remove(best)
        x,(t,a,body)=best
        x=dict(x);x["citation_id"]=f"E{len(selected)+1:02d}"
        selected.append(x);chars+=len(x["passage"])
        authors.add(a);texts.add((a,body));datasets.add(x["source_dataset_id"]);vector_seen.add(x["vector_id"])
        targets.update(x["match_signals"]["title_exact"]+x["match_signals"]["title_prefix"]+x["match_signals"]["quote_matches"])
    return selected,len(unique),chars


def context_records(items):
    return [{"citation_id":x["citation_id"],"recorded_title":x["title_as_recorded"],
             "recorded_author":x["author_as_recorded"],"dataset":x["source_dataset_id"],
             "source_record_locator":x["source_record_locator"],
             "occurrence_locator":x["occurrence_locator"],
             "scope":x["passage_scope"],"historical_approval":False,
             "candidate_conflict_flags":x["candidate_conflict_flags"],"passage":x["passage"]} for x in items]


def evidence_summary(items,norm):
    authors=sorted({norm(x["author_as_recorded"] or "") for x in items if x["author_as_recorded"]})
    raw_hashes=sorted({x["passage_sha256"] for x in items})
    normalized_count=len({norm(x["passage"]) for x in items})
    flags=sorted({f for x in items for f in (x["candidate_conflict_flags"] or [])})
    return {"recorded_author_names":authors,
            "recorded_author_names_as_recorded":sorted({x["author_as_recorded"] for x in items if x["author_as_recorded"]}),
            "author_name_comparison_scope":"search_normalized_only",
            "distinct_passage_sha256_count":len(raw_hashes),
            "distinct_search_normalized_passage_count":normalized_count,
            "source_datasets":sorted({x["source_dataset_id"] for x in items}),
            "candidate_conflict_flags":flags,
            "multiple_recorded_author_names":len(authors)>1,
            "multiple_distinct_passages":normalized_count>1,
            "scope":"Observed selected evidence only; different passages may be different poems, not necessarily variants."}


def validate_pack(engine,pack):
    items=pack["citations"]; ids=[x["citation_id"] for x in items]
    req(pack["selected_citation_count"]==len(items),"Citation count changed")
    req(pack["query_hints"]==hints(pack["question"],pack["filters"],engine.norm),"Query hints changed")
    req(ids==[f"E{i+1:02d}" for i in range(len(items))],"Citation IDs invalid")
    req(len({x["citation_key"] for x in items})==len(items),"Duplicate citation key")
    req(len(items)<=pack["limits"]["max_citations"],"Citation count exceeds budget")
    req(sum(len(x["passage"]) for x in items)==pack["selected_passage_characters"]<=pack["limits"]["max_passage_characters"],
        "Passage budget mismatch")
    for x in items:
        row=engine.db.execute("SELECT payload FROM documents WHERE document_id=?",(x["document_id"],)).fetchone()
        req(row is not None,"Citation document missing")
        d=json.loads(row[0]);h.validate_doc(d)
        for k in LINEAGE_KEYS: req(x.get(k)==d.get(k),f"Citation field changed: {k}")
        s,e=x["passage_start_char"],x["passage_end_char_exclusive"]
        req(0<=s<e<=len(d["source_text"]) and d["source_text"][s:e]==x["passage"]
            and p.text_hash(x["passage"])==x["passage_sha256"],"Cited passage changed")
        req(x["citation_key"]=="EV-"+p.text_hash(h.compact([d["document_id"],s,e,x["passage_sha256"]])),
            "Citation key changed")
        req(x["historical_approval"] is False,"Historical conclusion introduced")
        chunk=engine.db.execute("SELECT vector_id,document_id,start_char,end_char,excerpt_sha,excerpt FROM chunks WHERE chunk_id=?",
                                (x["retrieved_chunk_id"],)).fetchone()
        req(chunk is not None and chunk[:5]==(x["vector_id"],x["document_id"],*x["retrieved_chunk_span"],x["retrieved_chunk_sha256"]),
            "Cited chunk association changed")
        cs,ce=x["retrieved_chunk_span"]
        req(d["source_text"][cs:ce]==chunk[5] and p.text_hash(chunk[5])==chunk[4],"Retrieved chunk bytes changed")
        if x["passage_scope"]=="FULL_SOURCE_OCCURRENCE":
            req(s==0 and e==len(d["source_text"]) and e<=FULL_SOURCE_MAX,"Full occurrence scope mismatch")
        else:
            req(x["passage_scope"]=="VERBATIM_CHUNK" and (s,e)==(cs,ce),"Chunk passage scope mismatch")
        f=pack["filters"]; norm=engine.norm
        expected_signals=match_signals(norm(d["title_as_recorded"] or ""),norm(chunk[5]),pack["query_hints"])
        req(x["match_signals"]==expected_signals,"Citation match signals changed")
        if f.get("title"):req(norm(d["title_as_recorded"] or "")==norm(f["title"]),"Citation title filter violated")
        if f.get("author"):req(norm(d["author_as_recorded"] or "")==norm(f["author"]),"Citation author filter violated")
        if f.get("dataset"):req(d["source_dataset_id"]==f["dataset"],"Citation dataset filter violated")
        if f.get("quote"):req(norm(f["quote"]) in norm(x["passage"]),"Citation quote filter violated")
    req(pack["model_context"]==context_records(items),"Model context disagrees with provenance citations")
    req(pack["evidence_summary"]==evidence_summary(items,engine.norm),"Evidence summary changed")
    if pack["status"] in ("NO_ELIGIBLE_SOURCE","NO_DIRECT_EVIDENCE","EVIDENCE_BUDGET_EXHAUSTED"):
        req(not items,"Abstention pack contains citations")
    else: req(bool(items),"Nonempty evidence status without citations")
    return True


def prepare_evidence(engine,question,filters=None,max_citations=MAX_CITATIONS,max_chars=TEXT_BUDGET):
    start=time.perf_counter();filters=dict(filters or {})
    req(type(max_citations) is int and 1<=max_citations<=MAX_CITATIONS,"Invalid citation limit")
    req(type(max_chars) is int and 1<=max_chars<=TEXT_BUDGET,"Invalid passage budget")
    qh=hints(question,filters,engine.norm)
    specific=bool(qh["titles"] or qh["quotes"])
    base=engine.retrieve(question,filters,top_k=BASE_TOP,depth=h.CHANNEL_DEPTH,mode="hybrid")
    allowed=engine.allowed(filters)
    direct=direct_groups(engine,qh,allowed) if specific and base["eligible_vector_count"] else {}
    if not base["eligible_vector_count"]:
        status="NO_ELIGIBLE_SOURCE";groups=[]
    elif specific and not direct:
        status="NO_DIRECT_EVIDENCE";groups=[]
    else:
        status="DIRECT_EVIDENCE_RETRIEVED" if direct else "RETRIEVAL_CANDIDATES_ONLY"
        groups=candidate_pool(base["results"],direct,engine,filters,MAX_DIRECT_GROUPS)
    candidates=[]
    for group in groups:
        for witness in group["witnesses"]:
            item,sig=hydrate(engine,group,witness,qh,filters)
            if specific and not has_direct(item["match_signals"]):continue
            candidates.append((item,sig))
    selected,unique,chars=select_citations(candidates,max_citations,max_chars,bool(direct))
    if not selected and status in ("DIRECT_EVIDENCE_RETRIEVED","RETRIEVAL_CANDIDATES_ONLY"):
        status="EVIDENCE_BUDGET_EXHAUSTED" if candidates else "NO_DIRECT_EVIDENCE"
    pack={"schema_version":"1.0.0","method":METHOD,"status":status,"question":question,"filters":filters,
          "query_hints":qh,"initial_retrieval_top_vector_ids":[g["vector_id"] for g in base["results"]],
          "initial_retrieval_query_seconds":base["query_seconds"],"eligible_vector_count":base["eligible_vector_count"],
          "direct_match_vector_groups":len(direct),"considered_vector_groups":len(groups),
          "direct_pool_truncated":len(direct)>len(groups) if bool(direct) else False,
          "candidate_witness_spans":len(candidates),"distinct_citation_spans":unique,
          "selected_citation_count":len(selected),"selected_passage_characters":chars,
          "limits":{"max_citations":max_citations,"max_passage_characters":max_chars,
                    "actual_qwen_token_budget_validated":False},
          "citations":selected,"model_context":context_records(selected),
          "evidence_summary":evidence_summary(selected,engine.norm),
          "generation_policy":"ABSTAIN_NO_EVIDENCE" if not selected else "USE_ONLY_CITED_EVIDENCE_OR_ABSTAIN",
          "historical_adjudication_completed":False,
          "interpretation":"Candidate provenance only. Do not merge passages, infer historical author identity, "
                           "treat a source occurrence as a complete poem automatically, or claim exhaustive variant coverage.",
          "elapsed_seconds":round(time.perf_counter()-start,4)}
    validate_pack(engine,pack)
    return pack


def diagnostics(engine):
    tests=[
        ("title_family","李白《静夜思》的不同来源原文与出处",{"author":"李白"},"DIRECT_EVIDENCE_RETRIEVED"),
        ("strict_title","李白《静夜思》的原文与出处是什么？",{"title":"静夜思","author":"李白"},"DIRECT_EVIDENCE_RETRIEVED"),
        ("quote","床前明月光出自哪首唐诗？",{},"DIRECT_EVIDENCE_RETRIEVED"),
        ("quote2","春眠不觉晓出自哪里？",{"quote":"春眠不觉晓"},"DIRECT_EVIDENCE_RETRIEVED"),
        ("collection_conflict","《江行无题》的不同记录及作者归属",{},"DIRECT_EVIDENCE_RETRIEVED"),
        ("semantic","写月夜思乡的唐诗有哪些？",{},"RETRIEVAL_CANDIDATES_ONLY"),
        ("no_source","请检索静夜思",{"author":"PR05不存在作者ZYX987654321"},"NO_ELIGIBLE_SOURCE"),
        ("no_direct","《PR05绝对不存在的题名ZYX987654321》的原文是什么？",{},"NO_DIRECT_EVIDENCE"),
    ]
    packs=[]
    for name,q,f,expected in tests:
        result=prepare_evidence(engine,q,f)
        req(result["status"]==expected,f"Diagnostic {name}: unexpected evidence state {result['status']}")
        if name=="title_family":
            req(result["evidence_summary"]["distinct_search_normalized_passage_count"]>=2,
                "Observed title-family text differences not represented")
        if name=="collection_conflict":
            names=set(result["evidence_summary"]["recorded_author_names"])
            req({"钱起","钱珝"}<=names,"Both recorded Jiangxing attributions not represented")
        print(f"[OK] {name}: {result['status']} | {result['direct_match_vector_groups']} direct groups | "
              f"{result['selected_citation_count']} citations | {result['elapsed_seconds']:.3f}s",flush=True)
        for x in result["citations"][:3]:
            print(" ",x["citation_id"],x["title_as_recorded"],"|",x["author_as_recorded"],"|",
                  x["source_dataset_id"],"|",x["passage"][:100].replace("\n"," / "),flush=True)
        packs.append({"case":name,"pack":result})
    return {"status":"PASSED","cases":packs,"interpretation":"Eight real evidence-pack diagnostics, not held-out accuracy or generation tests."}


def run(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    corpus,indexdir,hybriddir,model,server=(getattr(args,n).resolve() for n in ("corpus","indexdir","hybriddir","model","server"))
    t=time.monotonic()
    with b.exclusive_lock(output/"build.lock"):
        pins=verify_inputs(corpus,indexdir,hybriddir,model,server)
        final=output/REPORT
        if final.exists():
            report=b.read_json(final)
            req(report["status"]=="PASSED" and report["input_pins"]==pins,"Completed report identity mismatch")
            req(set(report["output_artifact_sha256"])=={PACKS},"Completed evidence manifest mismatch")
            req(p.digest(output/PACKS)==report["output_artifact_sha256"][PACKS],"Evidence artifact hash changed")
            print("[OK] Existing evidence report and output hashes verified.",flush=True)
            return report
        conv=h.load_converter()
        b.load_faiss()
        stamp=b.utc().replace(":","").replace("+","_").replace(".","_")
        logs=output/"attempts"/stamp;logs.mkdir(parents=True,exist_ok=False)
        try:
            with b.local_server(server,model,logs) as client:
                smok=b.smoke(client)
                engine=h.open_engine(hybriddir/h.HDB,indexdir,client,conv)
                try: diag=diagnostics(engine)
                finally: engine.close()
            b.atomic_json(output/PACKS,diag)
            req(verify_inputs(corpus,indexdir,hybriddir,model,server)==pins,"Accepted inputs changed")
            report={"stage":"PR05-05","status":"PASSED","generated_at":b.utc(),"input_pins":pins,
                    "evidence_cases":len(diag["cases"]),"evidence_diagnostic_status":"PASSED",
                    "diagnostic_case_status":{c["case"]:c["pack"]["status"] for c in diag["cases"]},
                    "citation_count_total":sum(c["pack"]["selected_citation_count"] for c in diag["cases"]),
                    "citation_provenance_validated":True,"source_inputs_unchanged":True,
                    "learned_reranker_used":False,"historical_adjudication_completed":False,
                    "generation_evaluated":False,"held_out_accuracy_evaluated":False,
                    "actual_qwen_token_budget_validated":False,"smoke_test":smok,
                    "elapsed_seconds":round(time.monotonic()-t,3),
                    "output_artifact_sha256":{PACKS:p.digest(output/PACKS)},
                    "interpretation":"Citation and source-aware evidence selection validated; no model answer generation yet."}
            b.atomic_json(final,report)
            b.atomic_json(logs/"attempt_report.json",{"status":"PASSED","finished_at":b.utc()})
            return report
        except BaseException as exc:
            b.atomic_json(logs/"attempt_report.json",{"status":"FAILED","error":str(exc) or type(exc).__name__,"finished_at":b.utc()})
            raise


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","indexdir","hybriddir","model","server","output"):
        pa.add_argument("--"+name,type=Path,required=True)
    args=pa.parse_args()
    try:
        report=run(args);print(json.dumps(report,ensure_ascii=False,indent=2))
        print("PR05-05 EVIDENCE AND CITATION PACKS PASSED")
    except (Exception,KeyboardInterrupt) as exc:
        print("PR05-05 STOPPED: "+(str(exc) or type(exc).__name__),file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
