#!/usr/bin/env python3
"""PR05-04: persistent Chinese BM25 + exact dense + structured-source retrieval."""
from __future__ import annotations
from contextlib import closing
import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import probe_pr05_03_embedding as p
import build_pr05_03b_vector_index as b

METHOD="pr05-04-hybrid-v1"
DOC_COUNT=149028
CHUNK_COUNT=150939
VECTOR_COUNT=130315
DOC_SHA="289f615320cb090c8af2233329eaac5ebde78d3a36848588afee6b69e06f8e3f"
CORPUS_REPORT_SHA="e62876d382588eb43339509b284a40b5e3c184efd72a16cf917662dd873eeeef"
UPSTREAM_HASHES={
    "vectors.sqlite3":"d3a2d8582b91edd763b4c1b3e32d8ec7c94a785873712f9d280a12e5db9607b4",
    "vectors.faiss":"6ee16fff448fda9c25de3e0b548717efb09023cb13cbd9b15eae890608c7d884",
}
SERVER_SHA="995f66222bbfe5118c35ebc4e4850e8569ac630770dfc80bc86acd95b14c7aa3"
HDB="hybrid.sqlite3"
REPORT="pr05_04_report.json"
DIAGNOSTICS="retrieval_diagnostics.json"
RRF_K=60
CHANNEL_DEPTH=100
TITLE_RE=re.compile(r"《([^》]{1,80})》")
QUOTE_RE=re.compile(r"[“「『]([^”」』]{1,48})[”」』]")
DATASETS={"openqts","chinese_poetry_b1","chinese_poetry_b2"}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def rodb(path):
    c=sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    c.execute("PRAGMA query_only=ON")
    return c

def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"))

def normalize(value,converter):
    req(isinstance(value,str),"Search normalization expects text")
    s=converter(unicodedata.normalize("NFKC",value)).casefold()
    return "".join(ch for ch in s if unicodedata.category(ch)[0] in "LN")

def tokens(s):
    # Encoded code points keep token boundaries deterministic under unicode61.
    unigrams=["u"+format(ord(ch),"06x") for ch in s]
    bigrams=["b"+format(ord(a),"06x")+format(ord(z),"06x") for a,z in zip(s,s[1:])]
    return unigrams,bigrams

def index_tokens(s):
    u,v=tokens(s)
    return " ".join(u+v)

def match_query(s,kind):
    items=[]
    for piece in s.split():
        u,v=tokens(piece)
        items.extend(v if kind=="bigram" else u)
    return " OR ".join(dict.fromkeys(items))

def rrf(channels,k=RRF_K):
    scores=defaultdict(float); ranks=defaultdict(dict)
    for name,ids in channels.items():
        req(len(ids)==len(set(ids)),f"Duplicate vector ID in {name}")
        for rank,vid in enumerate(ids,1):
            scores[vid]+=1/(k+rank); ranks[vid][name]=rank
    return [(vid,scores[vid],ranks[vid]) for vid in sorted(scores,key=lambda x:(-scores[x],x))]

def load_converter():
    from opencc import OpenCC
    from importlib.metadata import version
    req(version("opencc-python-reimplemented")=="0.1.7","OpenCC version mismatch")
    cc=OpenCC("t2s")
    req(cc.convert("靜夜思")== "静夜思","OpenCC conversion self-test failed")
    return cc.convert

def verify_inputs(corpus,indexdir,model,server):
    cr=b.read_json(corpus/"pr05_02_report.json")
    rr=b.read_json(indexdir/b.REPORT)
    req(p.digest(corpus/"pr05_02_report.json")==CORPUS_REPORT_SHA
        and cr["status"]=="PASSED" and cr["eligible_source_documents"]==DOC_COUNT
        and cr["retrieval_chunks"]==CHUNK_COUNT and cr["output_artifact_sha256"]["documents.jsonl"]==DOC_SHA
        and cr["output_artifact_sha256"]["chunks.jsonl"]==p.CORPUS_SHA
        and p.digest(corpus/"documents.jsonl")==DOC_SHA
        and p.digest(corpus/"chunks.jsonl")==p.CORPUS_SHA,"PR05-02 accepted input mismatch")
    req(rr["stage"]=="PR05-03B" and rr["status"]=="PASSED"
        and rr["source_chunk_count"]==CHUNK_COUNT and rr["vector_count"]==VECTOR_COUNT
        and rr["all_source_chunks_mapped"] is True
        and rr["full_corpus_token_budget_validated"] is True
        and rr["full_corpus_embeddings_built"] is True
        and rr["input_pins"]["chunks_sha256"]==p.CORPUS_SHA
        and rr["input_pins"]["model_sha256"]==p.MODEL_SHA
        and rr["input_pins"]["model_revision"]==p.MODEL_REV
        and rr["input_pins"]["server_settings"]==b.ARGS
        and rr["input_pins"]["server_binary_sha256"]==SERVER_SHA
        and rr["faiss_index"]["ntotal"]==VECTOR_COUNT
        and rr["faiss_index"]["dimension"]==p.DIM
        and rr["faiss_index"]["type"]=="IndexFlatIP"
        and rr["sqlite_integrity_check"]=="PASSED"
        and rr["source_and_model_unchanged"] is True
        and rr["output_artifact_sha256"]==UPSTREAM_HASHES,"PR05-03B accepted report mismatch")
    for name,sha in UPSTREAM_HASHES.items():
        req(p.digest(indexdir/name)==sha,f"Accepted index hash mismatch: {name}")
    req(not any((indexdir/(b.DB+s)).exists() for s in ("-wal","-journal","-shm")),"Upstream DB must remain finalized")
    req(model.name==p.MODEL_NAME and model.stat().st_size==p.MODEL_SIZE and p.digest(model)==p.MODEL_SHA,
        "BGE-M3 model hash mismatch")
    req(p.digest(server)==SERVER_SHA,"llama-server binary changed")
    req(p.digest(Path(p.__file__))==rr["input_pins"]["pilot_client_sha256"]
        and p.digest(Path(b.__file__))==rr["input_pins"]["builder_sha256"],"Accepted prior code changed")
    return {"method":METHOD,"corpus_report_sha256":CORPUS_REPORT_SHA,"documents_sha256":DOC_SHA,
            "chunks_sha256":p.CORPUS_SHA,"pr05_03b_report_sha256":p.digest(indexdir/b.REPORT),
            "upstream_index_sha256":UPSTREAM_HASHES,"model_sha256":p.MODEL_SHA,
            "server_sha256":SERVER_SHA,"builder_sha256":p.digest(Path(__file__)),
            "representation":"OpenCC t2s + NFKC + casefold + Unicode letters/numbers, search only",
            "opencc_version":"0.1.7","bm25_weights":[5.0,3.0,1.0],
            "rrf_k":RRF_K,"channel_depth":CHANNEL_DEPTH}

def schema(c):
    c.execute("PRAGMA foreign_keys=ON")
    c.executescript("""
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE documents(
            document_id TEXT PRIMARY KEY, dataset TEXT NOT NULL,
            title_norm TEXT NOT NULL, author_norm TEXT NOT NULL,
            occurrence_id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL);
        CREATE INDEX document_title ON documents(title_norm);
        CREATE INDEX document_author ON documents(author_norm);
        CREATE INDEX document_dataset ON documents(dataset);
        CREATE TABLE entries(vector_id INTEGER PRIMARY KEY,title_norm TEXT NOT NULL,
            author_norm TEXT NOT NULL,body_norm TEXT NOT NULL, search_sha TEXT NOT NULL);
        CREATE INDEX entry_title ON entries(title_norm);
        CREATE INDEX entry_author ON entries(author_norm);
        CREATE TABLE chunks(
            source_row INTEGER PRIMARY KEY,chunk_id TEXT NOT NULL UNIQUE,
            document_id TEXT NOT NULL REFERENCES documents(document_id),
            vector_id INTEGER NOT NULL REFERENCES entries(vector_id),
            start_char INTEGER NOT NULL,end_char INTEGER NOT NULL,
            excerpt TEXT NOT NULL,excerpt_sha TEXT NOT NULL);
        CREATE INDEX chunks_vector ON chunks(vector_id,source_row);
        CREATE INDEX chunks_document ON chunks(document_id);
        CREATE VIRTUAL TABLE lexical USING fts5(title,author,body,tokenize='unicode61');
    """)

def validate_doc(d):
    req(d["historical_approval"] is False and d["document_kind"]=="SOURCE_WITNESS","Invalid document scope")
    req(d["source_dataset_id"] in DATASETS,"Unknown source dataset")
    req(p.text_hash(d["source_text"])==d["source_text_sha256"],"Document source hash mismatch")
    req(isinstance(d["title_as_recorded"],(str,type(None))) and isinstance(d["author_as_recorded"],(str,type(None))),
        "Invalid recorded title/author")
    req(all(d.get(k) for k in ("document_id","source_record_id","source_occurrence_id","source_verbatim_text_version_id",
                               "candidate_work_id","work_version_id","provenance_evidence_id")),
        "Missing document provenance")

def search_text(doc,fragment):
    s=[]
    for label,key in (("题名（来源记录）","title_as_recorded"),("作者（来源记录）","author_as_recorded")):
        if doc[key]: s.append(label+"："+doc[key])
    s.append("原文片段：\n"+fragment)
    return "\n".join(s)

def build_database(target,documents_path,source,pins,conv,expected=(DOC_COUNT,CHUNK_COUNT,VECTOR_COUNT)):
    # Build a new database privately; publish only after full audit.
    req(not target.exists(),"Private build target already exists")
    c=sqlite3.connect(target)
    docs_n=chunks_n=entries_n=0; dataset_counts=Counter()
    try:
        c.execute("PRAGMA journal_mode=DELETE")
        c.execute("PRAGMA synchronous=FULL")
        schema(c)
        with c:
            for d in p.rows(documents_path):
                validate_doc(d)
                c.execute("INSERT INTO documents VALUES(?,?,?,?,?,?)",
                          (d["document_id"],d["source_dataset_id"],
                           normalize(d["title_as_recorded"] or "",conv),normalize(d["author_as_recorded"] or "",conv),
                           d["source_occurrence_id"],compact(d)))
                docs_n+=1
            req(docs_n==expected[0],"Unexpected document count")
            print(f"[OK] {docs_n:,} source documents loaded",flush=True)
            sql="""SELECT c.source_row_zero_based,c.chunk_id,c.document_id,c.source_dataset_id,
                   c.source_occurrence_id,c.source_verbatim_text_version_id,c.candidate_work_id,
                   c.start_char,c.end_char_exclusive,c.source_text_sha256,c.source_text,
                   c.vector_id,u.search_text,u.search_text_sha256
                   FROM chunks c JOIN unique_texts u ON c.vector_id=u.vector_id
                   ORDER BY c.vector_id,c.source_row_zero_based"""
            prev=None; current=None
            for row in source.execute(sql):
                (sr,cid,did,ds,oid,tvid,cwid,start,end,sha,frag,vid,search,search_sha)=row
                drow=c.execute("SELECT dataset,title_norm,author_norm,payload FROM documents WHERE document_id=?",(did,)).fetchone()
                req(drow is not None,"Chunk document missing")
                dataset,title,author,payload=drow; d=json.loads(payload)
                req(dataset==ds==d["source_dataset_id"] and oid==d["source_occurrence_id"]
                    and tvid==d["source_verbatim_text_version_id"] and cwid==d["candidate_work_id"],
                    "Chunk/document lineage mismatch")
                req(0<=start<end<=len(d["source_text"]) and d["source_text"][start:end]==frag
                    and p.text_hash(frag)==sha and search_text(d,frag)==search
                    and p.text_hash(search)==search_sha,"Chunk evidence/search text mismatch")
                if vid!=prev:
                    req(vid==entries_n,"Vector ID not contiguous")
                    body=normalize(frag,conv)
                    current=(title,author,frag,search_sha)
                    c.execute("INSERT INTO entries VALUES(?,?,?,?,?)",(vid,title,author,body,search_sha))
                    c.execute("INSERT INTO lexical(rowid,title,author,body) VALUES(?,?,?,?)",
                              (vid+1,index_tokens(title),index_tokens(author),index_tokens(body)))
                    prev=vid; entries_n+=1
                else:
                    req(current==(title,author,frag,search_sha),"Shared embedding text has inconsistent lexical fields")
                c.execute("INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?)",(sr,cid,did,vid,start,end,frag,sha))
                chunks_n+=1; dataset_counts[ds]+=1
                if chunks_n%25000==0: print(f"Indexed {chunks_n:,}/{expected[1]:,} chunks",flush=True)
            req((docs_n,chunks_n,entries_n)==expected,"Unexpected complete index counts")
            req(c.execute("SELECT COUNT(*) FROM documents d WHERE NOT EXISTS (SELECT 1 FROM chunks c WHERE c.document_id=d.document_id)").fetchone()[0]==0,
                "Orphaned document")
            req(c.execute("SELECT COUNT(*) FROM lexical").fetchone()[0]==entries_n,"FTS entry count mismatch")
            req(c.execute("SELECT COUNT(*) FROM entries e LEFT JOIN lexical f ON f.rowid=e.vector_id+1 WHERE f.rowid IS NULL").fetchone()[0]==0,
                "Missing lexical vector ID")
            req(c.execute("SELECT MIN(source_row),MAX(source_row) FROM chunks").fetchone()==(0,chunks_n-1),
                "Missing source row")
            req(c.execute("PRAGMA foreign_key_check").fetchone() is None,"Hybrid reference integrity failed")
            c.execute("INSERT INTO lexical(lexical) VALUES('integrity-check')")
            c.execute("INSERT INTO metadata VALUES('pins',?)",(compact(pins),))
            c.execute("INSERT INTO metadata VALUES('counts',?)",(compact({"documents":docs_n,"chunks":chunks_n,"vectors":entries_n,
                        "chunks_by_dataset":dict(dataset_counts)}),))
        req(c.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"SQLite integrity check failed")
        return {"documents":docs_n,"chunks":chunks_n,"vectors":entries_n,"chunks_by_dataset":dict(dataset_counts)}
    finally:
        c.close()

def check_database(path,pins,expected=(DOC_COUNT,CHUNK_COUNT,VECTOR_COUNT)):
    with closing(rodb(path)) as c:
        req(c.execute("PRAGMA quick_check").fetchall()==[("ok",)],"Hybrid quick check failed")
        req(json.loads(c.execute("SELECT value FROM metadata WHERE key='pins'").fetchone()[0])==pins,
            "Hybrid database pins mismatch")
        counts=json.loads(c.execute("SELECT value FROM metadata WHERE key='counts'").fetchone()[0])
        req(tuple(counts[k] for k in ("documents","chunks","vectors"))==expected,"Hybrid metadata counts mismatch")
        req(tuple(c.execute("SELECT COUNT(*) FROM "+t).fetchone()[0] for t in ("documents","chunks","entries","lexical"))
            ==(*expected,expected[2]),"Hybrid actual count mismatch")
        req(c.execute("PRAGMA foreign_key_check").fetchone() is None,"Hybrid DB foreign key problem")
        return counts

class HybridRetriever:
    """One query vector per request. RRF operates on vector groups; witness filters never merge source records."""
    def __init__(self,db,index,client,converter):
        self.db=rodb(db)
        self.index=index;self.client=client;self.conv=converter
        self.n=self.db.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
        req(self.index.ntotal==self.n and self.index.d==p.DIM,"FAISS dimension/count mismatch")
    def close(self):
        self.db.close()
    def norm(self,s):
        return normalize(s,self.conv)
    def filter_sql(self,filters):
        req(set(filters)<= {"title","author","quote","dataset"},"Unsupported filter")
        terms=[];params=[]
        for key,col in (("title","d.title_norm"),("author","d.author_norm")):
            if filters.get(key):
                val=self.norm(filters[key])
                req(bool(val),f"Empty normalized {key}")
                terms.append(col+"=?");params.append(val)
        if filters.get("dataset"):
            req(filters["dataset"] in DATASETS,"Unknown dataset filter")
            terms.append("d.dataset=?");params.append(filters["dataset"])
        if filters.get("quote"):
            quote=self.norm(filters["quote"])
            req(1<=len(quote)<=48,"Quote filter length must be 1..48 normalized characters")
            terms.append("instr(e.body_norm,?)>0");params.append(quote)
        return (" AND ".join(terms) if terms else "1=1",params)
    def allowed(self,filters):
        where,params=self.filter_sql(filters)
        if where=="1=1": return None
        return {r[0] for r in self.db.execute(
            "SELECT DISTINCT c.vector_id FROM chunks c JOIN documents d USING(document_id) "
            "JOIN entries e USING(vector_id) WHERE "+where,params)}
    def bm25(self,terms,allowed,depth):
        mode="none";out=[]
        for kind in ("bigram","unigram"):
            expr=match_query(terms,kind)
            if not expr: continue
            cur=self.db.execute("SELECT rowid-1,bm25(lexical,5.0,3.0,1.0) AS score FROM lexical "
                                "WHERE lexical MATCH ? ORDER BY score,rowid",(expr,))
            for vid,score in cur:
                if allowed is None or vid in allowed:
                    out.append((vid,-float(score)))
                    if len(out)>=depth: break
            cur.close()
            if out:
                mode=kind;break
        return out,mode
    def structured(self,title_hints,quote_hints,author_hint,allowed,depth):
        scores=Counter()
        for title in title_hints:
            for (vid,) in self.db.execute("SELECT vector_id FROM entries WHERE title_norm=?",(title,)):
                if allowed is None or vid in allowed: scores[vid]+=3
        for quote in quote_hints:
            for (vid,) in self.db.execute("SELECT vector_id FROM entries WHERE instr(body_norm,?)>0",(quote,)):
                if allowed is None or vid in allowed: scores[vid]+=2
        if author_hint:
            for (vid,) in self.db.execute("SELECT vector_id FROM entries WHERE author_norm=?",(author_hint,)):
                if allowed is None or vid in allowed: scores[vid]+=1
        # Stable ties; this is a retrieval signal only, never a historical adjudication.
        return sorted(scores,key=lambda v:(-scores[v],v))[:depth]
    def dense(self,question,allowed,depth):
        import numpy as np
        ts=self.client.tokenize(question)
        req(0<len(ts)<=p.TOKEN_LIMIT,"Query exceeds embedding token budget")
        vectors,_,_=self.client.embed_tokens([ts])
        q=np.asarray(vectors,dtype=np.float32)
        # Filter the complete dense ranking when strict witness filters exist.
        n=min(depth,self.n) if allowed is None else self.n
        scores,ids=self.index.search(q,n)
        out=[]
        for score,vid in zip(scores[0].tolist(),ids[0].tolist()):
            req(0<=vid<self.n and math.isfinite(score),"Invalid dense result")
            if allowed is None or vid in allowed:
                out.append((vid,float(score)))
                if len(out)>=depth: break
        return out,len(ts)
    def evidence(self,vid,filters):
        where,params=self.filter_sql(filters)
        sql="""SELECT c.chunk_id,c.source_row,c.start_char,c.end_char,c.excerpt,c.excerpt_sha,d.payload
               FROM chunks c JOIN documents d USING(document_id) JOIN entries e USING(vector_id)
               WHERE c.vector_id=? AND """+where+" ORDER BY c.source_row"
        result=[]
        for cid,sr,start,end,excerpt,sha,payload in self.db.execute(sql,(vid,*params)):
            d=json.loads(payload)
            req(d["source_text"][start:end]==excerpt and p.text_hash(excerpt)==sha,"Retrieved witness bytes mismatch")
            keys=("document_id","source_record_id","source_occurrence_id","source_dataset_id","source_dataset_name",
                  "source_release_id","source_partition_id","source_repository_url","source_doi","source_landing_page_url",
                  "source_record_locator","occurrence_locator","source_verbatim_text_version_id","source_text_sha256",
                  "title_as_recorded","author_as_recorded","candidate_work_id","work_entity_id","work_version_id",
                  "work_version_text_link_id","provenance_evidence_id","candidate_conflict_flags","historical_approval")
            ev={k:d.get(k) for k in keys}
            req(ev["historical_approval"] is False,"Unexpected historical assertion")
            ev.update({"chunk_id":cid,"source_row_zero_based":sr,"start_char":start,"end_char_exclusive":end,
                       "excerpt":excerpt,"excerpt_sha256":sha})
            result.append(ev)
        req(bool(result),"Fused result has no eligible source witnesses")
        return result
    def retrieve(self,question,filters=None,top_k=10,depth=CHANNEL_DEPTH,mode="hybrid"):
        t=time.perf_counter(); filters=dict(filters or {})
        req(isinstance(question,str) and 1<=len(question.strip())<=256,"Question must contain 1..256 characters")
        req(1<=top_k<=min(depth,50) and depth<=200,"Invalid retrieval limits")
        req(mode in ("hybrid","dense","bm25","structured"),"Invalid retrieval mode")
        normal=self.norm(question)
        req(bool(normal),"Question has no searchable characters")
        allowed=self.allowed(filters)
        if allowed is not None and not allowed:
            return {"question":question,"filters":filters,"mode":mode,"eligible_vector_count":0,
                    "results":[],"channel_counts":{},"query_seconds":round(time.perf_counter()-t,4),
                    "interpretation":"No eligible source witness; no fabricated answer."}
        titles=[self.norm(x) for x in TITLE_RE.findall(question)]
        quotes=[self.norm(x) for x in QUOTE_RE.findall(question)]
        if filters.get("title"): titles.append(self.norm(filters["title"]))
        if filters.get("quote"): quotes.append(self.norm(filters["quote"]))
        author_hint=self.norm(filters["author"]) if filters.get("author") else normal
        titles=list(dict.fromkeys(x for x in titles+[normal] if x))
        quotes=list(dict.fromkeys(x for x in quotes+([normal] if 4<=len(normal)<=48 else []) if x))
        # Explicit/hinted title or quote improves lexical query focus.
        focus=[self.norm(x) for x in TITLE_RE.findall(question)+QUOTE_RE.findall(question)]
        focus.extend(self.norm(filters[k]) for k in ("title","quote") if filters.get(k))
        lexical_terms=" ".join(dict.fromkeys(x for x in focus if x)) or normal
        # Use per-component bigrams; never add pairs across distinct hints.
        dense=[];lex=[];struct=[];q_tokens=None;lex_mode="none"
        if mode in ("hybrid","dense"): dense,q_tokens=self.dense(question,allowed,depth)
        if mode in ("hybrid","bm25"): lex,lex_mode=self.bm25(lexical_terms,allowed,depth)
        if mode in ("hybrid","structured"): struct=self.structured(titles,quotes,author_hint,allowed,depth)
        channels={"dense":[v for v,_ in dense],"bm25":[v for v,_ in lex],"structured":struct}
        dense_map=dict(dense);lex_map=dict(lex)
        results=[]
        for vid,score,ranks in rrf(channels)[:top_k]:
            witnesses=self.evidence(vid,filters)
            results.append({"rank":len(results)+1,"vector_id":vid,"rrf_score":score,
                            "channel_ranks":ranks,"dense_similarity":dense_map.get(vid),
                            "bm25_score":lex_map.get(vid),"source_witness_count":len(witnesses),
                            "witnesses":witnesses})
        return {"question":question,"filters":filters,"mode":mode,
                "eligible_vector_count":self.n if allowed is None else len(allowed),
                "channel_counts":{k:len(v) for k,v in channels.items()},"query_tokens":q_tokens,
                "lexical_mode":lex_mode,"results":results,"query_seconds":round(time.perf_counter()-t,4),
                "interpretation":"Ranked retrieval candidates; source metadata as recorded; historical identities unresolved."}

def diagnostics(engine):
    cases=[
        ("title_author","李白《静夜思》的原文与出处是什么？",{"title":"静夜思","author":"李白"},True),
        ("quote","床前明月光出自哪首唐诗？",{"quote":"床前明月光"},True),
        ("quote_2","春眠不觉晓出自哪里？",{"quote":"春眠不觉晓"},True),
        ("variant_title","《江行无题》的不同记录",{},True),
        ("semantic","写月夜思乡的唐诗有哪些？",{},True),
        ("negative_filter","请检索静夜思",{"author":"PR05不存在作者ZYX987654321"},False),
    ]
    reports=[]
    for name,q,filters,positive in cases:
        r=engine.retrieve(q,filters,top_k=5)
        req(bool(r["results"])==positive,f"Diagnostic {name}: expected nonempty/empty result mismatch")
        for item in r["results"]:
            for ev in item["witnesses"]:
                if filters.get("title"): req(engine.norm(ev["title_as_recorded"] or "")==engine.norm(filters["title"]),"Title filter violated")
                if filters.get("author"): req(engine.norm(ev["author_as_recorded"] or "")==engine.norm(filters["author"]),"Author filter violated")
                if filters.get("quote"): req(engine.norm(filters["quote"]) in engine.norm(ev["excerpt"]),"Quote filter violated")
        print(f"[OK] {name}: {len(r['results'])} vector groups, {r['query_seconds']:.3f}s",flush=True)
        if r["results"]:
            first=r["results"][0]; ev=first["witnesses"][0]
            print("  Top source:", ev["title_as_recorded"], "|", ev["author_as_recorded"],
                  "|", ev["source_dataset_id"], "|", ev["excerpt"][:100].replace("\n"," / "),flush=True)
        reports.append({"case":name,"structural_check":"PASSED","retrieval":r})
    # Channel ablation executes real retrieval, but no gold labels or accuracy claims.
    ablations=[]
    for mode in ("dense","bm25","structured","hybrid"):
        r=engine.retrieve("李白《静夜思》的原文与出处是什么？",{},top_k=5,mode=mode)
        ablations.append({"mode":mode,"retrieval":r})
    return {"status":"PASSED","cases":reports,"channel_ablation":ablations,
            "interpretation":"Diagnostic examples and strict-filter checks only; not a held-out retrieval benchmark."}

def open_engine(db,indexdir,client,conv):
    import faiss
    faiss.omp_set_num_threads(8)
    index=faiss.read_index(str(indexdir/b.INDEX))
    req(index.metric_type==faiss.METRIC_INNER_PRODUCT and index.ntotal==VECTOR_COUNT and index.d==p.DIM,
        "Dense index metadata mismatch")
    return HybridRetriever(db,index,client,conv)

def run(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    corpus,indexdir,model,server=(getattr(args,n).resolve() for n in ("corpus","indexdir","model","server"))
    begun=time.monotonic()
    with b.exclusive_lock(output/"build.lock"):
        pins=verify_inputs(corpus,indexdir,model,server)
        conv=load_converter()
        b.load_faiss()
        reportpath=output/REPORT; db=output/HDB
        if reportpath.exists():
            prior=b.read_json(reportpath)
            req(prior["status"]=="PASSED" and prior["input_pins"]==pins,"Completed report identity mismatch")
            req(set(prior["output_artifact_sha256"])=={HDB,DIAGNOSTICS},"Completed report artifact list mismatch")
            for filename,sha in prior["output_artifact_sha256"].items():
                req(p.digest(output/filename)==sha,f"Artifact changed: {filename}")
            print("[OK] Existing PR05-04 report and artifact hashes verified.",flush=True)
            return prior
        stamp=b.utc().replace(":","").replace("+","_").replace(".","_")
        logs=output/"attempts"/stamp;logs.mkdir(parents=True,exist_ok=False)
        try:
            if not db.exists():
                tmp=output/(HDB+"."+stamp+".partial")
                src=rodb(indexdir/b.DB)
                try: counts=build_database(tmp,corpus/"documents.jsonl",src,pins,conv)
                finally: src.close()
                os.replace(tmp,db)
            counts=check_database(db,pins)
            print("[OK] Persistent BM25, metadata and 150,939 witness links verified",flush=True)
            with b.local_server(server,model,logs) as client:
                smok=b.smoke(client)
                engine=open_engine(db,indexdir,client,conv)
                try: diag=diagnostics(engine)
                finally: engine.close()
            b.atomic_json(output/DIAGNOSTICS,diag)
            req(verify_inputs(corpus,indexdir,model,server)==pins,"Accepted inputs changed")
            report={"stage":"PR05-04","status":"PASSED","generated_at":b.utc(),"input_pins":pins,
                    "counts":counts,"normalization_scope":"search_only","historical_adjudication_completed":False,
                    "all_source_chunks_preserved":True,"faiss_reused_without_reembedding":True,
                    "retrieval_modes":["dense","bm25","structured","hybrid"],"retrieval_fusion":"RRF",
                    "smoke_test":smok,"diagnostic_cases":len(diag["cases"]),"diagnostic_status":"PASSED",
                    "channel_ablation_cases":len(diag["channel_ablation"]),"retrieval_accuracy_evaluated":False,
                    "source_inputs_unchanged":True,"elapsed_seconds":round(time.monotonic()-begun,3),
                    "output_artifact_sha256":{name:p.digest(output/name) for name in (HDB,DIAGNOSTICS)},
                    "interpretation":"Persistent hybrid retrieval and evidence lineage verified. No RAG generation or gold benchmark yet."}
            b.atomic_json(reportpath,report)
            b.atomic_json(logs/"attempt_report.json",{"status":"PASSED","finished_at":b.utc()})
            return report
        except BaseException as exc:
            b.atomic_json(logs/"attempt_report.json",{"status":"FAILED","error":str(exc) or type(exc).__name__,"finished_at":b.utc()})
            raise

def query(args):
    output=args.output.resolve()
    pins=verify_inputs(args.corpus,args.indexdir,args.model,args.server)
    prior=b.read_json(output/REPORT)
    req(prior["status"]=="PASSED" and prior["input_pins"]==pins and
        p.digest(output/HDB)==prior["output_artifact_sha256"][HDB],"Hybrid index not accepted")
    conv=load_converter()
    logs=output/"queries"/b.utc().replace(":","").replace("+","_").replace(".","_")
    logs.mkdir(parents=True,exist_ok=False)
    filters={k:getattr(args,k) for k in ("title","author","quote","dataset") if getattr(args,k)}
    with b.local_server(args.server.resolve(),args.model.resolve(),logs) as client:
        engine=open_engine(output/HDB,args.indexdir,client,conv)
        try: result=engine.retrieve(args.question,filters,args.top_k,mode=args.mode)
        finally: engine.close()
    b.atomic_json(logs/"query_result.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    sub=pa.add_subparsers(dest="command",required=True)
    for command in ("build","query"):
        ps=sub.add_parser(command)
        for name in ("corpus","indexdir","model","server","output"):
            ps.add_argument("--"+name,type=Path,required=True)
        if command=="query":
            ps.add_argument("--question",required=True)
            for k in ("title","author","quote","dataset"): ps.add_argument("--"+k)
            ps.add_argument("--top-k",type=int,default=5)
            ps.add_argument("--mode",choices=("dense","bm25","structured","hybrid"),default="hybrid")
    args=pa.parse_args()
    try:
        if args.command=="build":
            report=run(args);print(json.dumps(report,ensure_ascii=False,indent=2));print("PR05-04 HYBRID RETRIEVAL PASSED")
        else: query(args)
    except (Exception,KeyboardInterrupt) as exc:
        print("PR05-04 STOPPED: "+(str(exc) or type(exc).__name__),file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
