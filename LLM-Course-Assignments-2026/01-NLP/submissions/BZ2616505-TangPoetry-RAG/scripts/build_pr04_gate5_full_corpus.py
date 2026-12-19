#!/usr/bin/env python3
"""Full V1.0 -> provisional V1.1 snapshot; independently reconciled source data, disk-backed indexing."""
from __future__ import annotations
import argparse, hashlib, json, re, sqlite3, sys, tempfile, time, zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from contextlib import ExitStack
from jsonschema import Draft202012Validator, FormatChecker
import build_pr04_gate4_work_entities as g4

METHOD="pr04-gate5-full-source-bounded-v1"
BASELINE=g4.BASELINE
sid=g4.prior.stable_id
require=g4.require
sha_file=g4.sha_file
sha_text=g4.prev.text_audit.sha_text
normalize=g4.prev.text_audit.match_normalize
G4_REPORT="5698b415a59882e93ce439d874ddade468c8884e7a1163baa009aa93e8e37f39"
SOURCE_COUNTS={"openqts":48300,"chinese_poetry_b1":57607,"chinese_poetry_b2":43103}
SOURCE_HASHES={
 "openqts":"55639d1bd2fd54bc1d0d86e4f783203b212e48a80e97c1bb7831c578dfa6e576",
 "chinese_poetry_b1":"8415fab70543abd2999d862059c03f6d440f59336399cf063ac01f2b1dd15ba2",
 "chinese_poetry_b2":"f3e8fc707b5cfed34d0479f93e960d944ab7a7f81157cbdef34860b4a31a800a"}
PROFILE="match_nfkc_remove_whitespace_punctuation_v1"
BASE={
 "source_datasets":("source_dataset_id","source_dataset"),"source_records":("source_record_id","source_record"),
 "source_occurrences":("source_occurrence_id","source_occurrence"),"text_versions":("text_version_id","text_version"),
 "work_candidates":("candidate_work_id","work_candidate")}
OUT={
 "evidence":"evidence_id","text_segments":"text_segment_id","segmentation_decisions":"segmentation_decision_id",
 "author_names":"author_name_id","attribution_assertions":"attribution_assertion_id","title_assertions":"title_assertion_id",
 "candidate_decisions":"candidate_decision_id","work_entities":"work_entity_id","work_versions":"work_version_id",
 "work_version_text_links":"work_version_text_link_id","collection_memberships":"collection_membership_id",
 "candidate_relations":"candidate_relation_id","work_relations":"work_relation_id"}

def dump(x):return json.dumps(x,ensure_ascii=False,separators=(",",":"))
def canonical_hash(x):return sha_text(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")))
def read(path):
    with path.open(encoding="utf-8-sig") as f:
        for i,l in enumerate(f,1):
            require(bool(l.strip()),f"Unexpected blank line {path}:{i}")
            r=json.loads(l);require(isinstance(r,dict),f"Expected object {path}:{i}");yield r
def write(f,r):f.write(dump(r)+"\n")
def nonempty(x):
    return x if isinstance(x,str) and x.strip() else str(x) if type(x) is int else None
def author(payload):
    a=payload.get("author")
    return nonempty(a.get("recorded")) if isinstance(a,dict) else nonempty(a) if isinstance(a,str) else None
def segments(value):
    if isinstance(value,list):return [v if isinstance(v,str) else "" if v is None else json.dumps(v,ensure_ascii=False,sort_keys=True) for v in value]
    return [value] if isinstance(value,str) and value else []
def validator(path):
    s=json.loads(path.read_text(encoding="utf-8-sig"));Draft202012Validator.check_schema(s)
    return Draft202012Validator(s,format_checker=FormatChecker())
def check(v,r,label):
    error=next(v.iter_errors(r),None)
    require(error is None,f"Schema validation failed {label}: {error.message if error else ''}")
def full_pins(directory):
    return {k+".jsonl":sha_file(directory/(k+".jsonl")) for k in BASE}
def accepted_gate4(processed):
    g=next((p for p in sorted(processed.glob("pr04_gate4_*"),reverse=True) if (p/"gate4_report.json").is_file()
        and sha_file(p/"gate4_report.json")==G4_REPORT),None)
    require(g is not None,"Accepted Gate 4 report not found (exact report SHA-256 required)")
    r=g4.read_json(g/"gate4_report.json")
    require(r["status"]=="PASSED" and r["baseline_commit"]==BASELINE and r["historical_adjudication_completed"] is False
       and r["total_v1_1_records"]==4006 and len(r["output_artifact_sha256"])==20,"Wrong Gate 4 acceptance status")
    require(g4.prev.match(g,r["output_artifact_sha256"]),"Gate 4 output artifact changed")
    return g,r

def make_db(path):
    db=sqlite3.connect(path)
    db.executescript("""
    PRAGMA journal_mode=DELETE; PRAGMA synchronous=NORMAL; PRAGMA cache_size=-65536;
    CREATE TABLE ds(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
    CREATE TABLE rec(id TEXT PRIMARY KEY, ds TEXT NOT NULL, path TEXT NOT NULL, pos INTEGER NOT NULL, payload TEXT NOT NULL, UNIQUE(ds,path,pos));
    CREATE TABLE occ(id TEXT PRIMARY KEY, rec TEXT NOT NULL, cand TEXT, frag INTEGER NOT NULL, payload TEXT NOT NULL, UNIQUE(rec,frag));
    CREATE INDEX occ_cand ON occ(cand);
    CREATE TABLE tv(id TEXT PRIMARY KEY, occ TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, UNIQUE(occ,kind));
    CREATE TABLE cand(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
    CREATE TABLE witness(oid TEXT PRIMARY KEY, rid TEXT NOT NULL, cid TEXT, ds TEXT NOT NULL, partition TEXT NOT NULL, rawid TEXT NOT NULL, normid TEXT NOT NULL, rawhash TEXT NOT NULL, normalized TEXT NOT NULL, author TEXT, title TEXT, seq TEXT, source_evidence TEXT NOT NULL);
    CREATE INDEX witness_cid ON witness(cid);
    CREATE UNIQUE INDEX witness_rawid ON witness(rawid);
    CREATE TABLE workver(id TEXT PRIMARY KEY,oid TEXT NOT NULL UNIQUE);
    CREATE TABLE ids(kind TEXT NOT NULL,id TEXT NOT NULL,PRIMARY KEY(kind,id)) WITHOUT ROWID;
    """)
    return db
def one(db,sql,args):
    r=db.execute(sql,args).fetchone();require(r is not None,f"Missing indexed row: {str(args)[:200]}");return r
def obj(db,table,key):return json.loads(one(db,f"SELECT payload FROM {table} WHERE id=?",(key,))[0])
def index_input(db,directory,schema_dir):
    counts=Counter()
    for k,(pk,sch) in BASE.items():
        v=validator(schema_dir/(sch+".schema.json"));print(f"Indexing and validating {k}...",flush=True)
        for row in read(directory/(k+".jsonl")):
            check(v,row,k);i=row[pk]
            if k=="source_datasets": db.execute("INSERT INTO ds VALUES(?,?)",(i,dump(row)))
            elif k=="source_records":
                l=row["source_locator"];db.execute("INSERT INTO rec VALUES(?,?,?,?,?)",(i,row["source_dataset_id"],l["source_file_path"],l["record_index_zero_based"],dump(row)))
            elif k=="source_occurrences":
                frag=row["occurrence_locator"]["fragment_index_zero_based"]
                db.execute("INSERT INTO occ VALUES(?,?,?,?,?)",(i,row["source_record_id"],row["candidate_work_id"],-1 if frag is None else frag,dump(row)))
            elif k=="text_versions":db.execute("INSERT INTO tv VALUES(?,?,?,?)",(i,row["source_occurrence_id"],row["version_kind"],dump(row)))
            else:db.execute("INSERT INTO cand VALUES(?,?)",(i,dump(row)))
            counts[k]+=1
            if counts[k]%50000==0:print(f"  {counts[k]:,} rows",flush=True)
        db.commit()
    return dict(counts)

def snapshot_hash(directory,paths):
    h=hashlib.sha256()
    for p in paths:
        h.update(p.relative_to(directory).as_posix().encode("utf-8"));h.update(b"\0")
        h.update(sha_file(p).encode("ascii"));h.update(b"\n")
    return h.hexdigest()

def raw_items(value):
    if isinstance(value,list):return [(i,x) for i,x in enumerate(value) if isinstance(x,dict)]
    if isinstance(value,dict):
        for k in ("poems","records","data","items"):
            if isinstance(value.get(k),list):return raw_items(value[k])
        if value and all(isinstance(x,dict) for x in value.values()):return list(enumerate(value.values()))
    raise ValueError("Unrecognized raw record container.")

def raw_sources(root,db,verify_payloads=True):
    """Read real sources, compare the same manifest digest and every record coordinate/payload."""
    paths={
        "chinese_poetry_b1":root/"data/raw/chinese-poetry/全唐诗",
        "chinese_poetry_b2":root/"data/raw/chinese-poetry/御定全唐詩/json",
    }
    raw_counts={};hashes={}
    def compare(ds,rel,items):
        # Record coordinates are unique; counts and per-record canonical payload must agree.
        rows={i:json.loads(p) for i,p in db.execute("SELECT pos,payload FROM rec WHERE ds=? AND path=?",(ds,rel))}
        require(len(rows)==len(items),f"Raw record count mismatch: {rel}")
        for i,payload in items:
            require(i in rows and rows[i]["source_payload"]==payload and rows[i]["raw_record_sha256"]==canonical_hash(payload),
                    f"Raw payload mismatch: {rel}@{i}")
    for ds,dir in paths.items():
        files=sorted(dir.rglob("poet.tang.*.json")) if ds.endswith("b1") else sorted(p for p in dir.rglob("*.json") if p.stem.isdigit())
        require(files,f"Missing raw source directory {dir}")
        h=snapshot_hash(dir,files);require(h==SOURCE_HASHES[ds],f"Raw snapshot digest mismatch {ds}")
        hashes[ds]=h;n=0
        if verify_payloads:
            for p in files:
                items=raw_items(json.loads(p.read_text(encoding="utf-8-sig")))
                compare(ds,p.relative_to(root).as_posix(),items);n+=len(items)
            raw_counts[ds]=n
    archive=root/"data/raw/OpenQTS/OpenQTS.zip";h=sha_file(archive)
    require(h==SOURCE_HASHES["openqts"],"OpenQTS archive checksum mismatch");hashes["openqts"]=h
    if verify_payloads:
        with zipfile.ZipFile(archive) as z:
            items=raw_items(json.loads(z.read("output/all_poems.json").decode("utf-8-sig")))
        compare("openqts",archive.relative_to(root).as_posix()+"!/output/all_poems.json",items)
        raw_counts["openqts"]=len(items)
        require(raw_counts==SOURCE_COUNTS,f"Raw corpus count mismatch: {raw_counts}")
    return hashes,raw_counts

def record_id(r):
    l=r["source_locator"];return f'{r["source_dataset_id"]}@{r["source_release_id"]}:{l["source_file_path"]}#{l["source_native_id"] or "no-native-id"}@index:{l["record_index_zero_based"]}'
def partition(r):return f'{r["source_dataset_id"]}@{r["source_release_id"]}:{r["source_locator"]["source_file_path"]}'
def evidence_id(r):return sid("EVD",r["source_record_id"],r["raw_record_sha256"])
def entity_id(cid):return sid("WKE",g4.prior.METHOD,"EXACT_CANDIDATE",cid)
def version_id(cid,oid):return sid("WKV",g4.prior.METHOD,"SOURCE_WITNESS",entity_id(cid),oid)
def cand_id(norm):return "WKC-"+sha_text(PROFILE+"\0"+norm).upper() if norm else None

def validate_record(r,ds):
    p=r["source_payload"];f=r["extracted_fields"];l=r["source_locator"];key="poem" if r["source_dataset_id"]=="openqts" else "paragraphs"
    require(r["source_record_id"]==record_id(r) and r["source_release_id"]==ds["source_release_id"]
        and r["raw_record_sha256"]==canonical_hash(p) and r["integrity_status"]=="intact"
        and l["json_pointer"]=="/"+str(l["record_index_zero_based"])
        and f["content_field_name"]==key and f["text_segments_as_recorded"]==segments(p.get(key))
        and f["title_as_recorded"]==nonempty(p.get("title")) and f["author_name_as_recorded"]==author(p),
        "Source record identity, payload or extracted fields mismatch")
    return key,p.get(key),segments(p.get(key))

def validate_occurrence(o,r,raw,norm):
    rid=r["source_record_id"];oid=o["source_occurrence_id"];l=o["occurrence_locator"];f=r["extracted_fields"]
    key=f["content_field_name"];allseg=f["text_segments_as_recorded"];idx=l["fragment_index_zero_based"];base=r["source_locator"]["json_pointer"]+"/"+key
    if idx is None:
        expected=allseg;pointer=base
        require(o["occurrence_kind"]=="whole_record_poem" and o["segmentation_status"]=="source_native_unit","Unknown whole-record structure")
        require(oid==rid+"::self","Wrong whole-record occurrence ID")
    else:
        require(type(idx) is int and 0<=idx<len(allseg) and r["source_dataset_id"]=="chinese_poetry_b2"
            and r["source_locator"]["source_file_path"].rsplit("/",1)[-1] in {"239.json","712.json"}
            and f["title_as_recorded"]=="江行無題一百首" and f["author_name_as_recorded"] in {"錢起","錢珝"} and len(allseg)==100
            and o["occurrence_kind"]=="poem_within_collection_record" and o["segmentation_status"]=="rule_extracted"
            and l["source_sequence_label"]==str(idx+1) and o["part_index"]==idx+1 and o["total_parts"]==100,
            "Unapproved member extraction")
        expected=[allseg[idx]];pointer=base+"/"+str(idx)
        require(oid==rid+f"::paragraph:{idx:04d}","Wrong fragment occurrence ID")
    text="\n".join(expected);normalized=normalize(text)
    rawhash=sha_text(text);normhash=sha_text(normalized)
    ri="TV-"+sha_text(oid+"|source|"+rawhash)[:32].upper()
    ni="TV-"+sha_text(oid+"|"+PROFILE+"|"+normhash)[:32].upper()
    require(o["source_record_id"]==rid and l["json_pointer"]==pointer and l["fragment_field_name"]==key
        and o["title_as_recorded"]==f["title_as_recorded"] and o["author_name_as_recorded"]==f["author_name_as_recorded"]
        and l["source_title_as_recorded"]==o["title_as_recorded"] and l["source_volume_as_recorded"]==f["volume_as_recorded"]
        and o["author_metadata_as_recorded"]==f["author_metadata_as_recorded"],
        "Occurrence source metadata mismatch")
    require(set(o["text_version_ids"])=={ri,ni} and len(o["text_version_ids"])==2 and raw["text_version_id"]==ri and norm["text_version_id"]==ni
        and raw["source_occurrence_id"]==norm["source_occurrence_id"]==oid and raw["version_kind"]=="source_verbatim"
        and raw["text_segments"]==expected and raw["text_content"]==text and raw["text_sha256"]==rawhash and raw["is_source_verbatim"] is True
        and raw["parent_text_version_id"] is None and norm["version_kind"]=="match_normalized"
        and norm["text_content"]==normalized and norm["text_sha256"]==normhash and norm["normalization_profile_id"]==PROFILE
        and norm["parent_text_version_id"]==ri and norm["is_source_verbatim"] is False and norm["text_segments"]==([normalized] if normalized else [])
        and o["candidate_work_id"]==cand_id(normalized),"TextVersion or exact candidate lineage mismatch")
    return expected,normalized,pointer

def base_audit(db,strict=True):
    ds={i:json.loads(p) for i,p in db.execute("SELECT id,payload FROM ds")}
    if strict:
        require(set(ds)==set(SOURCE_HASHES),"Expected all three datasets")
        for k,v in ds.items():require(v["source_archive"]["sha256"]==SOURCE_HASHES[k],"Unexpected source snapshot")
    rc=Counter();oc=Counter();empty=Counter();flags=Counter()
    for rid,payload in db.execute("SELECT id,payload FROM rec"):
        r=json.loads(payload);validate_record(r,ds[r["source_dataset_id"]]);rc[r["source_dataset_id"]]+=1
        # Exactly one native record or exactly 100 members for the two explicit importer exceptions.
        fs=[x[0] for x in db.execute("SELECT frag FROM occ WHERE rec=? ORDER BY frag",(rid,))]
        expected_split=(r["source_dataset_id"]=="chinese_poetry_b2" and r["source_locator"]["source_file_path"].rsplit("/",1)[-1] in {"239.json","712.json"}
            and r["extracted_fields"]["title_as_recorded"]=="江行無題一百首" and r["extracted_fields"]["author_name_as_recorded"] in {"錢起","錢珝"}
            and len(r["extracted_fields"]["text_segments_as_recorded"])==100)
        require(fs==(list(range(100)) if expected_split else [-1]),"Missing, extra or changed source occurrences")
    for oid,rj,oj in db.execute("SELECT o.id,r.payload,o.payload FROM occ o JOIN rec r ON r.id=o.rec"):
        r,o=json.loads(rj),json.loads(oj);tv={k:json.loads(p) for k,p in db.execute("SELECT kind,payload FROM tv WHERE occ=?",(oid,))}
        require(set(tv)=={"source_verbatim","match_normalized"},"Missing/extra text versions")
        raw,norm=tv["source_verbatim"],tv["match_normalized"];_,n,_=validate_occurrence(o,r,raw,norm)
        if not n:empty["EMPTY_OR_WHITESPACE" if not raw["text_content"].strip() else "PUNCTUATION_OR_NORMALIZATION_EMPTY"]+=1
        if not o["author_name_as_recorded"]:flags["MISSING_AUTHOR"]+=1
        if not o["title_as_recorded"]:flags["MISSING_TITLE"]+=1
        oc[r["source_dataset_id"]]+=1
        db.execute("INSERT INTO witness VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",(oid,r["source_record_id"],o["candidate_work_id"],r["source_dataset_id"],partition(r),
            raw["text_version_id"],norm["text_version_id"],raw["text_sha256"],n,o["author_name_as_recorded"],o["title_as_recorded"],
            o["occurrence_locator"]["source_sequence_label"],evidence_id(r)))
    for oid,cid in db.execute("SELECT oid,cid FROM witness WHERE cid IS NOT NULL"):
        db.execute("INSERT INTO workver VALUES(?,?)",(version_id(cid,oid),oid))
    db.commit()
    nocc=sum(oc.values());num=lambda t:db.execute("SELECT count(*) FROM "+t).fetchone()[0]
    require(num("occ")==nocc and num("tv")==2*nocc,"Orphan occurrence or text version")
    require(db.execute("SELECT count(*) FROM witness w LEFT JOIN cand c ON w.cid=c.id WHERE w.cid IS NOT NULL AND c.id IS NULL").fetchone()[0]==0,"Unknown candidate pointer")
    if strict:
        require(dict(rc)==SOURCE_COUNTS and nocc==149208 and num("tv")==298416,"Full corpus counts differ from accepted source baseline")
        require(dict(empty)=={"EMPTY_OR_WHITESPACE":4,"PUNCTUATION_OR_NORMALIZATION_EMPTY":176},"Prior 180 no-candidate audit not reproduced")
    return {"source_record_counts":dict(rc),"source_occurrence_counts":dict(oc),"source_records":sum(rc.values()),"source_occurrences":nocc,
            "text_versions":num("tv"),"noncandidate_classification":dict(empty),"missing_metadata":dict(flags)}

def candidate_members(db,c):
    cid=c["candidate_work_id"];n=c["normalized_text"]
    m=list(db.execute("SELECT oid,rid,ds,partition,rawhash,normalized,author,title,seq,source_evidence FROM witness WHERE cid=? ORDER BY oid",(cid,)))
    require(m and n and cid==cand_id(n) and c["normalized_text_sha256"]==sha_text(n) and all(x[5]==n for x in m)
        and c["normalization_profile_id"]==PROFILE and c["historical_identity_confirmed"] is False and not c["resolved_work_id"]
        and c["candidate_status"]=="unverified" and c["review"]["status"]=="UNREVIEWED","Invalid exact candidate")
    vals=lambda i:sorted({x[i] for x in m if x[i]})
    require(c["source_occurrence_ids"]==vals(0) and c["source_record_ids"]==vals(1) and c["source_dataset_ids"]==vals(2)
        and c["source_partition_ids"]==vals(3) and c["author_names_as_recorded"]==vals(6) and c["title_variants_as_recorded"]==vals(7),"Candidate coverage or metadata differs")
    flags=[]
    if len(vals(6))>1:flags.append("AUTHOR_METADATA_CONFLICT")
    if len({x[8] for x in m if x[8] is not None})>1:flags.append("CROSS_SEQUENCE_ALIGNMENT")
    if len(vals(7))>1:flags.append("TITLE_VARIANT")
    if len(vals(4))>1:flags.append("TEXT_VARIANT")
    if len(vals(3))==1:flags.append("SINGLE_SOURCE_ONLY")
    priority="HIGH" if any(f in flags for f in ("AUTHOR_METADATA_CONFLICT","CROSS_SEQUENCE_ALIGNMENT")) else "MEDIUM" if len(vals(3))==1 else "LOW"
    require(c["conflict_flags"]==flags and c["review"]["priority"]==priority
          and c["candidate_basis"]==("exact_normalized_text_match" if len(vals(3))>1 else "single_source_only"),"Candidate flags or priority mismatch")
    return m,flags,priority

def pilot_mapping(db,g1,g4dir):
    """Reconcile accepted focused witness to full occurrence by identical raw snapshot coordinates, not Git ID."""
    oldrecs=g4.index(g4.read_jsonl(g1/"source_records.jsonl"),"source_record_id")
    oldocc=g4.index(g4.read_jsonl(g1/"source_occurrences.jsonl"),"source_occurrence_id")
    oldtv=g4.index(g4.read_jsonl(g1/"text_versions.jsonl"),"text_version_id")
    plans=g4.read_jsonl(g4dir/"lineage/source_witness_plan.jsonl")
    out={};prov={};groups=defaultdict(list)
    for w in plans:
        rr=oldrecs[w["source_record_id"]];l=rr["source_locator"];oid=w["source_occurrence_id"]
        ds=rr["source_dataset_id"]
        fr=json.loads(one(db,"SELECT payload FROM rec WHERE ds=? AND path=? AND pos=?",(ds,l["source_file_path"],l["record_index_zero_based"]))[0])
        require(fr["raw_record_sha256"]==rr["raw_record_sha256"] and fr["source_payload"]==rr["source_payload"],"Gate 4 source record payload changed")
        oo=oldocc[oid];frag=oo["occurrence_locator"]["fragment_index_zero_based"]
        fo=json.loads(one(db,"SELECT payload FROM occ WHERE rec=? AND frag=?",(fr["source_record_id"],-1 if frag is None else frag))[0])
        f_oid=fo["source_occurrence_id"]
        raw=json.loads(one(db,"SELECT payload FROM tv WHERE occ=? AND kind='source_verbatim'",(f_oid,))[0])
        norm=json.loads(one(db,"SELECT payload FROM tv WHERE occ=? AND kind='match_normalized'",(f_oid,))[0])
        oldraw=oldtv[w["source_verbatim_text_version_id"]];oldnorm=oldtv[w["normalized_text_version_id"]]
        require(fo["candidate_work_id"]==w["candidate_work_id"] and fo["occurrence_locator"]==oo["occurrence_locator"]
            and fo["title_as_recorded"]==oo["title_as_recorded"] and fo["author_name_as_recorded"]==oo["author_name_as_recorded"]
            and raw["text_content"]==oldraw["text_content"] and raw["text_segments"]==oldraw["text_segments"]
            and raw["text_sha256"]==w["source_verbatim_sha256"] and norm["text_content"]==oldnorm["text_content"]
            and norm["text_sha256"]==oldnorm["text_sha256"] and f_oid not in out,"Gate 4 witness is not exactly recoverable")
        fp=partition(fr);col=sid("WKE",g4.prior.METHOD,"SOURCE_COLLECTION",fp);wid=entity_id(w["candidate_work_id"]);vid=version_id(w["candidate_work_id"],f_oid)
        e=evidence_id(fr);old_e=w["provenance_evidence_id"]
        require(old_e not in prov or prov[old_e]==e,"Ambiguous provenance mapping");prov[old_e]=e
        row={"prior_source_occurrence_id":oid,"source_occurrence_id":f_oid,"prior_source_record_id":rr["source_record_id"],
             "source_record_id":fr["source_record_id"],"source_dataset_id":ds,"prior_source_partition_id":w["source_partition_id"],"source_partition_id":fp,
             "raw_payload_sha256":fr["raw_record_sha256"],"source_verbatim_sha256":raw["text_sha256"],"prior_text_version_id":oldraw["text_version_id"],
             "text_version_id":raw["text_version_id"],"candidate_work_id":w["candidate_work_id"],"work_entity_id":wid,
             "prior_work_version_id":w["planned_work_version_id"],"work_version_id":vid,
             "prior_collection_id":w["planned_parent_collection_id"],"collection_id":col,
             "prior_collection_membership_id":w["planned_collection_membership_id"],"collection_membership_id":sid("CLM",g4.prior.METHOD,col,wid,f_oid),
             "prior_provenance_evidence_id":old_e,"provenance_evidence_id":e,"sequence_no":int(w["sequence_as_recorded"]),
             "source_metadata_only":True,"historical_approval":False}
        require(wid==w["planned_child_work_entity_id"],"Candidate identity drift")
        out[f_oid]=row;groups[col].append(row)
    require(len(out)==400 and len(groups)==4 and len(prov)==202 and all(sorted(r["sequence_no"] for r in xs)==list(range(1,101)) for xs in groups.values()),"Incomplete focused regression mapping")
    return out,groups,prov

class Writer:
    def __init__(self,db,directory,schema_dir,stack,at):
        self.db=db;self.at=at;self.counts=Counter();self.directory=directory
        self.validators={p.name.removesuffix(".schema.json"):validator(p) for p in sorted(schema_dir.glob("*.schema.json"))}
        require(len(self.validators)==18 and set(OUT)<=set(self.validators),"Expected authoritative 18 V1.1 schemas")
        directory.mkdir()
        self.files={k:stack.enter_context((directory/(k+".jsonl")).open("x",encoding="utf-8",newline="\n")) for k in OUT}
    def add(self,k,record,prior=False):
        r=record if prior else {"schema_version":"1.1",**record,"created_at":self.at}
        check(self.validators[k],r,k)
        self.db.execute("INSERT INTO ids VALUES(?,?)",(k,r[OUT[k]]))
        write(self.files[k],r);self.counts[k]+=1
        return r
    def close(self):
        for f in self.files.values():f.flush();f.close()
        self.db.commit()
    def ref(self,k,i):
        if k in BASE:
            table={"source_datasets":"ds","source_records":"rec","source_occurrences":"occ","text_versions":"tv","work_candidates":"cand"}[k]
            found=self.db.execute("SELECT 1 FROM "+table+" WHERE id=?",(i,)).fetchone()
        else:found=self.db.execute("SELECT 1 FROM ids WHERE kind=? AND id=?",(k,i)).fetchone()
        require(found is not None,f"Dangling {k} reference: {str(i)[:200]}")
    def audit(self):
        """Read saved rows, check each schema and every populated reference to V1.0/V1.1, using SQLite."""
        counts=Counter();refs=0;semantic_checks=0
        simple={
         "evidence":{"source_record_id":"source_records"},
         "text_segments":{"source_occurrence_id":"source_occurrences","source_record_id":"source_records","segmentation_decision_id":"segmentation_decisions"},
         "segmentation_decisions":{"source_occurrence_id":"source_occurrences"},
         "attribution_assertions":{"subject_id":"source_occurrences","author_name_id":"author_names","source_record_id":"source_records"},
         "title_assertions":{"subject_id":"source_occurrences","source_record_id":"source_records"},
         "candidate_decisions":{"candidate_work_id":"work_candidates"},
         "work_entities":{},
         "work_versions":{"work_entity_id":"work_entities"},
         "work_version_text_links":{"work_version_id":"work_versions","text_version_id":"text_versions"},
         "collection_memberships":{"parent_work_entity_id":"work_entities","child_work_entity_id":"work_entities","source_occurrence_id":"source_occurrences"},
         "candidate_relations":{"source_candidate_work_id":"work_candidates","target_candidate_work_id":"work_candidates"},
         "work_relations":{"source_work_entity_id":"work_entities","target_work_entity_id":"work_entities"},
         "author_names":{},
        }
        arrays={
         "segmentation_decisions":{"text_segment_ids":"text_segments"},
         "author_names":{"source_record_ids":"source_records"},
         "candidate_decisions":{"affected_source_occurrence_ids":"source_occurrences"},
        }
        # IDs remain disk-backed. A second unique index checks every persisted row's primary key once.
        self.db.execute("CREATE TABLE audit_ids(kind TEXT,id TEXT,PRIMARY KEY(kind,id)) WITHOUT ROWID")
        for k in OUT:
            print(f"Auditing saved {k}...",flush=True)
            for r in read(self.directory/(k+".jsonl")):
                check(self.validators[k],r,k);self.db.execute("INSERT INTO audit_ids VALUES(?,?)",(k,r[OUT[k]]))
                self.ref(k,r[OUT[k]]);counts[k]+=1
                for f,target in simple[k].items():
                    if r.get(f) is not None:self.ref(target,r[f]);refs+=1
                for f,target in {**arrays.get(k,{}),"evidence_ids":"evidence"}.items():
                    for eid in r.get(f,[]):self.ref(target,eid);refs+=1
                if k=="text_segments":
                    oid=r["source_occurrence_id"]
                    rid,rawid,eid=one(self.db,"SELECT rid,rawid,source_evidence FROM witness WHERE oid=?",(oid,))
                    raw=json.loads(one(self.db,"SELECT payload FROM tv WHERE id=?",(rawid,))[0])
                    seq=r["sequence_no"]
                    require(r["source_record_id"]==rid and r["segmentation_decision_id"]==sid("SGD",METHOD,oid)
                         and 0<=seq<len(raw["text_segments"]) and r["source_text"]==raw["text_segments"][seq]
                         and r["source_text_sha256"]==sha_text(r["source_text"]) and r["evidence_ids"]==[eid],"Saved segment lineage mismatch")
                elif k=="segmentation_decisions":
                    require(r["segmentation_decision_id"]==sid("SGD",METHOD,r["source_occurrence_id"]),"Saved segmentation decision ID mismatch")
                elif k in ("attribution_assertions","title_assertions"):
                    au,title,rid,eid=one(self.db,"SELECT author,title,rid,source_evidence FROM witness WHERE oid=?",(r["subject_id"],))
                    require(r["source_record_id"]==rid and r["evidence_ids"]==[eid],"Saved metadata source mismatch")
                    if k=="attribution_assertions":
                        require(au and r.get("author_name_id")==sid("AUN",au),"Saved author label mismatch")
                    else:require(title and r["title_as_recorded"]==title,"Saved title mismatch")
                    require(r["subject_type"]=="SOURCE_OCCURRENCE" and "author_entity_id" not in r and (r.get("status") or r.get("assessment_status"))=="UNASSESSED","Historical assertion not allowed")
                elif k=="candidate_decisions":
                    require(r["outcome"]=="UNRESOLVED" and r["decision_status"]=="PROPOSED" and "resulting_work_entity_ids" not in r,"Historical decision not allowed")
                    require(r["candidate_decision_id"]==sid("CDS",METHOD,r["candidate_work_id"])
                         and r["affected_source_occurrence_ids"]==[x[0] for x in self.db.execute("SELECT oid FROM witness WHERE cid=? ORDER BY oid",(r["candidate_work_id"],))],"Saved candidate member coverage mismatch")
                elif k=="work_entities":
                    require(r["entity_status"]=="PROVISIONAL" and "preferred_title" not in r and "decision_id" not in r,"Canonical or confirmed entity not allowed")
                elif k=="work_versions":
                    require(r["version_status"]=="PROVISIONAL" and r["version_type"]=="SOURCE_ATTESTED","Historical or editorial version not allowed")
                    cid,h,eid=one(self.db,"SELECT w.cid,w.rawhash,w.source_evidence FROM workver v JOIN witness w ON v.oid=w.oid WHERE v.id=?",(r["work_version_id"],))
                    require(r["work_entity_id"]==entity_id(cid) and r["text_content_hash"]==h and r["evidence_ids"]==[eid],"Saved WorkVersion source hash/entity mismatch")
                elif k=="work_version_text_links":
                    require(r["link_role"]=="SOURCE_WITNESS" and r["link_status"]=="PROVISIONAL" and "text_version_id" in r and "text_segment_id" not in r
                         and one(self.db,"SELECT kind FROM tv WHERE id=?",(r["text_version_id"],))[0]=="source_verbatim","Invalid source link")
                    oid,cid,eid=one(self.db,"SELECT oid,cid,source_evidence FROM witness WHERE rawid=?",(r["text_version_id"],))
                    vid=version_id(cid,oid)
                    require(r["work_version_id"]==vid and r["work_version_text_link_id"]==sid("WVL",g4.prior.METHOD,vid,r["text_version_id"])
                         and r["evidence_ids"]==[eid],"Saved WorkVersion/TextVersion lineage mismatch")
                elif k=="collection_memberships":
                    require(r["sequence_scope"]=="SOURCE_SPECIFIC" and r["membership_status"]=="PROVISIONAL" and r["parent_work_entity_id"]!=r["child_work_entity_id"],"Invalid membership")
                    oid=r["source_occurrence_id"]
                    cid,part,seq,eid=one(self.db,"SELECT cid,partition,seq,source_evidence FROM witness WHERE oid=?",(oid,))
                    parent=sid("WKE",g4.prior.METHOD,"SOURCE_COLLECTION",part);child=entity_id(cid)
                    require(r["parent_work_entity_id"]==parent and r["child_work_entity_id"]==child
                        and r["sequence_no"]==int(seq) and r["collection_membership_id"]==sid("CLM",g4.prior.METHOD,parent,child,oid)
                        and r["evidence_ids"]==[eid],"Saved collection witness lineage mismatch")
                elif k in ("candidate_relations","work_relations"):
                    require(r["status"]=="PROPOSED","Confirmed relation not allowed")
                elif k=="evidence":
                    require(r["evidence_type"] in ("OTHER","ALGORITHM"),"Invented documentary evidence")
                    if r["evidence_type"]=="OTHER":
                        rec=obj(self.db,"rec",r["source_record_id"])
                        require(r["content_hash"]==rec["raw_record_sha256"] and r["evidence_id"]==evidence_id(rec),"Saved provenance evidence mismatch")
                semantic_checks+=1
            self.db.commit()
        require(dict(counts)==dict(self.counts),"Output row counts differ after writing")
        return {"status":"PASSED","schemas_checked":len(self.validators),"v1_0_schemas_checked":5,"v1_1_files_loaded":len(counts),
                "v1_1_records":sum(counts.values()),"references_checked":refs,"records_semantically_checked":semantic_checks,"schema_invalid_count":0,"errors":0,"warnings":0,
                "method":"disk-backed full snapshot schema, primary-key and reference audit with independently recomputed V1.0 lineage"}

def build(db,out,schema_dir,g4dir,pilot,groups,prov,stats,at):
    vdir=out/"v1_1";lineage=out/"lineage";lineage.mkdir()
    metrics=Counter();conflicts=Counter();priorities=Counter();names=defaultdict(set)
    pilot_candidates={x["candidate_work_id"] for x in pilot.values()}
    with ExitStack() as stack:
        writer=Writer(db,vdir,schema_dir,stack,at)
        ci=stack.enter_context((lineage/"candidate_entity_index.jsonl").open("x",encoding="utf-8",newline="\n"))
        wi=stack.enter_context((lineage/"source_witness_index.jsonl").open("x",encoding="utf-8",newline="\n"))
        ex=stack.enter_context((lineage/"noncandidate_exceptions.jsonl").open("x",encoding="utf-8",newline="\n"))
        pm=stack.enter_context((lineage/"gate4_witness_mapping.jsonl").open("x",encoding="utf-8",newline="\n"))
        rm=stack.enter_context((lineage/"gate4_relation_evidence_mapping.jsonl").open("x",encoding="utf-8",newline="\n"))
        print("Building all source provenance evidence...",flush=True)
        for rid,p in db.execute("SELECT id,payload FROM rec"):
            r=json.loads(p);e=evidence_id(r)
            writer.add("evidence",{"evidence_id":e,"evidence_type":"OTHER","evidence_scope":["SOURCE_PROVENANCE","SEGMENTATION","AUTHOR_ATTRIBUTION","TITLE"],
                "source_record_id":rid,"locator":{"json_pointer":r["source_locator"]["json_pointer"]},"content_hash":r["raw_record_sha256"],
                "independence_note":"One imported digital record, shared by all its occurrences; not independent historical corroboration.",
                "reliability_note":"Canonical JSON payload hash; source-preservation evidence only."})
        # Prior algorithm evidence refers to the verified focused calculation. Preserve it, never upgrade it to documentary evidence.
        old_evidence={r["evidence_id"]:r for r in read(g4dir/"v1_1/evidence.jsonl")}
        for e,r in old_evidence.items():
            if r["evidence_type"]=="ALGORITHM":writer.add("evidence",r,prior=True)
        print("Building complete source-bounded candidate entities...",flush=True)
        candidate_count=0;candidate_memberships=0
        for cid,p in db.execute("SELECT id,payload FROM cand ORDER BY id"):
            c=json.loads(p);m,flags,priority=candidate_members(db,c)
            conflicts.update(flags);priorities[priority]+=1;candidate_count+=1;candidate_memberships+=len(m)
            aid=sid("EVD",METHOD,"EXACT",cid);did=sid("CDS",METHOD,cid);wid=entity_id(cid)
            ev=sorted({x[-1] for x in m}|{aid})
            writer.add("evidence",{"evidence_id":aid,"evidence_type":"ALGORITHM","evidence_scope":["WORK_IDENTITY","TEXT_VARIANT"],
                "content_hash":c["normalized_text_sha256"],"independence_note":"Exact normalized-text computation on existing source records; not a new independent source.",
                "reliability_note":"Candidate membership, metadata conflicts and text hashes recomputed across all three datasets; historical work identity unresolved."})
            writer.add("candidate_decisions",{"candidate_decision_id":did,"candidate_work_id":cid,"outcome":"UNRESOLVED",
                "affected_source_occurrence_ids":[x[0] for x in m],"rationale":"Full-corpus exact normalized-text review only. Flags: "+(", ".join(flags) or "none"),
                "reviewer":"algorithm:"+METHOD,"evidence_ids":ev,"decision_status":"PROPOSED","decided_at":at})
            pilot_match=cid in pilot_candidates
            # Known focused poem units are the only ones given a poem type with prior explicit regression.
            writer.add("work_entities",{"work_entity_id":wid,"work_type":"SINGLE_POEM" if pilot_match else "UNKNOWN_COMPOSITE",
                "entity_status":"PROVISIONAL","identity_scope":"SOURCE_BOUNDED_EXACT_NORMALIZED_TEXT_GROUP_ONLY; HISTORICAL_IDENTITY_UNRESOLVED"+
                    ("; INCLUDES_PRIOR_FOCUSED_POEM_WITNESSES" if pilot_match else "; SINGLE_VS_COMPOSITE_UNRESOLVED"),"evidence_ids":ev})
            write(ci,{"candidate_work_id":cid,"work_entity_id":wid,"candidate_decision_id":did,"normalized_text_sha256":c["normalized_text_sha256"],
                "occurrence_count":len(m),"source_dataset_ids":c["source_dataset_ids"],"conflict_flags":flags,"priority":priority,
                "prior_gate4_candidate":pilot_match,"historical_approval":False})
            if candidate_count%20000==0:print(f"  {candidate_count:,} candidate groups",flush=True)
        require(candidate_memberships==db.execute("SELECT count(*) FROM witness WHERE cid IS NOT NULL").fetchone()[0],"Candidate memberships do not cover all eligible occurrences")
        for col,rows in sorted(groups.items()):
            writer.add("work_entities",{"work_entity_id":col,"work_type":"POEM_SEQUENCE","entity_status":"PROVISIONAL",
                "identity_scope":"FOCUSED_SOURCE_PARTITION_COLLECTION_ONLY; NOT_A_CANONICAL_HISTORICAL_COLLECTION",
                "evidence_ids":sorted({r["provenance_evidence_id"] for r in rows})})
        print("Building all source occurrences, metadata, segments and source-witness versions...",flush=True)
        for oid,rj,oj,rawj,normj in db.execute("""SELECT o.id,r.payload,o.payload,t.payload,n.payload FROM occ o
            JOIN rec r ON o.rec=r.id JOIN tv t ON t.occ=o.id AND t.kind='source_verbatim'
            JOIN tv n ON n.occ=o.id AND n.kind='match_normalized'"""):
            r,o,raw,norm=map(json.loads,(rj,oj,rawj,normj));source=r["source_payload"]
            expected,normalized,pointer=validate_occurrence(o,r,raw,norm)
            rid=r["source_record_id"];ds=r["source_dataset_id"];ev=evidence_id(r);cid=o["candidate_work_id"]
            key=o["occurrence_locator"]["fragment_field_name"];fragment=o["occurrence_locator"]["fragment_index_zero_based"]
            sgd=sid("SGD",METHOD,oid);segids=[];skipped=[]
            for i,s in enumerate(expected):
                if not s:skipped.append(i);continue
                # Preserve the source index even if a blank slot was skipped.
                actual_pointer=pointer if fragment is not None or not isinstance(source.get(key),list) else pointer+"/"+str(i)
                kind="COLLECTION_ITEM" if fragment is not None else "VERSE_LINE" if ds=="openqts" else "PARAGRAPH"
                status="RULE_EXTRACTED" if fragment is not None else "SOURCE_NATIVE_UNIT"
                source_item=source[key][fragment if fragment is not None else i] if isinstance(source.get(key),list) else source.get(key)
                if not isinstance(source_item,str):kind,status="UNKNOWN","UNRESOLVED";metrics["non_string_segment_renderings"]+=1
                segid=sid("TSG",oid,raw["text_version_id"],str(i));segids.append(segid)
                writer.add("text_segments",{"text_segment_id":segid,"source_occurrence_id":oid,"source_record_id":rid,"segment_locator":{"json_pointer":actual_pointer},
                    "segment_kind":kind,"segmentation_status":status,"sequence_no":i,"source_text":s,"source_text_sha256":sha_text(s),
                    "segmentation_decision_id":sgd,"evidence_ids":[ev],"notes":"Source field/slot as imported; no inferred poem boundary."})
            metrics["empty_segment_slots_skipped"]+=len(skipped)
            writer.add("segmentation_decisions",{"segmentation_decision_id":sgd,"source_occurrence_id":oid,
                "outcome":"SEGMENT" if oid in pilot and segids else "UNRESOLVED",
                "rationale":"Prior focused source segmentation, no historical boundary claim." if oid in pilot else "Retain source-native text slots; no automatic poem/collection boundary adjudication.",
                "text_segment_ids":segids,"reviewer":"automated_rule:"+METHOD,"evidence_ids":[ev],"decided_at":at})
            au=o["author_name_as_recorded"];title=o["title_as_recorded"];aid=tid=an=None
            if au:
                an=sid("AUN",au);names[au].add(rid);aid=sid("ATA",oid,an)
                writer.add("attribution_assertions",{"attribution_assertion_id":aid,"subject_type":"SOURCE_OCCURRENCE","subject_id":oid,
                    "author_name_id":an,"assertion_kind":"SOURCE_RECORDED","stance":"ATTRIBUTED_TO","source_record_id":rid,"evidence_ids":[ev],
                    "assessment_status":"UNASSESSED","evidence_strength":"UNASSESSED","notes":"Source-reported author label only; collection member metadata may be inherited."})
            if title:
                tid=sid("TTA",oid,title)
                writer.add("title_assertions",{"title_assertion_id":tid,"subject_type":"SOURCE_OCCURRENCE","subject_id":oid,"title_as_recorded":title,
                    "title_type":"SOURCE_RECORDED","source_record_id":rid,"evidence_ids":[ev],"status":"UNASSESSED",
                    "notes":"Source-reported title only; collection member metadata may be inherited."})
            wid=vid=lid=mid=None
            if cid:
                wid=entity_id(cid);vid=version_id(cid,oid);lid=sid("WVL",g4.prior.METHOD,vid,raw["text_version_id"])
                writer.add("work_versions",{"work_version_id":vid,"work_entity_id":wid,"version_type":"SOURCE_ATTESTED",
                    "version_label":ds+" | source TextVersion "+raw["text_version_id"],"text_content_hash":raw["text_sha256"],"version_status":"PROVISIONAL",
                    "editorial_note":"Source-verbatim text witness only; historical identity and segmentation remain unadjudicated.","evidence_ids":[ev]})
                writer.add("work_version_text_links",{"work_version_text_link_id":lid,"work_version_id":vid,"text_version_id":raw["text_version_id"],
                    "link_role":"SOURCE_WITNESS","link_status":"PROVISIONAL","evidence_ids":[ev],"notes":"Source-verbatim TextVersion, never matching-normalized text."})
            else:
                require(not normalized,"No candidate for nonempty normalized text")
                reason="EMPTY_OR_WHITESPACE" if not raw["text_content"].strip() else "PUNCTUATION_OR_NORMALIZATION_EMPTY"
                write(ex,{"source_occurrence_id":oid,"source_record_id":rid,"source_dataset_id":ds,"source_verbatim_text_version_id":raw["text_version_id"],
                    "source_verbatim_sha256":raw["text_sha256"],"classification":reason,"candidate_work_id":None,"disposition":"PRESERVE_SOURCE_ONLY_NO_WORK_ENTITY"})
                metrics["noncandidate_exceptions"]+=1
            if oid in pilot:
                m=pilot[oid];col=m["collection_id"];mid=m["collection_membership_id"]
                require(vid==m["work_version_id"] and wid==m["work_entity_id"],"Focused witness materialization drift")
                writer.add("collection_memberships",{"collection_membership_id":mid,"parent_work_entity_id":col,"child_work_entity_id":wid,
                    "sequence_no":m["sequence_no"],"sequence_label":str(m["sequence_no"]),"membership_status":"PROVISIONAL",
                    "sequence_scope":"SOURCE_SPECIFIC","source_occurrence_id":oid,"evidence_ids":[ev],"notes":"Only the four previously validated source orders."})
                write(pm,m)
            write(wi,{"source_occurrence_id":oid,"source_record_id":rid,"source_dataset_id":ds,"source_partition_id":partition(r),
                "source_locator":o["occurrence_locator"],"source_verbatim_text_version_id":raw["text_version_id"],"source_verbatim_sha256":raw["text_sha256"],
                "normalized_text_version_id":norm["text_version_id"],"normalized_text_sha256":norm["text_sha256"],"candidate_work_id":cid,
                "work_entity_id":wid,"work_version_id":vid,"work_version_text_link_id":lid,"collection_membership_id":mid,
                "author_name_id":an,"author_as_recorded":au,"title_as_recorded":title,"attribution_assertion_id":aid,"title_assertion_id":tid,
                "segmentation_decision_id":sgd,"empty_segment_slots":skipped,"provenance_evidence_id":ev,"historical_approval":False})
            metrics["source_occurrences_covered"]+=1
            if metrics["source_occurrences_covered"]%20000==0:print(f"  {metrics['source_occurrences_covered']:,} source occurrences",flush=True)
        for au,records in sorted(names.items()):
            writer.add("author_names",{"author_name_id":sid("AUN",au),"name_as_recorded":au,"normalized_search_name":au,
                "name_type":"SOURCE_RECORDED","script":"UNKNOWN","source_record_ids":sorted(records),"notes":"Raw source name label, not verified as a historical person; no script conversion."})
        # Replay only the 61 accepted direct relations. Preserve candidate/work entity IDs and map old source evidence to the full release.
        alg={e for e,r in old_evidence.items() if r["evidence_type"]=="ALGORITHM"}
        for table in ("candidate_relations","work_relations"):
            for row in read(g4dir/"v1_1"/(table+".jsonl")):
                prior_ids=row["evidence_ids"];mapped=[e if e in alg else prov[e] for e in prior_ids]
                require(row["status"]=="PROPOSED","Unexpected historical relationship approval")
                r=dict(row);r["evidence_ids"]=sorted(set(mapped));r["rationale"]+=" Full-corpus replay of focused direct evidence only; not a corpus-wide fuzzy identity claim."
                writer.add(table,r,prior=True)
                write(rm,{"record_type":table,"relation_id":r[OUT[table]],"prior_evidence_ids":prior_ids,"evidence_ids":r["evidence_ids"],"historical_approval":False})
        writer.close()
        require(writer.counts["work_entities"]==candidate_count+4 and writer.counts["candidate_decisions"]==candidate_count
                and writer.counts["work_versions"]==writer.counts["work_version_text_links"]==candidate_memberships
                and writer.counts["collection_memberships"]==400 and writer.counts["candidate_relations"]==writer.counts["work_relations"]==61
                and writer.counts["segmentation_decisions"]==stats["source_occurrences"]
                and writer.counts["title_assertions"]+stats["missing_metadata"].get("MISSING_TITLE",0)==stats["source_occurrences"]
                and writer.counts["attribution_assertions"]+stats["missing_metadata"].get("MISSING_AUTHOR",0)==stats["source_occurrences"]
                and metrics["source_occurrences_covered"]==stats["source_occurrences"]
                and metrics["noncandidate_exceptions"]+candidate_memberships==stats["source_occurrences"],"Full corpus materialization reconciliation mismatch")
        for f in (ci,wi,ex,pm,rm):f.flush();f.close()
        # Independent reread of output artifacts, including all references.
        audit=writer.audit()
    return {"output_counts":dict(writer.counts),"candidate_groups":candidate_count,"candidate_memberships":candidate_memberships,
            "candidate_conflict_counts":dict(conflicts),"candidate_priority_counts":dict(priorities),"metrics":dict(metrics),
            "work_type_counts":{"SINGLE_POEM":len(pilot_candidates),"UNKNOWN_COMPOSITE":candidate_count-len(pilot_candidates),"POEM_SEQUENCE":4},
            "reference_audit":audit}

def samples(out):
    rows=[]
    buckets=set()
    for r in read(out/"lineage/source_witness_index.jsonl"):
        if not r["candidate_work_id"]:continue
        ds=r["source_dataset_id"]
        if ds not in buckets:
            buckets.add(ds);rows.append({"category":"SOURCE_DATASET_WITNESS","data":r})
    for r in read(out/"lineage/candidate_entity_index.jsonl"):
        flags=r["conflict_flags"]
        for f in flags:
            key="flag:"+f
            if key not in buckets:
                buckets.add(key);rows.append({"category":"CANDIDATE_CONFLICT_"+f,"data":r})
    g4.write_json(out/"gate5_audit_samples.json",rows)

def compact_export(out,export_dir):
    export_dir.mkdir(parents=True,exist_ok=True)
    paths=["gate5_report.json","gate5_integrity_audit.json","gate5_audit_samples.json","lineage/gate4_witness_mapping.jsonl","lineage/gate4_relation_evidence_mapping.jsonl","lineage/noncandidate_exceptions.jsonl"]
    # The full local JSONL remains on user's machine, consistent with the not-yet-established source licensing scope.
    p=export_dir/("TangPoetry_PR04_Gate5_Evidence_"+out.name.removeprefix("pr04_gate5_")+".zip")
    with zipfile.ZipFile(p,"x",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n in paths:z.write(out/n,n)
    with zipfile.ZipFile(p) as z:
        require(z.testzip() is None and set(z.namelist())==set(paths),"Evidence ZIP CRC/contents mismatch")
        for n in paths:require(z.read(n)==(out/n).read_bytes(),"Evidence ZIP hash mismatch")
    return p

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--input-dir",type=Path,help="Existing full V1.0 directory; default data/processed/v1")
    p.add_argument("--export-dir",type=Path)
    a=p.parse_args();root=a.project_root.resolve();processed=root/"data/processed"
    source=(a.input_dir or processed/"v1").resolve();started=time.monotonic()
    for k in BASE:require((source/(k+".jsonl")).is_file(),f"Missing full V1.0 file: {source/(k+'.jsonl')}")
    g1=g4.prev.select([d/"jiangxing_v1_regression" for d in sorted(processed.glob("pr03_gate1_*"),reverse=True)],g4.prev.G1,"Gate 1")
    g4dir,g4report=accepted_gate4(processed);pins=full_pins(source)
    out=processed/("pr04_gate5_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False);at=datetime.now(timezone.utc).isoformat()
    print(f"Full V1.0 input: {source}\nAccepted Gate 4: {g4dir}\nOutput snapshot: {out}",flush=True)
    # Isolated disposable disk-backed indexing. A failure never updates existing input or accepted outputs.
    with tempfile.TemporaryDirectory(prefix="pr04_gate5_index_",dir=out) as tmp:
        db=make_db(Path(tmp)/"index.sqlite")
        try:
            indexed=index_input(db,source,root/"schemas")
            raw_hashes,raw_counts=raw_sources(root,db)
            stats=base_audit(db,strict=True)
            pilot,groups,prov=pilot_mapping(db,g1,g4dir)
            print("Accepted focused regression mapped to full source snapshot: 400 witnesses, 4 collections.",flush=True)
            result=build(db,out,root/"schemas/v1.1",g4dir,pilot,groups,prov,stats,at)
        finally:db.close()
    require(full_pins(source)==pins and g4.prev.match(g1,g4.prev.G1) and sha_file(g4dir/"gate4_report.json")==G4_REPORT
            and g4.prev.match(g4dir,g4report["output_artifact_sha256"]),"Accepted inputs changed during build")
    after,_=raw_sources(root,None,verify_payloads=False);require(after==raw_hashes,"Raw sources changed during build")
    audit=result["reference_audit"];g4.write_json(out/"gate5_integrity_audit.json",audit)
    samples(out)
    report={
        "status":"PASSED","method":METHOD,"baseline_commit":BASELINE,"generated_at":at,
        "input_directory":str(source),"full_v1_0_input_sha256":pins,"gate4_report_sha256":G4_REPORT,
        "raw_snapshot_sha256":raw_hashes,"raw_source_record_counts":raw_counts,"indexed_v1_0_counts":indexed,
        "source_audit":stats,**result,"gate4_regression_witnesses_remapped":len(pilot),"gate4_collections_remapped":len(groups),
        "gate4_direct_candidate_relations_preserved":61,"gate4_direct_work_relations_preserved":61,
        "source_release_id_changed_witnesses":sum(x["prior_source_record_id"]!=x["source_record_id"] for x in pilot.values()),
        "historical_adjudication_completed":False,"approved_candidate_decisions":0,"confirmed_candidate_relations":0,
        "confirmed_work_relations":0,"author_entities_created":0,"canonical_titles_selected":0,"inputs_unchanged":True,
        "elapsed_seconds":round(time.monotonic()-started,3),
        "output_artifact_sha256":{f.relative_to(out).as_posix():sha_file(f) for f in sorted(out.rglob("*")) if f.is_file()},
        "interpretation":"All source records audited; exact normalized groups are provisional only. No new fuzzy links or unverified collection segmentation. Noncandidate sources preserved without fabricating work entities."
    }
    g4.write_json(out/"gate5_report.json",report)
    if a.export_dir:print(f"Evidence ZIP: {compact_export(out,a.export_dir.resolve())}",flush=True)
    print(json.dumps(report,ensure_ascii=True,indent=2))
    print("PR04 GATE 5 PASSED (full-corpus provisional source-bounded materialization)")
    print(f"Evidence directory: {out}")
if __name__=="__main__":
    try:main()
    except Exception as e:print(f"PR04 GATE 5 FAILED: {e}",file=sys.stderr);raise SystemExit(1)
