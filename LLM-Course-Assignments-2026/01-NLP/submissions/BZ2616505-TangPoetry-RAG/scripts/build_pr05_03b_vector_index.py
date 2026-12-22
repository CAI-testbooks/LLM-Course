#!/usr/bin/env python3
"""Resumable full-corpus BGE-M3 dense embeddings + persistent exact FAISS index."""
import argparse
import contextlib
import json
import math
import os
import socket
import sqlite3
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import probe_pr05_03_embedding as p

SCHEMA = "pr05-03b-v1"
PILOT_HASHES = {
    "sample_vectors.f32": "5f77bb84df72c88891359c3a72c5baa9e859e0a9b84aa61f390b0f83833914bc",
    "sample_mapping.jsonl": "d0938377475c87d7377f35c408f594b546682ed67eeaf572d05ef8464a92b9f0",
}
ARGS = ["--host","127.0.0.1","--port","8082","--embedding","--pooling","cls",
        "--ctx-size","8192","--parallel","4","--batch-size","2048","--ubatch-size","2048",
        "--threads","8","--threads-batch","8","--n-gpu-layers","0"]
DB = "vectors.sqlite3"
INDEX = "vectors.faiss"
REPORT = "pr05_03b_report.json"
PACK = struct.Struct("<" + str(p.DIM) + "f")
MAPPING_FIELDS = ("chunk_id","document_id","source_dataset_id","source_occurrence_id",
                  "source_verbatim_text_version_id","candidate_work_id","start_char",
                  "end_char_exclusive","source_text_sha256","source_text")
EXPECTED_DATASETS = {"openqts", "chinese_poetry_b1", "chinese_poetry_b2"}


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w",encoding="utf-8",newline="\n") as f:
        json.dump(value,f,ensure_ascii=False,indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@contextlib.contextmanager
def exclusive_lock(path):
    # OS-owned lock automatically released on process exit or power loss.
    with path.open("a+b") as f:
        if f.seek(0,os.SEEK_END)==0:
            f.write(b"0"); f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:
                raise RuntimeError("Another PR05-03B builder owns the output lock.") from exc
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try:
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Another PR05-03B builder owns the output lock.") from exc
            try:
                yield
            finally:
                fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def verify_inputs(model,corpus,pilot,server):
    cp=corpus/"chunks.jsonl"
    previous=read_json(corpus/"pr05_02_report.json")
    p.require(previous["status"]=="PASSED" and previous["retrieval_chunks"]==p.CHUNK_COUNT
              and previous["output_artifact_sha256"]["chunks.jsonl"]==p.CORPUS_SHA
              and p.digest(cp)==p.CORPUS_SHA,"PR05-02 snapshot mismatch")
    p.require(model.name==p.MODEL_NAME and model.stat().st_size==p.MODEL_SIZE
              and p.digest(model)==p.MODEL_SHA,"Model identity/hash mismatch")
    r=read_json(pilot/"pr05_03a_report.json")
    expected={"stage":"PR05-03A","status":"PASSED","model_sha256":p.MODEL_SHA,
              "deployment_repository":p.MODEL_REPO,"deployment_revision":p.MODEL_REV,
              "source_chunks_sha256":p.CORPUS_SHA,"source_chunk_count":p.CHUNK_COUNT,
              "sample_vectors":102,"dense_dimension":p.DIM,"dense_pooling":"cls",
              "max_input_tokens":p.TOKEN_LIMIT,"full_corpus_embeddings_built":False,
              "full_corpus_token_budget_validated":False}
    p.require(all(r.get(k)==v for k,v in expected.items()),"PR05-03A pilot identity mismatch")
    p.require(r["sample_output_sha256"]==PILOT_HASHES,"Pilot output hashes differ from accepted pilot")
    for name,sha in PILOT_HASHES.items():
        p.require(p.digest(pilot/name)==sha,f"Pilot artifact hash mismatch: {name}")
    p.require(r["server_command"][3:]==ARGS,"Pilot runtime settings differ")
    speed=float(r["combined_sample_rows_per_second"])
    p.require(math.isfinite(speed) and speed>0,"Invalid pilot speed")
    v=subprocess.run([str(server),"--version"],capture_output=True,text=True,
                     encoding="utf-8",errors="replace",timeout=30)
    version=(v.stdout+"\n"+v.stderr).strip()
    p.require(v.returncode==0 and version==r["runtime_version"],"llama-server version changed since pilot")
    pins={"schema":SCHEMA,"chunks_sha256":p.CORPUS_SHA,"chunk_count":p.CHUNK_COUNT,
          "corpus_report_sha256":p.digest(corpus/"pr05_02_report.json"),
          "pilot_report_sha256":p.digest(pilot/"pr05_03a_report.json"),
          "model_sha256":p.MODEL_SHA,"model_revision":p.MODEL_REV,
          "runtime_version":version,"server_binary_sha256":p.digest(server),
          "server_settings":ARGS,"dimension":p.DIM,"token_limit":p.TOKEN_LIMIT,
          "builder_sha256":p.digest(Path(__file__)),
          "pilot_client_sha256":p.digest(Path(p.__file__)),
          "deduplication":"exact UTF-8 search_text equality; SHA256 plus string comparison",
          "vector_format":"float32 little-endian; unit normalized",
          "faiss_type":"IndexFlatIP"}
    return pins,speed


def open_db(path):
    c=sqlite3.connect(path,timeout=30)
    try:
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=FULL")
        c.execute("PRAGMA busy_timeout=30000")
        p.require(c.execute("PRAGMA quick_check").fetchall()==[("ok",)],"SQLite quick_check failed")
        c.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS unique_texts (
            vector_id INTEGER PRIMARY KEY CHECK(vector_id>=0),
            search_text_sha256 TEXT NOT NULL UNIQUE,
            search_text TEXT NOT NULL,
            embedding BLOB,
            embedding_sha256 TEXT,
            token_count INTEGER,
            CHECK((embedding IS NULL AND embedding_sha256 IS NULL AND token_count IS NULL)
                  OR (embedding IS NOT NULL AND embedding_sha256 IS NOT NULL AND token_count IS NOT NULL))
        );
        CREATE TABLE IF NOT EXISTS chunks (
            source_row_zero_based INTEGER PRIMARY KEY CHECK(source_row_zero_based>=0),
            chunk_id TEXT NOT NULL UNIQUE, document_id TEXT NOT NULL,
            source_dataset_id TEXT NOT NULL, source_occurrence_id TEXT NOT NULL,
            source_verbatim_text_version_id TEXT NOT NULL, candidate_work_id TEXT NOT NULL,
            start_char INTEGER NOT NULL, end_char_exclusive INTEGER NOT NULL,
            source_text_sha256 TEXT NOT NULL, source_text TEXT NOT NULL,
            vector_id INTEGER NOT NULL REFERENCES unique_texts(vector_id)
        );
        CREATE INDEX IF NOT EXISTS chunk_vector ON chunks(vector_id);
        CREATE INDEX IF NOT EXISTS pending_vector ON unique_texts(vector_id) WHERE embedding IS NULL;
        """)
        return c
    except BaseException:
        c.close()
        raise


def count(c,table):
    return c.execute("SELECT COUNT(*) FROM "+table).fetchone()[0]


def get_state(c):
    return tuple(c.execute("SELECT COUNT(*),COUNT(embedding) FROM unique_texts").fetchone())


def source_record(row):
    s=row["search_text"]
    p.require(isinstance(s,str) and bool(s.strip()),"Empty search text")
    p.require(row["historical_approval"] is False,"Unexpected historical approval")
    p.require(p.text_hash(row["source_text"])==row["source_text_sha256"],"Source text hash mismatch")
    p.require(row["end_char_exclusive"]-row["start_char"]==len(row["source_text"]),"Source span mismatch")
    return tuple(row[k] for k in MAPPING_FIELDS),s,p.text_hash(s)


def initialize(c,cp,pins,expected_count):
    existing=c.execute("SELECT value FROM metadata WHERE key='pins'").fetchone()
    if existing:
        p.require(json.loads(existing[0])==pins,"Checkpoint identity changed; refuse to mix embeddings")
        return False
    p.require(count(c,"metadata")==count(c,"chunks")==count(c,"unique_texts")==0,
              "Unidentified nonempty checkpoint")
    # One transaction: interrupted initialization leaves no half-ingested corpus.
    next_id=0
    with c:
        c.execute("BEGIN IMMEDIATE")
        for i,row in enumerate(p.rows(cp)):
            fields,s,h=source_record(row)
            old=c.execute("SELECT vector_id,search_text FROM unique_texts WHERE search_text_sha256=?",(h,)).fetchone()
            if old is None:
                vid=next_id
                c.execute("INSERT INTO unique_texts(vector_id,search_text_sha256,search_text) VALUES(?,?,?)",(vid,h,s))
                next_id+=1
            else:
                vid,original=old
                p.require(original==s,"Search-text SHA256 collision")
            c.execute("INSERT INTO chunks VALUES("+",".join(["?"]*12)+")",(i,*fields,vid))
        p.require(count(c,"chunks")==expected_count and next_id>0,"Unexpected corpus count")
        c.execute("INSERT INTO metadata VALUES('pins',?)",(json.dumps(pins,sort_keys=True),))
    return True


def verify_mapping(c,cp,expected_count):
    sql="""SELECT c.source_row_zero_based,c.chunk_id,c.document_id,c.source_dataset_id,
           c.source_occurrence_id,c.source_verbatim_text_version_id,c.candidate_work_id,
           c.start_char,c.end_char_exclusive,c.source_text_sha256,c.source_text,
           c.vector_id,u.search_text,u.search_text_sha256
           FROM chunks c JOIN unique_texts u ON c.vector_id=u.vector_id
           ORDER BY c.source_row_zero_based"""
    cursor=c.execute(sql)
    n=0; next_id=0; seen={}
    for i,row in enumerate(p.rows(cp)):
        fields,s,h=source_record(row)
        actual=cursor.fetchone()
        p.require(actual is not None,"Missing mapping row")
        if h not in seen:
            seen[h]=next_id; next_id+=1
        p.require(actual==(i,*fields,seen[h],s,h),f"Mapping mismatch at source row {i}")
        n+=1
    p.require(cursor.fetchone() is None and n==expected_count==count(c,"chunks"),"Corpus mapping count mismatch")
    p.require(next_id==count(c,"unique_texts"),"Orphan or duplicate vector mapping")
    p.require(c.execute("PRAGMA foreign_key_check").fetchone() is None,"Foreign key check failed")
    return n,next_id


def validate_blob(blob,sha,tokens):
    p.require(isinstance(blob,bytes) and len(blob)==PACK.size,"Bad embedding byte length")
    p.require(type(tokens) is int and 0<tokens<=p.TOKEN_LIMIT,"Invalid token count")
    import hashlib
    p.require(hashlib.sha256(blob).hexdigest()==sha,"Stored embedding hash mismatch")
    return p.validate_vector(list(PACK.unpack(blob)))


def audit_vectors(c,require_complete=False):
    total,done=get_state(c)
    n=0; min_norm=math.inf; max_norm=0.0; min_tokens=p.TOKEN_LIMIT+1; max_tokens=0; token_sum=0
    for vid,blob,sha,tokens in c.execute(
        "SELECT vector_id,embedding,embedding_sha256,token_count FROM unique_texts WHERE embedding IS NOT NULL ORDER BY vector_id"):
        norm=validate_blob(blob,sha,tokens)
        min_norm=min(min_norm,norm); max_norm=max(max_norm,norm)
        min_tokens=min(min_tokens,tokens); max_tokens=max(max_tokens,tokens); token_sum+=tokens
        n+=1
    p.require(n==done,"Unexpected stored vector count")
    if require_complete:
        p.require(total==done and done>0,"Embeddings incomplete")
    return {"unique_vectors_verified":n,"norm_min":min_norm if n else None,
            "norm_max":max_norm if n else None,"token_min":min_tokens if n else None,
            "token_max":max_tokens if n else None,"unique_input_tokens":token_sum}


def save_batch(c,group,vectors):
    import hashlib
    p.require(len(group)==len(vectors),"Batch size mismatch")
    records=[]
    for item,v in zip(group,vectors):
        p.validate_vector(v)
        blob=PACK.pack(*v)
        sha=hashlib.sha256(blob).hexdigest()
        validate_blob(blob,sha,len(item["tokens"]))
        records.append((blob,sha,len(item["tokens"]),item["vector_id"]))
    with c:
        for rec in records:
            cur=c.execute("UPDATE unique_texts SET embedding=?,embedding_sha256=?,token_count=? "
                          "WHERE vector_id=? AND embedding IS NULL",rec)
            p.require(cur.rowcount==1,"Attempt to overwrite or update a missing embedding")


def smoke(client):
    probe=["李白 静夜思 床前明月光","李白 静夜思 床前明月光",
           "《静夜思》 李白 床前明月光，疑是地上霜。","网络通信系统采用分组交换协议。"]
    tokens=[client.tokenize(s) for s in probe]
    a,_,_=client.embed_inputs([probe[0]],len(tokens[0]))
    b,_,_=client.embed_tokens(tokens)
    result={"string_token_cosine":p.cosine(a[0],b[0]),"duplicate_cosine":p.cosine(b[0],b[1]),
            "related_cosine":p.cosine(b[0],b[2]),"unrelated_cosine":p.cosine(b[0],b[3])}
    p.require(result["string_token_cosine"]>0.999 and result["duplicate_cosine"]>0.999
              and result["related_cosine"]>result["unrelated_cosine"],"Embedding smoke check failed")
    return result


@contextlib.contextmanager
def local_server(server,model,logs):
    args=[str(server),"--model",str(model),*ARGS]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",8082))
    client=p.LocalEmbeddingClient("http://127.0.0.1:8082")
    with (logs/"server_stdout.log").open("xb") as out,(logs/"server_stderr.log").open("xb") as err:
        process=subprocess.Popen(args,cwd=str(server.parent),stdout=out,stderr=err)
        try:
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                p.require(process.poll() is None,"llama-server exited during startup")
                try:
                    if client.request("/health",timeout=3).get("status")=="ok":
                        break
                except (OSError,ValueError,RuntimeError):
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("llama-server startup timed out")
            models=client.request("/v1/models")["data"]
            p.require(len(models)==1,"Expected one loaded embedding model")
            client.model_id=models[0]["id"]
            yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()


def embed_pending(c,client,output,progress_seconds=60):
    total,start_done=get_state(c)
    done=start_done; tick=time.monotonic(); last=tick
    # Keyset pages of pending IDs; every committed batch is a durable checkpoint.
    while True:
        page=c.execute("SELECT vector_id,search_text FROM unique_texts WHERE embedding IS NULL "
                       "ORDER BY vector_id LIMIT 128").fetchall()
        if not page: break
        def tokenized():
            for vid,s in page:
                tokens=client.tokenize(s)
                p.require(0<len(tokens)<=p.TOKEN_LIMIT,f"Vector {vid}: input exceeds token budget ({len(tokens)})")
                yield {"vector_id":vid,"tokens":tokens}
        for group in p.batches(tokenized()):
            vectors,_,_=client.embed_tokens([item["tokens"] for item in group])
            save_batch(c,group,vectors)
            done+=len(group)
            now=time.monotonic()
            if now-last>=progress_seconds or done==total:
                elapsed=max(now-tick,1e-6)
                speed=(done-start_done)/elapsed
                remaining=(total-done)/speed/3600 if speed else None
                progress={"status":"IN_PROGRESS","updated_at":utc(),"unique_vectors_completed":done,
                          "unique_vectors_total":total,"new_vectors":done-start_done,
                          "session_seconds":round(elapsed,2),"session_rows_per_second":round(speed,3),
                          "estimated_remaining_hours":round(remaining,2) if remaining is not None else None}
                atomic_json(output/"progress.json",progress)
                print(f"Embedded {done:,}/{total:,} ({100*done/total:.2f}%) | "
                      f"{speed:.2f} vectors/s | ETA {remaining:.2f} h",flush=True)
                last=now
    p.require(get_state(c)==(total,total),"Missing embeddings after build")
    return {"resumed_vectors":start_done,"new_vectors":done-start_done,
            "embedding_session_seconds":round(time.monotonic()-tick,3)}


def load_faiss():
    import numpy as np
    import faiss
    from importlib.metadata import version
    p.require(version("numpy")=="2.2.6" and version("faiss-cpu")=="1.13.2",
              "Unexpected numpy/faiss package versions")
    faiss.omp_set_num_threads(8)
    # Verify DLLs and basic search before starting the long computation.
    idx=faiss.IndexFlatIP(2)
    a=np.array([[1,0],[0,1]],dtype=np.float32)
    idx.add(a)
    scores,ids=idx.search(a,1)
    p.require(ids.tolist()==[[0],[1]] and np.allclose(scores,1.0),"FAISS preflight failed")
    return np,faiss


def export_faiss(c,output,np,faiss):
    total,done=get_state(c)
    p.require(total==done and total>0,"Cannot export incomplete embeddings")
    index=faiss.IndexFlatIP(p.DIM)
    cursor=c.execute("SELECT vector_id,embedding FROM unique_texts ORDER BY vector_id")
    expected=0
    while True:
        batch=cursor.fetchmany(1024)
        if not batch: break
        p.require([vid for vid,_ in batch]==list(range(expected,expected+len(batch))),
                  "Noncontiguous FAISS vector IDs")
        matrix=np.frombuffer(b"".join(blob for _,blob in batch),dtype="<f4").reshape(-1,p.DIM)
        index.add(np.ascontiguousarray(matrix,dtype=np.float32))
        expected+=len(batch)
    p.require(index.ntotal==expected==total,"FAISS size mismatch")
    tmp=output/(INDEX+".partial")
    faiss.write_index(index,str(tmp))
    # fsync the derived file, reopen, then compare persisted vectors to every SQLite blob.
    with tmp.open("r+b") as f:
        f.flush(); os.fsync(f.fileno())
    del index
    loaded=faiss.read_index(str(tmp))
    p.require(loaded.ntotal==total and loaded.d==p.DIM and loaded.metric_type==faiss.METRIC_INNER_PRODUCT,
              "Reloaded index metadata mismatch")
    cursor=c.execute("SELECT vector_id,embedding FROM unique_texts ORDER BY vector_id")
    checked=0
    while True:
        batch=cursor.fetchmany(1024)
        if not batch: break
        expected_matrix=np.frombuffer(b"".join(blob for _,blob in batch),dtype="<f4").reshape(-1,p.DIM)
        restored=loaded.reconstruct_n(checked,len(batch))
        p.require(np.array_equal(restored,expected_matrix),"FAISS reconstruct mismatch")
        checked+=len(batch)
    sample_ids=sorted({i*(total-1)//15 for i in range(16)})
    queries=np.stack([loaded.reconstruct(i) for i in sample_ids]).astype(np.float32)
    scores,ids=loaded.search(queries,min(5,total))
    # Ties are allowed, but every returned ID is real and the top score must be self-similarity.
    p.require(np.all(np.isfinite(scores)) and np.all(ids>=0) and np.all(ids<total)
              and np.allclose(scores[:,0],1.0,atol=0.007,rtol=0),"FAISS self-query failed")
    self_hits=sum(i in returned for i,returned in zip(sample_ids,ids.tolist()))
    del loaded
    os.replace(tmp,output/INDEX)
    return {"type":"IndexFlatIP","metric":"inner_product_on_unit_vectors","ntotal":total,
            "dimension":p.DIM,"exact_index":True,"reconstructed_vectors_verified":checked,
            "self_query_count":len(sample_ids),"self_id_in_top5":self_hits,
            "self_query_top1_score_min":float(scores[:,0].min()),
            "self_query_top1_score_max":float(scores[:,0].max()),
            "self_query_ties_allowed":True}


def run(server,model,corpus,pilot,output):
    output.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(output/"build.lock"):
        pins,rate=verify_inputs(model,corpus,pilot,server)
        cp=corpus/"chunks.jsonl"
        if (output/REPORT).exists():
            previous=read_json(output/REPORT)
            p.require(previous["status"]=="PASSED" and previous["input_pins"]==pins,
                      "Existing report has different input pins/status")
            p.require(set(previous["output_artifact_sha256"])=={DB,INDEX},"Invalid completed output manifest")
            p.require(not (output/(DB+"-wal")).exists() and not (output/(DB+"-journal")).exists(),
                      "Unexpected journal after finalized checkpoint")
            for name,sha in previous["output_artifact_sha256"].items():
                p.require(p.digest(output/name)==sha,f"Completed artifact hash mismatch: {name}")
            print("[OK] Existing completed index hashes verified; no recomputation.",flush=True)
            return previous
        np,faiss=load_faiss()
        stamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        logs=output/"attempts"/stamp
        logs.mkdir(parents=True,exist_ok=False)
        attempt={"stage":"PR05-03B","status":"FAILED","started_at":utc(),"input_pins":pins}
        c=None
        session=time.monotonic()
        try:
            c=open_db(output/DB)
            fresh=initialize(c,cp,pins,p.CHUNK_COUNT)
            chunks,total=verify_mapping(c,cp,p.CHUNK_COUNT)
            ds=dict(c.execute("SELECT source_dataset_id,COUNT(*) FROM chunks GROUP BY source_dataset_id"))
            p.require(set(ds)==EXPECTED_DATASETS,"Unexpected dataset mapping")
            earlier=audit_vectors(c)
            done=earlier["unique_vectors_verified"]
            print(f"[OK] All {chunks:,} source chunks mapped to {total:,} unique search texts",flush=True)
            print(f"[OK] Exact duplicate reuse: {chunks-total:,}; saved vectors: {done:,}",flush=True)
            print(f"Remaining time at pilot rate (not guaranteed): {(total-done)/rate/3600:.2f} hours",flush=True)
            attempt.update({"new_checkpoint":fresh,"source_chunk_count":chunks,"unique_search_texts":total,
                            "exact_duplicate_chunks_reused":chunks-total,"chunk_counts_by_dataset":ds,
                            "previously_verified_vectors":done})
            if done<total:
                with local_server(server,model,logs) as client:
                    attempt["smoke_test"]=smoke(client)
                    print("[OK] Embedding runtime smoke check; starting/resuming full build",flush=True)
                    attempt.update(embed_pending(c,client,output))
            else:
                attempt.update({"resumed_vectors":done,"new_vectors":0,"embedding_session_seconds":0})
            audit=audit_vectors(c,require_complete=True)
            verify_mapping(c,cp,p.CHUNK_COUNT)
            p.require(p.digest(cp)==p.CORPUS_SHA and p.digest(model)==p.MODEL_SHA
                      and p.digest(corpus/"pr05_02_report.json")==pins["corpus_report_sha256"]
                      and p.digest(pilot/"pr05_03a_report.json")==pins["pilot_report_sha256"],
                      "Source/model/pilot changed during build")
            print("[OK] Full mapping, token budget and vector audit passed; exporting FAISS",flush=True)
            idx_report=export_faiss(c,output,np,faiss)
            p.require(c.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"SQLite integrity check failed")
            result=c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            p.require(result[0]==0,"SQLite WAL checkpoint busy")
            p.require(c.execute("PRAGMA journal_mode=DELETE").fetchone()[0]=="delete","SQLite cannot finalize journal")
            c.close(); c=None
            report={"stage":"PR05-03B","status":"PASSED","generated_at":utc(),
                    "input_pins":pins,"model_origin":"BAAI/bge-m3","model_format":"third-party GGUF Q8_0",
                    "source_chunk_count":chunks,"unique_search_texts":total,
                    "all_source_chunks_mapped":True,"exact_duplicate_chunks_reused":chunks-total,
                    "chunk_counts_by_dataset":ds,"full_corpus_embeddings_built":True,
                    "full_corpus_token_budget_validated":True,"vector_count":total,
                    "vector_dimension":p.DIM,"stored_vector_payload_bytes":total*PACK.size,
                    "vector_audit":audit,"faiss_index":idx_report,
                    "sqlite_integrity_check":"PASSED","historical_adjudication_completed":False,
                    "source_and_model_unchanged":True,
                    "package_versions":{"numpy":np.__version__,"faiss":faiss.__version__},
                    "session":{"resumed_vectors":attempt["resumed_vectors"],"new_vectors":attempt["new_vectors"],
                               "embedding_session_seconds":attempt["embedding_session_seconds"],
                               "total_seconds":round(time.monotonic()-session,3)},
                    "output_artifact_sha256":{n:p.digest(output/n) for n in (DB,INDEX)},
                    "interpretation":"All retrieval chunks map to exact-text-shared dense vectors. "
                                     "No historical entity merges and no retrieval relevance evaluation yet."}
            atomic_json(output/REPORT,report)
            atomic_json(output/"progress.json",{"status":"PASSED","updated_at":utc(),
                         "unique_vectors_completed":total,"unique_vectors_total":total})
            attempt["status"]="PASSED"
            return report
        except BaseException as exc:
            attempt["error"]=str(exc) or type(exc).__name__
            if c is not None:
                try:
                    attempt["committed_vectors"]=get_state(c)[1]
                except sqlite3.Error:
                    pass
            raise
        finally:
            if c is not None: c.close()
            attempt["finished_at"]=utc()
            atomic_json(logs/"attempt_report.json",attempt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("server","model","corpus","pilot","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    try:
        report=run(a.server.resolve(),a.model.resolve(),a.corpus.resolve(),a.pilot.resolve(),a.output.resolve())
        print(json.dumps(report,ensure_ascii=False,indent=2))
        print("PR05-03B FULL VECTOR INDEX PASSED")
    except (Exception,KeyboardInterrupt) as exc:
        print(f"PR05-03B STOPPED: {exc or type(exc).__name__}; committed checkpoint retained.",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    sys.exit(main())
