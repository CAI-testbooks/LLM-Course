#!/usr/bin/env python3
"""Run a real, bounded BGE-M3 dense embedding benchmark on the accepted corpus."""
import argparse
import hashlib
import json
import math
import socket
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MODEL_REPO = "gpustack/bge-m3-GGUF"
MODEL_REV = "5acb8bca3a08db0f893e9c9f9a99861a095f2597"
MODEL_NAME = "bge-m3-Q8_0.gguf"
MODEL_SHA = "950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167"
MODEL_SIZE = 634553760
CORPUS_SHA = "ebbf4329b9087abcce48b5c39f6d302d57aca82ba3e458da1dae32a2d582276c"
CHUNK_COUNT = 150939
DIM = 1024
TOKEN_LIMIT = 2048
BATCH_TOKENS = 2048

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def text_hash(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)

def choose_sample(path, count, sample_n=96, longest_n=6):
    target = {i*(count-1)//(sample_n-1) for i in range(sample_n)}
    chosen = {}
    longest = []
    seen_count = 0
    for i,row in enumerate(rows(path)):
        text = row["search_text"]
        require(isinstance(text,str) and text.strip(), "Empty search text")
        seen_count += 1
        if i in target:
            chosen[i]=row
        if len(longest)<longest_n or len(text)>longest[0][0]:
            longest.append((len(text),i,row))
            longest.sort(key=lambda x:(x[0],x[1]))
            if len(longest)>longest_n:
                longest.pop(0)
    require(seen_count==count and len(chosen)==len(target),"Corpus sample count mismatch")
    for _,i,row in longest:
        chosen[i]=row
    return [dict(row,source_row_zero_based=i) for i,row in sorted(chosen.items())]

def vector_norm(v):
    return math.sqrt(math.fsum(x*x for x in v))

def validate_vector(v):
    require(isinstance(v,list) and len(v)==DIM,"Wrong embedding dimension")
    require(all(type(x) in (int,float) and math.isfinite(x) for x in v),"Nonfinite/non-numeric embedding")
    n=vector_norm(v)
    require(abs(n-1.0)<=0.003,f"Embedding not normalized: {n}")
    return n

def cosine(a,b):
    return math.fsum(x*y for x,y in zip(a,b))/(vector_norm(a)*vector_norm(b))

def batches(items,max_items=16,max_tokens=BATCH_TOKENS):
    group=[]; used=0
    for item in items:
        n=len(item["tokens"])
        require(0<n<=TOKEN_LIMIT and n<=max_tokens,f"Input exceeds token budget: {n}")
        if group and (len(group)>=max_items or used+n>max_tokens):
            yield group
            group=[]; used=0
        group.append(item); used+=n
    if group:
        yield group

class LocalEmbeddingClient:
    def __init__(self,url):
        self.url=url
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.model_id=None
    def request(self,path,body=None,timeout=60):
        payload=None if body is None else json.dumps(body,ensure_ascii=False).encode("utf-8")
        req=urllib.request.Request(self.url+path,data=payload,headers={"Content-Type":"application/json"})
        try:
            with self.opener.open(req,timeout=timeout) as res:
                return json.loads(res.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail=exc.read(2048).decode("utf-8",errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    def tokenize(self,text):
        tokens=self.request("/tokenize",{"content":text,"add_special":True,"parse_special":False})["tokens"]
        require(isinstance(tokens,list) and bool(tokens) and all(type(t) is int and t>=0 for t in tokens),
                "Invalid tokenization response")
        return tokens
    def embed_inputs(self,inputs,expected_tokens):
        response=self.request("/v1/embeddings",{"model":self.model_id,"input":inputs,
                                                 "encoding_format":"float"},timeout=600)
        items=response["data"]
        require(len(items)==len(inputs),"Embedding count mismatch")
        ordered=sorted(items,key=lambda x:x["index"])
        require([x["index"] for x in ordered]==list(range(len(inputs))),"Embedding index mismatch")
        vectors=[x["embedding"] for x in ordered]
        norms=[validate_vector(v) for v in vectors]
        usage=response.get("usage",{})
        require(usage.get("prompt_tokens")==expected_tokens,
                f"Embedding token count mismatch: API {usage.get('prompt_tokens')} vs {expected_tokens}")
        return vectors,norms,usage
    def embed_tokens(self,token_groups):
        return self.embed_inputs(token_groups,sum(map(len,token_groups)))

def run(server,model,corpus,output):
    output.mkdir(parents=True,exist_ok=False)
    report={"stage":"PR05-03A","status":"FAILED","generated_at":datetime.now(timezone.utc).isoformat(),
            "model_origin":"BAAI/bge-m3","deployment_repository":MODEL_REPO,"deployment_revision":MODEL_REV,
            "model_filename":MODEL_NAME,"model_sha256":MODEL_SHA,"model_bytes":MODEL_SIZE,
            "model_format":"third-party GGUF Q8_0","dense_pooling":"cls","dense_dimension":DIM,
            "max_input_tokens":TOKEN_LIMIT,"full_corpus_token_budget_validated":False,
            "full_corpus_embeddings_built":False,"source_chunks_sha256":CORPUS_SHA,"source_chunk_count":CHUNK_COUNT}
    process=None
    try:
        require(model.name==MODEL_NAME and model.stat().st_size==MODEL_SIZE and digest(model)==MODEL_SHA,
                "Model identity/hash mismatch")
        cp=corpus/"chunks.jsonl"
        previous=json.loads((corpus/"pr05_02_report.json").read_text(encoding="utf-8-sig"))
        require(previous["status"]=="PASSED" and previous["retrieval_chunks"]==CHUNK_COUNT and
                previous["output_artifact_sha256"]["chunks.jsonl"]==CORPUS_SHA and digest(cp)==CORPUS_SHA,
                "Accepted PR05-02 corpus hash/count mismatch")
        sample=choose_sample(cp,CHUNK_COUNT)
        report["sample_strategy"]="96 evenly spaced source rows plus up to 6 longest search texts (deduplicated by row)"
        report["sample_count"]=len(sample)
        report["sample_by_dataset"]=dict(Counter(r["source_dataset_id"] for r in sample))
        version=subprocess.run([str(server),"--version"],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=30)
        require(version.returncode==0,"Cannot read llama-server version")
        report["runtime_version"]=(version.stdout+"\n"+version.stderr).strip()
        client=LocalEmbeddingClient("http://127.0.0.1:8082")
        args=[str(server),"--model",str(model),"--host","127.0.0.1","--port","8082",
              "--embedding","--pooling","cls","--ctx-size","8192","--parallel","4",
              "--batch-size","2048","--ubatch-size","2048","--threads","8","--threads-batch","8",
              "--n-gpu-layers","0"]
        report["server_command"]=args
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",8082))
        with (output/"server_stdout.log").open("wb") as stdout,(output/"server_stderr.log").open("wb") as stderr:
            started=time.perf_counter()
            process=subprocess.Popen(args,cwd=str(server.parent),stdout=stdout,stderr=stderr)
            print("Loading local BGE-M3 Q8_0 model...",flush=True)
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                require(process.poll() is None,"Embedding server exited during startup")
                try:
                    if client.request("/health",timeout=3).get("status")=="ok":
                        break
                except (OSError,ValueError,RuntimeError):
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("Embedding server startup timeout")
            report["startup_seconds"]=round(time.perf_counter()-started,3)
            models=client.request("/v1/models")["data"]
            require(len(models)==1,"Unexpected model count")
            client.model_id=models[0]["id"]; report["loaded_model_id"]=client.model_id
            print("[OK] Local embedding server loaded",flush=True)
            probe=["李白 静夜思 床前明月光","李白 静夜思 床前明月光",
                   "《静夜思》 李白 床前明月光，疑是地上霜。","网络通信系统采用分组交换协议。"]
            probe_tokens=[client.tokenize(x) for x in probe]
            # Validate the token-array and normal string interfaces agree before relying on token arrays.
            string_vectors,_,su=client.embed_inputs([probe[0]],len(probe_tokens[0]))
            token_vectors,_,tu=client.embed_tokens(probe_tokens)
            pair=cosine(string_vectors[0],token_vectors[0])
            duplicate=cosine(token_vectors[0],token_vectors[1])
            related=cosine(token_vectors[0],token_vectors[2])
            unrelated=cosine(token_vectors[0],token_vectors[3])
            report["smoke_test"]={"string_vs_token_array_cosine":pair,"duplicate_cosine":duplicate,
                                  "related_cosine":related,"unrelated_cosine":unrelated,
                                  "token_counts":[len(t) for t in probe_tokens],
                                  "string_api_usage":su,"token_array_api_usage":tu}
            require(pair>0.999 and duplicate>0.999,"String/token-array or duplicate embeddings disagree")
            require(related>unrelated,"Simple related/unrelated smoke check failed")
            print("[OK] Dense embedding dimension, normalization and smoke checks",flush=True)
            started=time.perf_counter()
            for row in sample:
                row["tokens"]=client.tokenize(row["search_text"])
                require(len(row["tokens"])<=TOKEN_LIMIT,
                        f"Sample exceeds deployment token budget: {row['chunk_id']}: {len(row['tokens'])}")
            tokenize_sec=time.perf_counter()-started
            counts=[len(r["tokens"]) for r in sample]
            report["sample_tokenization"]={"min":min(counts),"max":max(counts),"mean":statistics.mean(counts),
                                          "total":sum(counts),"elapsed_seconds":round(tokenize_sec,3)}
            print(f"[OK] Tokenized {len(sample)} sample chunks; max {max(counts)} tokens",flush=True)
            done=0; norms=[]; batch_timings=[]; started=time.perf_counter()
            with (output/"sample_vectors.f32").open("xb") as vf,(output/"sample_mapping.jsonl").open("x",encoding="utf-8",newline="\n") as mf:
                for group in batches(sample):
                    tick=time.perf_counter()
                    vectors,ns,usage=client.embed_tokens([r["tokens"] for r in group])
                    dur=time.perf_counter()-tick
                    norms.extend(ns)
                    batch_timings.append({"rows":len(group),"prompt_tokens":usage["prompt_tokens"],"seconds":round(dur,3)})
                    for row,vector in zip(group,vectors):
                        vf.write(struct.pack("<"+str(DIM)+"f",*vector))
                        info={"vector_row_zero_based":done,"source_row_zero_based":row["source_row_zero_based"],
                              "chunk_id":row["chunk_id"],"document_id":row["document_id"],
                              "source_dataset_id":row["source_dataset_id"],"search_text_sha256":text_hash(row["search_text"]),
                              "token_count":len(row["tokens"])}
                        mf.write(json.dumps(info,ensure_ascii=False,separators=(",",":"))+"\n")
                        done+=1
                    print(f"Embedded sample {done}/{len(sample)}",flush=True)
            elapsed=time.perf_counter()-started
            require(done==len(sample) and (output/"sample_vectors.f32").stat().st_size==done*DIM*4,
                    "Sample vector file size mismatch")
            require(digest(cp)==CORPUS_SHA,"Source corpus changed during benchmark")
            speed=done/(elapsed+tokenize_sec)
            report.update({"status":"PASSED","sample_vectors":done,"sample_vector_bytes":done*DIM*4,
                           "sample_norm_min":min(norms),"sample_norm_max":max(norms),
                           "embedding_seconds":round(elapsed,3),"embedding_rows_per_second":round(done/elapsed,4),
                           "combined_sample_rows_per_second":round(speed,4),
                           "rough_full_corpus_hours_at_sample_rate":round(CHUNK_COUNT/speed/3600,2),
                           "batch_timings":batch_timings,"sample_output_sha256":{
                               name:digest(output/name) for name in ("sample_vectors.f32","sample_mapping.jsonl")},
                           "interpretation":"Real bounded sample only. Runtime estimate is not a guarantee or retrieval accuracy measurement."})
    except Exception as exc:
        report["status"]="FAILED"; report["error"]=str(exc)
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        dump(output/"pr05_03a_report.json",report)
    return report

def main():
    p=argparse.ArgumentParser()
    for name in ("server","model","corpus","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    try:
        run(a.server.resolve(),a.model.resolve(),a.corpus.resolve(),a.output.resolve())
        print("PR05-03A EMBEDDING PILOT PASSED")
    except Exception as exc:
        print(f"PR05-03A FAILED: {exc}",file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
