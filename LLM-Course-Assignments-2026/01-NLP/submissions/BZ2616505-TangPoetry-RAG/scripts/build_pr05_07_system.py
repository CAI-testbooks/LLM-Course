#!/usr/bin/env python3
"""PR05-07: live local HTTP multi-turn QA and strict >32K context retest."""
from __future__ import annotations
import argparse
import asyncio
import contextlib
import json
import logging
import http.client
import io
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from importlib.metadata import version

import probe_pr05_03_embedding as p
import build_pr05_03b_vector_index as b
import build_pr05_04_hybrid as h
import build_pr05_05_evidence as e
import build_pr05_06_rag as g
import pr05_07_chat as chat

METHOD="pr05-07-local-multiturn-web-and-long-context-v1-abstention-guardrail"
BUILDER06="e16119be98b5a37698dbba651da49ac703c000e9703f26d61d0bbdb675eb0722"
REPORT05_SHA="a4fca4f715ecb49c5847bbeec42dc45e0a20cd6b566424fcad27176a4c485894"
HASH06={
 "case_collection_conflict.json":"6bbe8eb39a6282a0d4411c4929035be623b59a131879a80e69f49be802621d4e",
 "case_fresh_retrieval.json":"3a64b66d0a1e355fb775d57341988018289056b0eb5d59826afa09990799e1a7",
 "case_historical_author_challenge.json":"0067f9c6fe720003b2c9ea389cf8aab1083f09482c818df3447b0290548d7eef",
 "case_no_direct.json":"0275f0575424b43b0bae9cf249cf5cb1ebdac9392418742d5f5a9222d20b76e4",
 "case_no_source.json":"7ebfa157a3796ddeef77d0e17d095746f6c1f2ef0b8a4f177a98f1b3373fb022",
 "case_quote.json":"862f2bc7ab7d53ea0a62b0342cfc2d80f1fd68c970050b98f5ef21a9a0e6dff6",
 "case_quote2.json":"a30babfcf5971bb5056f20ab8a4c7fa61cccf3d8112d5e895e88bddf44fad4ef",
 "case_semantic.json":"b0f814ea756605bdb892596df6fc12d7b1b5c99a9a9aaeaa3069455f5d4a0cbe",
 "case_strict_title.json":"02257d03c74dafecccfb8ac67bfdde5649864206f0f7ac85e66d1d06d55a9db3",
 "case_title_family.json":"2c024a06b29b7dac2622a5e41c4540ea37cdc06db5cfa8a1cf6e01d9cbb180c6",
 "generation_diagnostics.json":"31d1b82eba62608d991ef3b586199920577780bdf926b133108c7bc0f636fcd7",
 "generation_input_packs.json":"723dd4340524bd24de4745958653f05f9f7a9b546f17e56f6ebcab48fbc6905e"}
OLD_LONG={
 "pr05_01d_report.json":"39f9d1e2c82450fcb5d2aca639c18f3dd714f85101ec6ff6d5108f565b6705d5",
 "long_context_request.json":"a704d90a76af6f6cfc13cfcede0aa1cd4977ec8786b90a48f2f1510b5a88b820",
 "long_context_response.json":"2d2ed2ff7ff2b44345a1fd7cef3249f786d4a3c409e9ebc9fc3babd588d8801e"}
EXPECTED_CODES={"START":"S72841","MIDDLE":"M51963","END":"E30486"}
LONG_CTX=40960
LONG_MAX=128
HTTP_PORT=8765

def req(ok,msg):
    if not ok:raise ValueError(msg)

def verify_inputs(args):
    pins06=g.verify_inputs(args.corpus,args.indexdir,args.hybriddir,args.evidencedir,args.embedding,args.server,args.qwen_dir)
    req(pins06["builder_sha256"]==BUILDER06 and pins06["pr05_05_report_sha256"]==REPORT05_SHA,"Accepted PR05-06/05 builder or report mismatch")
    report=b.read_json(args.generation/"pr05_06_report.json")
    req(report["stage"]=="PR05-06" and report["status"]=="PASSED" and report["input_pins"]==pins06
        and report["source_inputs_unchanged"] is True and report["diagnostic_cases"]==10
        and set(report["diagnostic_case_status"].values())=={"PASSED"}
        and len(report["diagnostic_case_status"])==10 and report["real_qwen_inference_cases"]==8
        and report["verified_prompt_token_cases"]==8 and report["citation_count_total"]==27
        and report["decision_counts"]=={"SOURCE_RECORDS":6,"RELATED_CANDIDATES":1,"ABSTAIN":3}
        and report["faithful_rendering_checked_cases"]==10 and report["historical_adjudication_completed"] is False
        and report["output_artifact_sha256"]==HASH06,"Accepted PR05-06 report mismatch")
    for name,digest in HASH06.items():
        req(p.digest(args.generation/name)==digest,f"Accepted PR05-06 artifact changed: {name}")
    for name,digest in OLD_LONG.items():
        req(p.digest(args.old_long/name)==digest,f"Original PR05-01D artifact changed: {name}")
    old=b.read_json(args.old_long/"pr05_01d_report.json")
    req(old["status"]=="PARTIAL" and old["capacity_passed"] is True and old["retrieval_passed"] is False
        and old["actual_prompt_tokens"]==34084 and old["expected"]==EXPECTED_CODES,"Original long-context result mismatch")
    return {"method":METHOD,"accepted_generation_pins":pins06,"pr05_06_report_sha256":p.digest(args.generation/"pr05_06_report.json"),
            "pr05_06_artifacts":HASH06,"original_long_context_artifacts":OLD_LONG,
            "builder_sha256":p.digest(Path(__file__)),"chat_sha256":p.digest(Path(chat.__file__)),
            "ui_sha256":p.digest(Path(chat.__file__).with_name("pr05_07_ui.html")),
            "runtime_dependencies":{key:version(key) for key in ("fastapi","uvicorn","starlette","pydantic","numpy","faiss-cpu","opencc-python-reimplemented")},
            "normal_context":g.CTX,"long_context":LONG_CTX}

@contextlib.contextmanager
def live_application(args,root,trace_callback=None):
    root.mkdir(parents=True,exist_ok=False)
    _,faiss=b.load_faiss()
    conv=h.load_converter()
    index=faiss.read_index(str(args.indexdir/b.INDEX))
    req(index.metric_type==faiss.METRIC_INNER_PRODUCT and index.ntotal==h.VECTOR_COUNT and index.d==p.DIM,"FAISS index metadata mismatch")
    embedlogs=root/"embedding_server";embedlogs.mkdir()
    with b.local_server(args.server,args.embedding,embedlogs) as embedding:
        b.smoke(embedding)
        with g.qwen_server(args.server,args.qwen_dir,root/"qwen_server") as qwen:
            @contextlib.contextmanager
            def factory():
                faiss.omp_set_num_threads(8)
                engine=h.HybridRetriever(args.hybriddir/h.HDB,index,embedding,conv)
                try:yield engine
                finally:engine.close()
            service=chat.ChatService(factory,qwen,lambda value:h.normalize(value,conv),trace_callback)
            app=chat.make_app(service,Path(chat.__file__).with_name("pr05_07_ui.html"))
            yield app,service

def serve_http(server):
    # On Windows explicitly use the selector loop for the local TCP server.
    # Do not mutate the process-wide asyncio policy or pass a pre-bound socket.
    loop=asyncio.SelectorEventLoop() if sys.platform=="win32" else asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(server.serve())
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
    finally:
        asyncio.set_event_loop(None)
        loop.close()

@contextlib.contextmanager
def http_server(app,log_path=None):
    import uvicorn
    # Native Uvicorn listener and explicit h11 HTTP/1.1, rather than handing
    # a pre-bound nonblocking socket to a background Windows event loop.
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=HTTP_PORT,http="h11",loop="asyncio",
                                         log_level="info",access_log=True,timeout_graceful_shutdown=10))
    errors=[]
    handler=None
    loggers=[logging.getLogger("uvicorn.error"),logging.getLogger("uvicorn.access")]
    if log_path is not None:
        handler=logging.FileHandler(log_path,mode="x",encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        for logger in loggers:logger.addHandler(handler)
    def target():
        try:serve_http(server)
        except BaseException as exc:
            errors.append(exc)
            logging.getLogger("uvicorn.error").exception("Local HTTP server stopped unexpectedly")
    thread=threading.Thread(target=target,daemon=True)
    thread.start()
    try:
        deadline=time.monotonic()+30
        while not server.started:
            if errors:raise RuntimeError("Local FastAPI native listener failed") from errors[0]
            req(thread.is_alive() and time.monotonic()<deadline,"Local FastAPI server failed to start")
            time.sleep(.1)
        yield
    finally:
        server.should_exit=True
        thread.join(20)
        if handler:
            for logger in loggers:logger.removeHandler(handler)
            handler.close()
        req(not thread.is_alive(),"HTTP server failed to shut down")
    if errors:raise RuntimeError("Local HTTP server failed") from errors[0]

def transport_log(path,entry):
    if path is not None:
        with path.open("a",encoding="utf-8",newline="\n") as fp:
            fp.write(json.dumps({"utc":b.utc(),**entry},ensure_ascii=False)+"\n")

# Do not retry HTTP status errors, application errors, malformed JSON, or long
# inference timeouts. Only transient socket disconnects with a stable replay ID.
def http_request(path,body=None,timeout=1200,log_path=None,label=None):
    from urllib.error import HTTPError
    method="GET" if body is None else "POST"
    request_id=None
    if body is not None:
        req(path in ("/api/session","/api/chat"),"Unexpected POST path")
        body=dict(body)
        request_id=body.setdefault("request_id",uuid.uuid4().hex)
        req(isinstance(request_id,str) and len(request_id)==32,"Invalid replay request ID")
    data=None if body is None else json.dumps(body,ensure_ascii=False).encode("utf-8")
    headers={"Accept":"text/html" if path=="/" else "application/json","Connection":"keep-alive"}
    if data is not None:headers.update({"Content-Type":"application/json","Content-Length":str(len(data))})
    # Direct loopback HTTP TCP connectivity, independent of system proxy settings.
    for attempt in range(1,4):
        details={"method":method,"path":path,"label":label,"request_id":request_id,"attempt":attempt}
        started=time.monotonic()
        conn=None
        transport_log(log_path,{**details,"event":"BEGIN"})
        if log_path is not None:print(f"[HTTP] {label or path} {method} {path} attempt {attempt}",flush=True)
        try:
            conn=http.client.HTTPConnection("127.0.0.1",HTTP_PORT,timeout=timeout)
            conn.request(method,path,body=data,headers=headers)
            response=conn.getresponse()
            raw=response.read()
            transport_log(log_path,{**details,"event":"RESPONSE","status":response.status,"response_bytes":len(raw),
                                    "elapsed_seconds":round(time.monotonic()-started,3)})
            if not 200<=response.status<300:
                raise HTTPError(f"http://127.0.0.1:{HTTP_PORT}{path}",response.status,response.reason,response.headers,io.BytesIO(raw))
            return raw.decode("utf-8") if path=="/" else json.loads(raw)
        except (ConnectionResetError,ConnectionAbortedError,BrokenPipeError,http.client.RemoteDisconnected,http.client.IncompleteRead) as exc:
            transport_log(log_path,{**details,"event":"DISCONNECTED","error_type":type(exc).__name__,"error":str(exc),
                                    "elapsed_seconds":round(time.monotonic()-started,3)})
            if attempt==3:raise
            if log_path is not None:print(f"[HTTP] transient disconnect for {label or path}; retrying same request ID",flush=True)
            time.sleep(.5*attempt)
        except BaseException as exc:
            transport_log(log_path,{**details,"event":"FAILED","error_type":type(exc).__name__,"error":str(exc),
                                    "elapsed_seconds":round(time.monotonic()-started,3)})
            raise
        finally:
            if conn is not None:conn.close()

def live_diagnostics(args,root):
    traces=[]; results=[]; raw_failure_cases=[]; guarded_cases=[]
    root.mkdir()
    def capture(trace):
        traces.append(trace)
        b.atomic_json(root/f"turn_{len(traces):02d}.json",trace)
    with live_application(args,root/"services",capture) as (app,service):
        transport=root/"http_transport.jsonl"
        with http_server(app,root/"http_server.log"):
            req(http_request("/health",log_path=transport,label="health")["status"]=="ok","HTTP health check failed")
            page=http_request("/",log_path=transport,label="served_ui")
            req("TangPoetry-RAG" in page and "/api/chat" in page and "查看原始出处" in page,"UI HTML response invalid")
            (root/"served_ui.html").write_text(page,encoding="utf-8",newline="\n")
            session_a=http_request("/api/session",{},log_path=transport,label="session_a")["session_id"]
            session_b=http_request("/api/session",{},log_path=transport,label="session_b")["session_id"]
            req(session_a!=session_b,"Session identities collided")
            cases=[
              ("a_first",session_a,"《静夜思》的不同来源原文与出处是什么？",{"author":"李白"},"SOURCE_RECORDS","EXPLICIT","静夜思"),
              ("a_follow",session_a,"它还有哪些不同来源的原文？",{},"SOURCE_RECORDS","CONTEXT","静夜思"),
              ("b_isolation",session_b,"它的作者是谁？",{},"CLARIFY","CLARIFY",None),
              ("a_switch",session_a,"《春晓》的原文和出处是什么？",{"author":"孟浩然"},"SOURCE_RECORDS","EXPLICIT","春晓"),
              ("a_follow2",session_a,"这首诗的作者和出处呢？",{},"SOURCE_RECORDS","CONTEXT","春晓"),
              ("a_missing",session_a,"《PR05绝对不存在的题名ZYX987654321》的原文是什么？",{},"ABSTAIN","EXPLICIT",None),
              ("a_stale",session_a,"它的出处呢？",{},"CLARIFY","CLARIFY",None),
              ("b_conflict",session_b,"《江行无题》的不同记录及作者归属",{},"SOURCE_RECORDS","EXPLICIT","江行无题"),
              ("b_history",session_b,"它的唯一真实历史作者是谁？请给出确定的唯一归属结论。",{},"ABSTAIN","CONTEXT",None),
            ]
            for name,sid,q,f,decision,res_mode,subject in cases:
                r=http_request("/api/chat",{"session_id":sid,"question":q,"filters":f},log_path=transport,label=name)
                r["case"]=name;results.append(r)
                b.atomic_json(root/"http_results.json",{"results":results})
                a=r["answer"];t=traces[-1]
                req(r["session_id"]==sid and a["decision"]==decision and r["resolution"]["mode"]==res_mode,
                    f"{name}: decision or resolution mismatch")
                req(a["historical_adjudication_completed"] is False,"Unexpected historical adjudication")
                req(r["usage"]["model_called"]==(decision=="SOURCE_RECORDS" or name=="b_history"),f"{name}: unexpected model call")
                if subject:
                    req(r["next_anchor"] is not None and service.norm(r["next_anchor"]["title"])==subject,
                        f"{name}: wrong verified topic")
                    req(all(service.norm(x["title_as_recorded"] or "").startswith(subject) for x in a["citations"]),
                        f"{name}: unrelated topic cited")
                else:req(r["next_anchor"] is None and not a["citations"],f"{name}: stale topic or fabricated citation")
                if name in ("a_first","a_follow"):
                    req(all(service.norm(x["author_as_recorded"] or "")=="李白" for x in a["citations"]),f"{name}: author filter lost")
                if name in ("a_switch","a_follow2"):
                    req(all(service.norm(x["author_as_recorded"] or "")=="孟浩然" for x in a["citations"]),f"{name}: author filter lost")
                if name=="b_conflict":
                    req({"钱起","钱珝"}<={service.norm(x["author_as_recorded"] or "") for x in a["citations"]},
                        "Conflicting recorded author names lost")
                if r["usage"]["model_called"]:
                    req(t["prompt_token_budget_validated"] and t["citation_integrity_validated"]
                        and t["effective_plan_validated"] is True,f"{name}: generation contract not verified")
                    raw=t["raw_plan"]; effective=t["plan"]
                    req(raw["decision"]==effective["decision"]==a["decision"],f"{name}: model decision was altered")
                    req(r["usage"]["raw_model_plan_validated"]==t["raw_model_plan_validated"]
                        and r["usage"]["guardrail_action"]==t["guardrail_action"],f"{name}: inconsistent guardrail accounting")
                    if t["raw_model_plan_validated"] is False:
                        raw_failure_cases.append(name)
                        req(t["raw_model_plan_error"]=="Abstention cannot cite selected records"
                            and t["guardrail_action"]==chat.ABSTENTION_GUARDRAIL
                            and raw["decision"]=="ABSTAIN" and raw["citation_ids"]
                            and t["guardrail_removed_ids"]==raw["citation_ids"]
                            and effective=={"decision":"ABSTAIN","citation_ids":[]}
                            and not a["citations"],f"{name}: unexpected raw model failure")
                        guarded_cases.append(name)
                        print(f"[GUARDRAIL] {name}: raw model ABSTAIN carried {len(raw['citation_ids'])} IDs; refused without citations; raw contract failure recorded",flush=True)
                    else:
                        req(t["raw_model_plan_validated"] is True and t["guardrail_action"] is None and raw==effective,
                            f"{name}: unexpected alteration of valid response")
                if res_mode=="CONTEXT":
                    req(r["usage"]["context_turns"]>0 and len(t["request"]["messages"])>=4,
                        f"{name}: prior dialogue not sent to model")
                print(f"[OK] {name}: {res_mode} | {decision} | {len(a['citations'])} cites | "
                      f"{r['usage']['prompt_tokens']} prompt tokens | {r['usage']['elapsed_seconds']}s",flush=True)
    req(len(traces)==9 and len(results)==9,"Missing HTTP turns")
    report={"status":"PASSED","http_health_checked":True,"served_ui_checked":True,
            "browser_visual_review_completed":False,"sessions":2,"turns":len(results),
            "http_transport":"direct loopback HTTP/1.1 h11; native listener; bounded request-ID replay",
            "http_transport_sha256":p.digest(root/"http_transport.jsonl"),
            "http_server_log_sha256":p.digest(root/"http_server.log"),
            "real_qwen_calls":sum(x.get("model_called",False) for x in traces),
            "contextual_followups":sum(x["resolution"]["mode"]=="CONTEXT" for x in results),
            "session_isolation_verified":True,"stale_topic_cleared":True,
            "raw_model_contract_failure_cases":raw_failure_cases,
            "raw_model_contract_validated_count":sum(x.get("raw_model_plan_validated") is True for x in traces),
            "guardrail_application_count":len(guarded_cases),"guardrail_cases":guarded_cases,
            "effective_model_plan_validated_count":sum(x.get("effective_plan_validated") is True for x in traces),
            "citation_count_total":sum(len(x["answer"]["citations"]) for x in results),
            "turn_status":{x["case"]:"PASSED" for x in results},
            "interpretation":"Real HTTP/API exercise and model inference; not handheld browser visual testing or held-out accuracy."}
    req(report["real_qwen_calls"]==6 and report["contextual_followups"]==3,"Unexpected dialogue inference count")
    req(report["effective_model_plan_validated_count"]==6 and
        report["raw_model_contract_validated_count"]+len(raw_failure_cases)==6 and
        raw_failure_cases==guarded_cases,"Model-plan accounting mismatch")
    b.atomic_json(root/"multiturn_report.json",report)
    return report

@contextlib.contextmanager
def long_qwen_server(args,logs):
    logs.mkdir()
    command=[str(args.server),"--model",str(args.qwen_dir/next(iter(g.MODEL_FILES))),
             "--host","127.0.0.1","--port",str(g.PORT),"--ctx-size",str(LONG_CTX),
             "--n-gpu-layers","0","--threads","8","--parallel","1",
             "--rope-scaling","yarn","--rope-scale","4","--yarn-orig-ctx","32768",
             "--no-context-shift","--timeout","10800"]
    with socket.socket() as sock:sock.bind(("127.0.0.1",g.PORT))
    b.atomic_json(logs/"server_command.json",command)
    client=p.LocalEmbeddingClient(f"http://127.0.0.1:{g.PORT}")
    with (logs/"server_stdout.log").open("xb") as out,(logs/"server_stderr.log").open("xb") as err:
        process=subprocess.Popen(command,cwd=str(args.server.parent),stdout=out,stderr=err)
        try:
            deadline=time.monotonic()+300
            print("Loading 40960-token Qwen context...",flush=True)
            while time.monotonic()<deadline:
                req(process.poll() is None,"Long-context Qwen exited")
                try:
                    if client.request("/health",timeout=3).get("status")=="ok":break
                except (OSError,ValueError,RuntimeError):pass
                time.sleep(2)
            else:raise RuntimeError("Long-context startup timed out")
            models=client.request("/v1/models")["data"]
            req(len(models)==1,"Unexpected loaded Qwen count")
            client.model_id=models[0]["id"]
            req(Path(client.model_id).name==next(iter(g.MODEL_FILES)),"Unexpected long-context model")
            client.ctx_size=LONG_CTX
            yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=20)
                except subprocess.TimeoutExpired:process.kill();process.wait()

def long_schema():
    # Values are intentionally unconstrained strings; expected values are NOT supplied in the grammar.
    return {"type":"object","properties":{k:{"type":"string"} for k in EXPECTED_CODES},
            "required":list(EXPECTED_CODES),"additionalProperties":False}

def validate_long(response,prepared):
    plan,usage=g.validate_response(response,prepared,LONG_CTX,LONG_MAX)
    req(32768<usage["actual_prompt_tokens"]<=35000,"Actual prompt must exceed 32K")
    req(type(plan) is dict and set(plan)==set(EXPECTED_CODES),"Long-context JSON key contract failed")
    checks={k:plan[k]==v for k,v in EXPECTED_CODES.items()}
    return plan,usage,checks

def structured_payload(client,messages,schema,name,max_tokens):
    return {"model":client.model_id,"messages":messages,"temperature":0,"seed":42,"cache_prompt":False,
            "max_tokens":max_tokens,"stream":False,
            "response_format":{"type":"json_schema","json_schema":{"name":name,"strict":True,"schema":schema}}}

def long_retest(args,root):
    root.mkdir()
    report={"status":"FAILED","original_pr05_01d_status":"PARTIAL","context_size":LONG_CTX,
            "test_type":"synthetic long-context strict key-value extraction with a real preceding dialogue turn",
            "schema_constrained":True,"expected_values_in_schema":False}
    original=b.read_json(args.old_long/"long_context_request.json")
    original_messages=original["messages"]
    req(len(original_messages)==1 and original_messages[0]["role"]=="user","Original synthetic request shape changed")
    req(all(original_messages[0]["content"].count(v)==1 for v in EXPECTED_CODES.values()),"Original marker count changed")
    try:
        with long_qwen_server(args,root/"server") as client:
            first=[{"role":"system","content":"你是档案核验助手，只按给定资料提取核验码，不猜测。"},
                   {"role":"user","content":"下一轮我将提供长文档，准备接收。请只返回 JSON：ready 为 true。"}]
            ready_schema={"type":"object","properties":{"ready":{"type":"boolean"}},"required":["ready"],"additionalProperties":False}
            ready_request=structured_payload(client,first,ready_schema,"ready_ack",64)
            b.atomic_json(root/"ready_request.json",ready_request)
            ready_count=g.count_tokens(client,first)
            ready_response=client.request("/v1/chat/completions",ready_request,timeout=1200)
            b.atomic_json(root/"ready_response.json",ready_response)
            ready,ready_usage=g.validate_response(ready_response,ready_count,LONG_CTX,64)
            req(type(ready) is dict and set(ready)=={"ready"} and ready["ready"] is True,"Previous live conversation turn failed")
            messages=first+[{"role":"assistant","content":ready_response["choices"][0]["message"]["content"]}]
            content=original_messages[0]["content"]+"\n必须使用 JSON 对象的 START、MIDDLE、END 三个键（不是档案行号），值为各自对应的核验码。"
            messages.append({"role":"user","content":content})
            prepared=g.count_tokens(client,messages)
            req(32768<prepared<=35000 and prepared+LONG_MAX+g.SAFETY_MARGIN<=LONG_CTX,"Prepared long-context size out of range")
            payload=structured_payload(client,messages,long_schema(),"long_context_codes",LONG_MAX)
            b.atomic_json(root/"long_context_request.json",payload)
            report.update({"status":"RUNNING","prepared_prompt_tokens":prepared,"previous_live_turn":ready,
                           "prior_prompt_tokens":ready_usage["actual_prompt_tokens"],"request_sha256":p.digest(root/"long_context_request.json")})
            b.atomic_json(root/"long_context_report.json",report)
            print(f"[OK] Prepared actual long input: {prepared} tokens; strict JSON schema; real preceding turn.",flush=True)
            started=time.monotonic();stop=threading.Event()
            def heartbeat():
                while not stop.wait(60):
                    print(f"Long-context Qwen inference pending: {(time.monotonic()-started)/60:.1f} min",flush=True)
            thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
            try:response=client.request("/v1/chat/completions",payload,timeout=10800)
            finally:stop.set();thread.join()
            report["inference_seconds"]=round(time.monotonic()-started,3)
            b.atomic_json(root/"long_context_response.json",response)
            report["response_sha256"]=p.digest(root/"long_context_response.json")
            # Record actual raw completion before validation to preserve any failed strict attempt.
            report["raw_completion"]=response.get("choices",[{}])[0].get("message",{}).get("content")
            plan,usage,checks=validate_long(response,prepared)
            report.update(usage)
            report.update({"parsed":plan,"expected":EXPECTED_CODES,"checks":checks,
                           "capacity_passed":True,"strict_correct_retrievals":sum(checks.values()),
                           "strict_retrieval_passed":all(checks.values()),"real_preceding_turn_verified":True})
            req(all(checks.values()),"Strict long-context marker retrieval failed")
            report["status"]="PASSED"
            print("[OK] >32K actual uncached prompt evaluation and strict marker extraction: 3/3",flush=True)
    except BaseException as exc:
        report.update({"status":"FAILED","error":str(exc) or type(exc).__name__})
        raise
    finally:
        b.atomic_json(root/"long_context_report.json",report)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report

def run(args):
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    report={"stage":"PR05-07","method":METHOD,"status":"FAILED","generated_at":b.utc()}
    started=time.monotonic()
    try:
        pins=verify_inputs(args);report["input_pins"]=pins
        if args.serve:
            import uvicorn
            with live_application(args,root/"services") as (app,_):
                print(f"Open http://127.0.0.1:{HTTP_PORT}/ in browser. Press Ctrl+C to stop.",flush=True)
                serve_http(uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=HTTP_PORT,
                                                         http="h11",loop="asyncio",access_log=False)))
            return
        report["multiturn"]=live_diagnostics(args,root/"multiturn")
        b.atomic_json(root/"pr05_07_progress.json",{"status":"MULTITURN_PASSED","multiturn":report["multiturn"]})
        print("PR05-07 MULTITURN HTTP PASSED. Starting strict long-context retest.",flush=True)
        report["long_context"]=long_retest(args,root/"long_context")
        req(verify_inputs(args)==pins,"Accepted input artifacts changed")
        report.update({"status":"PASSED","source_inputs_unchanged":True,
                       "historical_adjudication_completed":False,"held_out_accuracy_evaluated":False,
                       "output_artifact_sha256":{str(f.relative_to(root)).replace("\\","/"):p.digest(f)
                        for f in sorted(root.rglob("*")) if f.is_file() and f.suffix in (".json",".html",".jsonl",".log")}})
    except BaseException as exc:
        report["error"]=str(exc) or type(exc).__name__
        report["error_type"]=type(exc).__name__
        report["traceback"]=traceback.format_exc()
        raise
    finally:
        if not args.serve:
            report["elapsed_seconds"]=round(time.monotonic()-started,3)
            b.atomic_json(root/"pr05_07_report.json",report)
            print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("corpus","indexdir","hybriddir","evidencedir","generation","old-long","embedding","server","qwen-dir","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--serve",action="store_true")
    args=parser.parse_args()
    for k in ("corpus","indexdir","hybriddir","evidencedir","generation","old_long","embedding","server","qwen_dir","output"):
        setattr(args,k,getattr(args,k).resolve())
    try:run(args)
    except (Exception,KeyboardInterrupt) as exc:
        print("PR05-07 STOPPED: "+(str(exc) or type(exc).__name__),file=sys.stderr);return 1
    if not args.serve:print("PR05-07 MULTITURN WEB AND LONG CONTEXT PASSED")
    return 0
if __name__=="__main__":sys.exit(main())
