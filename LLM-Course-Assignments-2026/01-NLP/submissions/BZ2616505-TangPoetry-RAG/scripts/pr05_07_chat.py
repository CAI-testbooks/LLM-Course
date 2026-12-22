#!/usr/bin/env python3
"""Source-bounded multi-turn service + local FastAPI interface, using accepted PR05-06 contracts."""
from __future__ import annotations

import copy
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import build_pr05_04_hybrid as h
import build_pr05_05_evidence as e
import build_pr05_06_rag as g

MAX_SESSIONS=32
MAX_TURNS=24
MAX_REPLAY_ENTRIES=128
PROMPT_HISTORY=4
FOLLOWUP=re.compile(r"^(?:请问|那么|那|所以|另外|刚才的|上面的|上述的|这首诗|这首|该诗|这组诗|该组诗|这组|它|其|这个|该作品|前一首|前首|作者呢|出处呢|原文呢|还有)")
REFERENCE=re.compile(r"(?:这首诗|这首|该诗|这组诗|该组诗|这组|它|该作品|这篇|上面(?:的)?诗|刚才(?:的)?诗)")
CLARIFY_TEXT="请明确诗题（用《》标注）、引文（用引号标注）或筛选条件。当前语境不能唯一可靠地确定您指的是哪条作品记录。"
FILTER_KEYS={"title","author","quote","dataset"}

def req(condition,message):
    if not condition:raise ValueError(message)

def safe_json(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e")

def clean_input(question,filters):
    req(type(question) is str and 1<=len(question.strip())<=256,"Question length must be 1..256")
    question=question.strip()
    req(type(filters) is dict and set(filters)<=FILTER_KEYS,"Unsupported filters")
    f={}
    for k,v in filters.items():
        req(type(v) is str and len(v)<=80,"Invalid filter")
        if v.strip():f[k]=v.strip()
    if "dataset" in f:req(f["dataset"] in h.DATASETS,"Unknown dataset")
    return question,f

def resolve_question(question,filters,anchor,norm):
    q,f=clean_input(question,filters)
    qh=e.hints(q,f,norm)
    # Explicit title/quote markers or explicit filters override old topics. The automatic
    # quote-question heuristic must not mistake a pronoun phrase for an actual quotation.
    is_follow=bool(FOLLOWUP.search(q) or REFERENCE.search(q))
    explicit=bool(h.TITLE_RE.findall(q) or h.QUOTE_RE.findall(q) or f.get("title") or f.get("quote"))
    if explicit or (not is_follow and (qh["titles"] or qh["quotes"])):
        return {"mode":"EXPLICIT","original_question":q,"resolved_question":q,"filters":f,"anchor_used":None}
    if not is_follow:
        return {"mode":"STANDALONE","original_question":q,"resolved_question":q,"filters":f,"anchor_used":None}
    if anchor is None:
        return {"mode":"CLARIFY","original_question":q,"resolved_question":None,"filters":f,"anchor_used":None}
    # Preserve every prior explicit constraint for a contextual follow-up.
    inherited=dict(anchor["filters"])
    inherited.update(f)
    resolved=f"关于《{anchor['title']}》，{q}"
    if len(resolved)>256:
        return {"mode":"CLARIFY","original_question":q,"resolved_question":None,"filters":f,"anchor_used":None}
    return {"mode":"CONTEXT","original_question":q,"resolved_question":resolved,
            "filters":inherited,"anchor_used":copy.deepcopy(anchor)}

def infer_anchor(pack,answer,norm):
    # Only create an anchor from a DIRECT, model-selected, provenance-validated answer.
    if answer["decision"]!="SOURCE_RECORDS" or not answer["citations"]:return None
    items=answer["citations"]
    recorded=[x.get("title_as_recorded") or "" for x in items]
    hints=pack["query_hints"]["titles"]
    if len(hints)==1 and all(norm(t).startswith(hints[0]) for t in recorded):
        title=hints[0]
    elif len({norm(x) for x in recorded})==1 and norm(recorded[0]):
        title=recorded[0]
    else:return None
    if not title or len(title)>80:return None
    return {"title":title,"filters":dict(pack["filters"]),
            "basis":"PRIOR_VERIFIED_DIRECT_ANSWER"}

def context_messages(pack,resolution,history):
    current=g.messages_for(pack)
    system=current[0]["content"]+(
        "\n前面的对话只提供指代语境，不能作为当前问题的出处证据。"
        "只使用最后一条用户消息中的当前证据与编号；不得沿用旧编号或旧结论。"
        "当前问题已经在可信会话上下文内完成指代解析。")
    messages=[{"role":"system","content":system}]
    for turn in history[-PROMPT_HISTORY:]:
        messages.append({"role":"user","content":safe_json({"previous_question":turn["question"]})})
        messages.append({"role":"assistant","content":safe_json({"previous_decision":turn["decision"],
                                                                 "previous_verified_subject":turn.get("anchor")})})
    data=json.loads(current[-1]["content"])
    data["original_question"]=resolution["original_question"]
    data["resolution_mode"]=resolution["mode"]
    messages.append({"role":"user","content":safe_json(data)})
    return messages

ABSTENTION_GUARDRAIL="DROP_CITATIONS_ON_MODEL_ABSTAIN"

def enforce_model_plan(pack,raw_plan,trace):
    """Preserve raw output. Only recover a genuinely model-selected refusal.

    This narrow guard cannot produce a positive answer, add evidence, alter
    a decision, or forgive unrecognized/duplicate citation IDs. Keep the
    accepted PR05-06 validator and its complete checks on the effective plan.
    """
    trace.update({"raw_plan":copy.deepcopy(raw_plan),"raw_model_plan_validated":False,
                  "effective_plan_validated":False,"guardrail_action":None})
    effective=raw_plan
    try:
        g.validate_decision(pack,raw_plan)
    except ValueError as exc:
        trace["raw_model_plan_error"]=str(exc)
        # The accepted validator checks exact keys, decision, ID types,
        # uniqueness and membership BEFORE this particular cross-field rule.
        allowed={x["citation_id"] for x in pack["citations"]}
        if not (str(exc)=="Abstention cannot cite selected records"
                and type(raw_plan) is dict and set(raw_plan)=={"decision","citation_ids"}
                and raw_plan["decision"]=="ABSTAIN"
                and type(raw_plan["citation_ids"]) is list and raw_plan["citation_ids"]
                and all(type(x) is str and x in allowed for x in raw_plan["citation_ids"])
                and len(set(raw_plan["citation_ids"]))==len(raw_plan["citation_ids"])):
            raise
        effective={"decision":"ABSTAIN","citation_ids":[]}
        trace.update({"guardrail_action":ABSTENTION_GUARDRAIL,
                      "guardrail_removed_ids":list(raw_plan["citation_ids"]),
                      "decision_origin":"QWEN_ABSTAIN_WITH_OUTPUT_GUARDRAIL"})
    else:
        trace["raw_model_plan_validated"]=True
    g.validate_decision(pack,effective)
    trace["effective_plan_validated"]=True
    return effective

def answer_with_history(engine,client,pack,resolution,history,trace):
    g.validate_evidence(engine,pack)
    if pack["status"] in g.EMPTY:
        return g.answer_with_evidence(engine,client,pack,trace)
    messages=context_messages(pack,resolution,history)
    trace.update({"question":pack["question"],"evidence_status":pack["status"],"model_called":False,
                  "history_turns_in_prompt":min(len(history),PROMPT_HISTORY),"prompt_token_budget_validated":False})
    prepared=g.count_tokens(client,messages)
    trace["prepared_prompt_tokens"]=prepared
    context=getattr(client,"ctx_size",g.CTX)
    if prepared+g.MAX_OUTPUT+g.SAFETY_MARGIN>context:
        plan={"decision":"ABSTAIN","citation_ids":[]}
        answer=g.render_answer(pack,plan,"TOKEN_BUDGET")
        trace.update({"decision_origin":"DETERMINISTIC_TOKEN_BUDGET","plan":plan,"answer":answer})
        return answer
    payload={"model":client.model_id,"messages":messages,"temperature":0,"seed":42,
             "max_tokens":g.MAX_OUTPUT,"cache_prompt":False,"stream":False,
             "response_format":{"type":"json_schema","json_schema":{
                "name":"source_answer","strict":True,"schema":g.schema_for([x["citation_id"] for x in pack["citations"]])}}}
    trace.update({"model_called":True,"request":payload,"decision_origin":"QWEN"})
    started=time.monotonic()
    response=client.request("/v1/chat/completions",payload,timeout=1200)
    trace.update({"response":response,"inference_seconds":round(time.monotonic()-started,3)})
    plan,tokens=g.validate_response(response,prepared,context,g.MAX_OUTPUT)
    trace.update(tokens);trace["prompt_token_budget_validated"]=True
    plan=enforce_model_plan(pack,plan,trace)
    reason="MODEL_ABSTAIN" if plan["decision"]=="ABSTAIN" else None
    answer=g.render_answer(pack,plan,reason)
    g.validate_answer(pack,plan,answer,reason)
    trace.update({"plan":plan,"answer":answer,"citation_integrity_validated":True})
    return answer

class ChatService:
    """Sessions are bounded, server-owned memory. Each request uses a thread-local SQLite connection."""
    def __init__(self,engine_factory,qwen,norm,trace_callback=None):
        self.engine_factory=engine_factory
        self.qwen=qwen
        self.norm=norm
        self.trace_callback=trace_callback
        self.sessions=OrderedDict()
        self.lock=threading.RLock()
    def new_session(self):
        with self.lock:
            ident=uuid.uuid4().hex
            self.sessions[ident]={"history":[],"anchor":None}
            if len(self.sessions)>MAX_SESSIONS:self.sessions.popitem(last=False)
            return ident
    def chat(self,session_id,question,filters):
        with self.lock:
            if session_id not in self.sessions:raise KeyError("Unknown or expired session")
            sess=self.sessions[session_id]
            self.sessions.move_to_end(session_id)
            if len(sess["history"])>=MAX_TURNS:raise ValueError("Session turn limit reached; start a new session")
            started=time.monotonic()
            resolution=resolve_question(question,filters,sess["anchor"],self.norm)
            trace={"session_id":session_id,"turn":len(sess["history"])+1,
                   "resolution":resolution,"prior_turn_count":len(sess["history"]),"status":"FAILED"}
            try:
                if resolution["mode"]=="CLARIFY":
                    answer={"decision":"CLARIFY","refusal_reason":"AMBIGUOUS_CONTEXT",
                            "answer_text":CLARIFY_TEXT,"citations":[],"historical_adjudication_completed":False}
                    trace.update({"model_called":False,"decision_origin":"DETERMINISTIC_CLARIFICATION","answer":answer})
                    anchor=None
                else:
                    with self.engine_factory() as engine:
                        pack=e.prepare_evidence(engine,resolution["resolved_question"],resolution["filters"])
                        trace["pack"]=pack
                        answer=answer_with_history(engine,self.qwen,pack,resolution,sess["history"],trace)
                        anchor=infer_anchor(pack,answer,engine.norm)
                sess["history"].append({"question":resolution["original_question"],"decision":answer["decision"],"anchor":anchor})
                # Refusal, ambiguity or semantic-only results do not silently retain stale subjects.
                sess["anchor"]=anchor
                trace.update({"status":"PASSED","next_anchor":anchor,"elapsed_seconds":round(time.monotonic()-started,3)})
                return {"session_id":session_id,"turn":trace["turn"],"resolution":resolution,
                        "answer":answer,"next_anchor":anchor,
                        "usage":{"model_called":trace.get("model_called",False),
                                 "prompt_tokens":trace.get("actual_prompt_tokens",0),
                                 "completion_tokens":trace.get("completion_tokens",0),
                                 "context_turns":trace.get("history_turns_in_prompt",0),
                                 "raw_model_plan_validated":trace.get("raw_model_plan_validated"),
                                 "guardrail_action":trace.get("guardrail_action"),
                                 "elapsed_seconds":trace["elapsed_seconds"]}}
            except Exception as exc:
                sess["anchor"]=None
                trace["error"]=str(exc) or type(exc).__name__
                raise
            finally:
                # Only diagnostic runs configure a callback; interactive queries are not written to disk by default.
                if self.trace_callback:self.trace_callback(trace)

def make_app(service,html_path):
    from fastapi import FastAPI,HTTPException
    from fastapi.responses import HTMLResponse
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    from pydantic import BaseModel,Field,ConfigDict
    class SessionRequest(BaseModel):
        model_config=ConfigDict(extra="forbid")
        request_id:str|None=Field(default=None,pattern=r"^[0-9a-f]{32}$")
    class ChatRequest(SessionRequest):
        session_id:str=Field(min_length=32,max_length=32)
        question:str=Field(min_length=1,max_length=256)
        filters:dict[str,str]=Field(default_factory=dict)
    app=FastAPI(title="TangPoetry-RAG",version="1.0",docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost"])
    # Use a pure ASGI wrapper rather than BaseHTTPMiddleware's request/response
    # relay: keep request-body and disconnect handling within the native stack.
    class LocalWriteOnly:
        def __init__(self,app):self.app=app
        async def __call__(self,scope,receive,send):
            if scope["type"]!="http":
                return await self.app(scope,receive,send)
            from starlette.datastructures import Headers,MutableHeaders
            from fastapi.responses import JSONResponse
            headers=Headers(scope=scope)
            async def secured_send(message):
                if message["type"]=="http.response.start":
                    out=MutableHeaders(scope=message)
                    out["Cache-Control"]="no-store"
                    out["X-Content-Type-Options"]="nosniff"
                    out["X-Frame-Options"]="DENY"
                await send(message)
            if scope["method"]=="POST":
                origin=headers.get("origin")
                if origin and origin not in ("http://127.0.0.1:8765","http://localhost:8765"):
                    return await JSONResponse({"detail":"Cross-origin writes are disabled"},status_code=403)(scope,receive,secured_send)
                # All accepted clients send small JSON bodies with a fixed length.
                if not headers.get("content-length","").isdigit():
                    return await JSONResponse({"detail":"Content-Length required"},status_code=411)(scope,receive,secured_send)
                if int(headers["content-length"])>8192:
                    return await JSONResponse({"detail":"Request too large"},status_code=413)(scope,receive,secured_send)
            await self.app(scope,receive,secured_send)
    app.add_middleware(LocalWriteOnly)
    replay=OrderedDict()
    def once(endpoint,payload,action):
        # A response may be lost after the handler has committed a turn. Retrying
        # the same validated request ID must return that result, not append a turn.
        rid=payload.request_id
        if rid is None:return action()
        signature=(endpoint,payload.model_dump_json(exclude={"request_id"}))
        with service.lock:
            if rid in replay:
                saved_signature,result=replay[rid]
                if saved_signature!=signature:
                    raise HTTPException(status_code=409,detail="Request ID reused with different content")
                if result["session_id"] not in service.sessions:
                    raise HTTPException(status_code=404,detail="Session expired; start a new session")
                replay.move_to_end(rid)
                return copy.deepcopy(result)
            result=action()
            replay[rid]=(signature,copy.deepcopy(result))
            if len(replay)>MAX_REPLAY_ENTRIES:replay.popitem(last=False)
            return result
    @app.get("/",response_class=HTMLResponse)
    def home():return html_path.read_text(encoding="utf-8")
    @app.get("/health")
    def health():return {"status":"ok","service":"TangPoetry-RAG","local_only":True}
    def new_session(payload):
        return once("session",payload,lambda:{"session_id":service.new_session()})
    # Consume and validate the POST JSON even for a new (empty) session body.
    new_session.__annotations__["payload"]=SessionRequest
    app.post("/api/session")(new_session)
    def chat(payload):
        try:return once("chat",payload,lambda:service.chat(payload.session_id,payload.question,payload.filters))
        except HTTPException:raise
        except KeyError as exc:raise HTTPException(status_code=404,detail="Session expired; start a new session") from exc
        except ValueError as exc:raise HTTPException(status_code=422,detail=str(exc)) from exc
        except Exception as exc:
            logging.getLogger("uvicorn.error").exception("Local retrieval/model request failed")
            raise HTTPException(status_code=503,detail="Local retrieval/model request failed; see console") from exc
    # Assign concrete annotation, avoiding local-scope forward references in different FastAPI versions.
    chat.__annotations__["payload"]=ChatRequest
    app.post("/api/chat")(chat)
    return app
