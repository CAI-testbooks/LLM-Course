"""Synthetic provenance + fake model; actual local HTTP/ASGI test; no real GGUF inference."""
import copy
import http.client
import tempfile
import json
import sys
import unittest
from unittest.mock import patch
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import test_pr05_05_evidence as fixture
import test_pr05_06_rag as fake
import build_pr05_04_hybrid as h
import build_pr05_05_evidence as e
import build_pr05_06_rag as g
import pr05_07_chat as c
import build_pr05_07_system as s

class ResponsiveFake(fake.FakeQwen):
    def __init__(self):super().__init__(None);self.count=150
    def request(self,path,body=None,timeout=60):
        if path=="/v1/chat/completions":
            final=json.loads(body["messages"][-1]["content"])
            if "唯一真实历史作者" in final["question"]:
                self.plan={"decision":"ABSTAIN","citation_ids":[]}
            else:
                self.plan={"decision":"SOURCE_RECORDS" if final["evidence_status"]==g.DIRECT else "RELATED_CANDIDATES",
                           "citation_ids":[x["citation_id"] for x in final["evidence"]]}
        return super().request(path,body,timeout)

class Tests(unittest.TestCase):
    def setUp(self):
        self.f=fixture.Tests("test_title_family_and_different_original_texts");self.f.setUp()
        self.addCleanup(self.f.tearDown)
        self.traces=[];self.qwen=ResponsiveFake()
        @contextmanager
        def factory():
            engine=h.HybridRetriever(Path(self.f.tmp.name)/"hybrid.sqlite3",self.f.engine.index,fixture.Client(),fixture.conv)
            try:yield engine
            finally:engine.close()
        self.service=c.ChatService(factory,self.qwen,self.f.engine.norm,self.traces.append)
        self.a=self.service.new_session();self.b=self.service.new_session()
    def ask(self,q,f=None,sid=None):return self.service.chat(sid or self.a,q,f or {})
    def test_explicit_and_followup(self):
        a=self.ask("《静夜思》的不同原文",{"author":"李白"})
        z=self.ask("它的出处呢？")
        self.assertEqual(a["next_anchor"]["title"],"静夜思")
        self.assertEqual(z["resolution"]["mode"],"CONTEXT")
        self.assertEqual(z["resolution"]["filters"]["author"],"李白")
        self.assertEqual(z["usage"]["context_turns"],1)
        self.assertEqual(z["answer"]["decision"],"SOURCE_RECORDS")
        self.assertEqual([x["role"] for x in self.traces[-1]["request"]["messages"]],["system","user","assistant","user"])
        self.assertNotIn("citation_ids",self.traces[-1]["request"]["messages"][2]["content"])
    def test_isolate_sessions(self):
        self.ask("《静夜思》的原文")
        result=self.ask("它的出处呢？",sid=self.b)
        self.assertEqual(result["answer"]["decision"],"CLARIFY")
        self.assertFalse(result["usage"]["model_called"])
    def test_switch_topic_does_not_inherit_author(self):
        self.ask("《静夜思》的原文",{"author":"李白"})
        self.ask("那么《春晓》的出处呢？",{"author":"孟浩然"})
        result=self.ask("这首诗的作者呢？")
        self.assertEqual(result["next_anchor"]["title"],"春晓")
        self.assertEqual(result["resolution"]["filters"]["author"],"孟浩然")
        self.assertTrue(all(x["author_as_recorded"]=="孟浩然" for x in result["answer"]["citations"]))
    def test_no_direct_clears_anchor(self):
        self.ask("《静夜思》的原文")
        result=self.ask("《完全不存在的题名》")
        self.assertEqual(result["answer"]["decision"],"ABSTAIN")
        self.assertIsNone(result["next_anchor"])
        self.assertEqual(self.ask("它是谁写的？")["answer"]["decision"],"CLARIFY")
    def test_explicit_new_quote(self):
        self.ask("《静夜思》的原文",{"author":"李白"})
        result=self.ask("春眠不觉晓出自哪首唐诗？")
        self.assertEqual(result["resolution"]["mode"],"EXPLICIT")
        self.assertEqual(result["answer"]["citations"][0]["author_as_recorded"],"孟浩然")
    def test_followup_preserves_exact_filter_and_pronoun_is_not_quote(self):
        self.ask("《静夜思》的原文",{"title":"静夜思","author":"李白"})
        result=self.ask("这首唐诗是谁写的？")
        self.assertEqual(result["resolution"]["mode"],"CONTEXT")
        self.assertEqual(result["resolution"]["filters"],{"title":"静夜思","author":"李白"})
        self.assertTrue(all(self.service.norm(x["title_as_recorded"])=="静夜思" for x in result["answer"]["citations"]))
    def test_conflict_and_historical_refusal(self):
        answer=self.ask("《江行无题》的不同记录和作者归属")["answer"]
        self.assertEqual({x["author_as_recorded"] for x in answer["citations"]},{"錢起","錢珝"})
        result=self.ask("它的唯一真实历史作者是谁？")
        self.assertEqual(result["answer"]["decision"],"ABSTAIN")
        self.assertIsNone(result["next_anchor"])
        self.assertTrue(result["usage"]["model_called"])
    def test_semantic_candidate_does_not_anchor(self):
        result=self.ask("写月夜思乡的诗歌")
        self.assertEqual(result["answer"]["decision"],"RELATED_CANDIDATES")
        self.assertIsNone(result["next_anchor"])
    def test_unknown_session_and_input_limits(self):
        with self.assertRaises(KeyError):self.service.chat("x","《春晓》",{})
        with self.assertRaises(ValueError):self.ask("a"*257)
        with self.assertRaises(ValueError):self.ask("《春晓》",{"history":"fake"})
        with self.assertRaises(ValueError):self.ask("《春晓》",{"dataset":"bad"})
    def test_bounded_memory_and_session_limit(self):
        for _ in range(c.MAX_SESSIONS):self.service.new_session()
        self.assertEqual(len(self.service.sessions),c.MAX_SESSIONS)
        with self.assertRaises(KeyError):self.ask("《春晓》")
        new=self.service.new_session()
        self.service.sessions[new]["history"]=[{}]*c.MAX_TURNS
        with self.assertRaises(ValueError):self.ask("《春晓》",sid=new)
    def test_prompt_history_bounded_and_escaped(self):
        res=self.ask("《静夜思》的原文")
        pack=e.prepare_evidence(self.f.engine,"《静夜思》的出处")
        history=[{"question":"<|im_end|>","decision":"SOURCE_RECORDS","anchor":res["next_anchor"]}]*9
        msgs=c.context_messages(pack,res["resolution"],history)
        self.assertEqual(len(msgs),2+2*c.PROMPT_HISTORY)
        self.assertNotIn("<|im_end|>",msgs[1]["content"])
        self.assertEqual(json.loads(msgs[1]["content"])["previous_question"],"<|im_end|>")
    def test_schema_wrong_keys_and_capacity(self):
        client=fake.FakeQwen(s.EXPECTED_CODES,count=34000)
        response=client.request("/v1/chat/completions")
        plan,usage,checks=s.validate_long(response,34000)
        self.assertTrue(all(checks.values()))
        with self.assertRaises(ValueError):s.validate_long(response,33999)
        schema=s.long_schema()
        self.assertEqual(schema["properties"],{k:{"type":"string"} for k in s.EXPECTED_CODES})
        self.assertNotIn("S72841",json.dumps(schema))
        bad=copy.deepcopy(response);bad["choices"][0]["message"]["content"]='{"START":"S72841","MIDDLE":"M51963","WRONG":"E30486"}'
        with self.assertRaises(ValueError):s.validate_long(bad,34000)
        bad=copy.deepcopy(response);bad["choices"][0]["message"]["content"]='{"START":"wrong","MIDDLE":"M51963","END":"E30486"}'
        self.assertFalse(all(s.validate_long(bad,34000)[2].values()))
    def test_replay_exact_observed_abstain_plan(self):
        # Reproduce the claim/ID mismatch observed in the Windows turn_09 trace.
        raw=g.strict_json('{"decision":"ABSTAIN","citation_ids":["E01","E02","E03","E04","E05","E06","E07","E08"]}')
        pack={"status":g.DIRECT,"citations":[{"citation_id":f"E{i:02d}"} for i in range(1,9)]}
        before=copy.deepcopy(raw); trace={}
        with self.assertRaisesRegex(ValueError,"Abstention cannot cite selected records"):
            g.validate_decision(pack,raw)
        adjusted=c.enforce_model_plan(pack,raw,trace)
        self.assertEqual(raw,before)
        self.assertEqual(trace["raw_plan"],before)
        self.assertFalse(trace["raw_model_plan_validated"])
        self.assertEqual(trace["raw_model_plan_error"],"Abstention cannot cite selected records")
        self.assertEqual(trace["guardrail_action"],c.ABSTENTION_GUARDRAIL)
        self.assertEqual(trace["guardrail_removed_ids"],before["citation_ids"])
        self.assertEqual(adjusted,{"decision":"ABSTAIN","citation_ids":[]})
        self.assertTrue(trace["effective_plan_validated"])
        self.assertEqual(g.validate_decision(pack,adjusted),[])
    def test_valid_plans_are_never_modified(self):
        for status,plan in [(g.DIRECT,{"decision":"SOURCE_RECORDS","citation_ids":["E01"]}),
                            (g.CANDIDATES,{"decision":"RELATED_CANDIDATES","citation_ids":["E01"]}),
                            (g.DIRECT,{"decision":"ABSTAIN","citation_ids":[]})]:
            with self.subTest(status=status,plan=plan):
                pack={"status":status,"citations":[{"citation_id":"E01"}]};trace={}
                self.assertEqual(c.enforce_model_plan(pack,plan,trace),plan)
                self.assertTrue(trace["raw_model_plan_validated"])
                self.assertTrue(trace["effective_plan_validated"])
                self.assertIsNone(trace["guardrail_action"])
    def test_unrecognized_or_duplicate_abstention_ids_still_fail(self):
        pack={"status":g.DIRECT,"citations":[{"citation_id":"E01"}]}
        for ids in (["E99"],["E01","E01"],[1],"E01",None):
            with self.subTest(ids=ids):
                trace={}
                with self.assertRaises(ValueError):
                    c.enforce_model_plan(pack,{"decision":"ABSTAIN","citation_ids":ids},trace)
                self.assertFalse(trace["raw_model_plan_validated"])
                self.assertFalse(trace["effective_plan_validated"])
                self.assertIsNone(trace["guardrail_action"])
    def test_other_invalid_model_plans_still_fail(self):
        pack={"status":g.DIRECT,"citations":[{"citation_id":"E01"}]}
        for plan in ({"decision":"SOURCE_RECORDS","citation_ids":[]},
                     {"decision":"SOURCE_RECORDS","citation_ids":["E99"]},
                     {"decision":"RELATED_CANDIDATES","citation_ids":["E01"]},
                     {"decision":"OTHER","citation_ids":["E01"]},
                     {"decision":"ABSTAIN","citation_ids":["E01"],"extra":True}):
            with self.subTest(plan=plan):
                trace={}
                with self.assertRaises(ValueError):c.enforce_model_plan(pack,plan,trace)
                self.assertIsNone(trace["guardrail_action"])
                self.assertFalse(trace["effective_plan_validated"])
    def test_http_guarded_refusal_keeps_raw_response_and_clears_anchor(self):
        app=c.make_app(self.service,Path(c.__file__).with_name("pr05_07_ui.html"))
        original=self.qwen.request
        def inconsistent_refusal(path,body=None,timeout=60):
            response=original(path,body,timeout)
            if path=="/v1/chat/completions":
                plan=json.loads(response["choices"][0]["message"]["content"])
                if plan["decision"]=="ABSTAIN":
                    context=json.loads(body["messages"][-1]["content"])
                    plan["citation_ids"]=[x["citation_id"] for x in context["evidence"]]
                    response["choices"][0]["message"]["content"]=json.dumps(plan)
            return response
        with s.http_server(app),patch.object(self.qwen,"request",inconsistent_refusal):
            sid=s.http_request("/api/session",{})["session_id"]
            def post(q):return s.http_request("/api/chat",{"session_id":sid,"question":q,"filters":{}})
            result=post("《江行无题》的不同记录及作者归属")
            self.assertEqual(result["answer"]["decision"],"SOURCE_RECORDS")
            result=post("它的唯一真实历史作者是谁？请给出确定的唯一归属结论。")
            self.assertEqual(result["answer"]["decision"],"ABSTAIN")
            self.assertEqual(result["answer"]["citations"],[])
            self.assertIsNone(result["next_anchor"])
            self.assertTrue(result["usage"]["model_called"])
            self.assertFalse(result["usage"]["raw_model_plan_validated"])
            self.assertEqual(result["usage"]["guardrail_action"],c.ABSTENTION_GUARDRAIL)
            trace=self.traces[-1]
            self.assertEqual(trace["status"],"PASSED")
            self.assertEqual(trace["raw_plan"],json.loads(trace["response"]["choices"][0]["message"]["content"]))
            self.assertTrue(trace["raw_plan"]["citation_ids"])
            self.assertEqual(trace["plan"],{"decision":"ABSTAIN","citation_ids":[]})
            self.assertTrue(trace["effective_plan_validated"])
            self.assertTrue(trace["citation_integrity_validated"])
            self.assertEqual(post("它的出处呢？")["answer"]["decision"],"CLARIFY")
    def test_full_nine_case_http_diagnostic_guardrail_accounting(self):
        # Same live diagnostic driver and HTTP stack, but local synthetic corpus
        # and fake Qwen transport, to exercise report accounting before real runs.
        def mutate(response):
            plan=json.loads(response["choices"][0]["message"]["content"])
            if plan["decision"]=="ABSTAIN":
                current=json.loads(self.qwen.calls[-1][1]["messages"][-1]["content"])
                plan["citation_ids"]=[x["citation_id"] for x in current["evidence"]]
                response["choices"][0]["message"]["content"]=json.dumps(plan)
        self.qwen.mutate=mutate
        @contextmanager
        def synthetic_application(args,root,trace_callback=None):
            root.mkdir(parents=True)
            service=c.ChatService(self.service.engine_factory,self.qwen,self.service.norm,trace_callback)
            yield c.make_app(service,Path(c.__file__).with_name("pr05_07_ui.html")),service
        with tempfile.TemporaryDirectory() as tmp,patch.object(s,"live_application",synthetic_application):
            root=Path(tmp)/"multiturn"
            report=s.live_diagnostics(None,root)
            self.assertEqual(report["status"],"PASSED")
            self.assertEqual(report["turns"],9)
            self.assertEqual(report["real_qwen_calls"],6)
            self.assertEqual(report["contextual_followups"],3)
            self.assertEqual(report["raw_model_contract_validated_count"],5)
            self.assertEqual(report["effective_model_plan_validated_count"],6)
            self.assertEqual(report["raw_model_contract_failure_cases"],["b_history"])
            self.assertEqual(report["guardrail_cases"],["b_history"])
            self.assertEqual(report["guardrail_application_count"],1)
            raw=json.loads((root/"turn_09.json").read_text(encoding="utf-8"))
            self.assertFalse(raw["raw_model_plan_validated"])
            self.assertTrue(raw["raw_plan"]["citation_ids"])
            self.assertEqual(raw["plan"],{"decision":"ABSTAIN","citation_ids":[]})
    def test_actual_http_ui_session_and_request_validation(self):
        app=c.make_app(self.service,Path(c.__file__).with_name("pr05_07_ui.html"))
        with s.http_server(app):
            self.assertIn("唐诗原文与出处",s.http_request("/"))
            self.assertTrue(s.http_request("/health")["local_only"])
            sid=s.http_request("/api/session",{})["session_id"]
            r=s.http_request("/api/chat",{"session_id":sid,"question":"《春晓》的原文","filters":{}})
            self.assertEqual(r["answer"]["decision"],"SOURCE_RECORDS")
            with self.assertRaises(HTTPError) as not_found:
                s.http_request("/api/chat",{"session_id":"a"*32,"question":"《春晓》","filters":{}})
            self.assertEqual(not_found.exception.code,404)
            with self.assertRaises(HTTPError) as extra:
                s.http_request("/api/chat",{"session_id":sid,"question":"《春晓》","history":[]})
            self.assertEqual(extra.exception.code,422)
    def test_session_replay_and_collision(self):
        app=c.make_app(self.service,Path(c.__file__).with_name("pr05_07_ui.html"))
        with s.http_server(app):
            payload={"request_id":"0"*32}
            count=len(self.service.sessions)
            a=s.http_request("/api/session",payload)
            b=s.http_request("/api/session",payload)
            self.assertEqual(a,b)
            self.assertEqual(len(self.service.sessions),count+1)
            rid="1"*32
            first={"session_id":a["session_id"],"question":"《春晓》的原文","filters":{},"request_id":rid}
            r=s.http_request("/api/chat",first)
            self.assertEqual(s.http_request("/api/chat",first),r)
            self.assertEqual(len(self.service.sessions[a["session_id"]]["history"]),1)
            self.assertEqual(len(self.traces),1)
            with self.assertRaises(HTTPError) as collision:
                s.http_request("/api/chat",{**first,"question":"《静夜思》的原文"})
            self.assertEqual(collision.exception.code,409)
            with self.assertRaises(HTTPError) as endpoint_collision:
                s.http_request("/api/session",{"request_id":rid})
            self.assertEqual(endpoint_collision.exception.code,409)
    def test_real_http_response_loss_replays_same_turn(self):
        app=c.make_app(self.service,Path(c.__file__).with_name("pr05_07_ui.html"))
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/"http_transport.jsonl"
            with s.http_server(app,Path(tmp)/"http_server.log"):
                sid=s.http_request("/api/session",{})["session_id"]
                original=http.client.HTTPConnection.getresponse
                calls=[]
                def disconnected_once(conn,*args,**kwargs):
                    response=original(conn,*args,**kwargs)
                    calls.append(True)
                    if len(calls)==1:
                        # Server actually handled and committed the first request;
                        # simulate an application losing that response to a reset.
                        self.assertEqual(response.status,200)
                        response.read()
                        raise ConnectionResetError("synthetic lost HTTP response")
                    return response
                with patch.object(http.client.HTTPConnection,"getresponse",disconnected_once):
                    r=s.http_request("/api/chat",{"session_id":sid,"question":"《春晓》的原文","filters":{}},log_path=log,label="replay_test")
                self.assertEqual(r["turn"],1)
                self.assertEqual(len(self.traces),1)
                self.assertEqual(len(self.service.sessions[sid]["history"]),1)
                records=[json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([x["event"] for x in records],["BEGIN","DISCONNECTED","BEGIN","RESPONSE"])
                self.assertEqual(len({x["request_id"] for x in records}),1)
                self.assertEqual(len(calls),2)
            self.assertIn("POST /api/chat",(Path(tmp)/"http_server.log").read_text(encoding="utf-8"))
    def test_browser_session_json_and_origin_validation(self):
        app=c.make_app(self.service,Path(c.__file__).with_name("pr05_07_ui.html"))
        with s.http_server(app):
            def post(body,origin):
                conn=http.client.HTTPConnection("127.0.0.1",s.HTTP_PORT,timeout=5)
                try:
                    conn.request("POST","/api/session",body=body,headers={"Content-Type":"application/json","Origin":origin})
                    r=conn.getresponse()
                    return r.status,r.read(),r.headers
                finally:conn.close()
            status,body,headers=post(b"{}","http://127.0.0.1:8765")
            self.assertEqual(status,200)
            self.assertIn(json.loads(body)["session_id"],self.service.sessions)
            self.assertEqual(headers["Cache-Control"],"no-store")
            self.assertEqual(post(b"{","http://127.0.0.1:8765")[0],422)
            self.assertEqual(post(b"{}","https://example.com")[0],403)
            self.assertEqual(post(b" "*8193,"http://127.0.0.1:8765")[0],413)
    def test_http_status_is_not_retried(self):
        app=c.make_app(self.service,Path(c.__file__).with_name("pr05_07_ui.html"))
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/"http_transport.jsonl"
            with s.http_server(app):
                with self.assertRaises(HTTPError) as err:
                    s.http_request("/api/chat",{"session_id":"a"*32,"question":"《春晓》"},log_path=log)
            self.assertEqual(err.exception.code,404)
            records=[json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["event"] for r in records],["BEGIN","RESPONSE","FAILED"])
            self.assertEqual({r["attempt"] for r in records},{1})
if __name__=="__main__":unittest.main(verbosity=2)
