"""Probe evidence selection at three positions using real, distinct medical questions as distractors."""
import random
import argparse
import json
import sqlite3
import time
from urllib.request import ProxyHandler, Request, build_opener
from corpus import DATABASE, RESULTS, write_json
from rag import FACTS, request_json, select_evidence


def run(api_url=None):
    with sqlite3.connect(DATABASE) as db:
        questions=[r[0] for r in db.execute("SELECT DISTINCT title FROM doc WHERE kind='qa' ORDER BY title")]
    random.Random(2026).shuffle(questions)
    # All background stays local. Results contain lengths and IDs only.
    full="\n".join(questions[:3000])
    token_ids=request_json("/tokenize",{"content":full,"add_special":False})["tokens"]
    if len(token_ids)<34000:
        raise RuntimeError("真实背景文本不足 34000 tokens")
    def decode(ids):
        return request_json("/detokenize",{"tokens":ids})["content"]
    head,tail=decode(token_ids[:17000]),decode(token_ids[17000:34000])
    if api_url:
        caller=build_opener(ProxyHandler({}))
        body=dict(question="那酱油也算吗？",history=["成人日常饮食怎么控盐？"],
                  collection="guide",background=head+tail)
        call=Request(api_url.rstrip("/")+"/api/ask",data=json.dumps(body).encode(),
                     headers={"Content-Type":"application/json"})
        with caller.open(call,timeout=360) as response:
            turn=json.load(response)
        count=turn["trace"]["prompt_tokens"]
        if count<=32768:
            raise RuntimeError("融合版 Web 接口的实际模型输入未超过 32768 tokens")
        record=dict(input_tokens=count,action=turn["action"],gold=["sodium"],predicted=turn["ids"],
                    hit=turn["ids"]==["sodium"],mode=turn["trace"]["mode"],
                    first_selection=turn["trace"].get("first_selection"),recheck_tokens=turn["trace"].get("recheck_tokens",0))
        write_json(RESULTS/"iteration-long.json",record)
        print(record,flush=True)
        return
    results=[]
    for name in ("开头","中间","末尾"):
        # Opaque labels prevent guessing the answer from a descriptive class name.
        labels=random.Random(2026+len(results)).sample(range(1000,9999),3)
        ids=[str(n) for n in labels]
        passages="\n".join("["+key+"] "+FACTS[f]["answer"] for key,f in zip(ids,["posture","sodium","record"]))
        arrangements={"开头":[passages,head,tail],"中间":[head,passages,tail],"末尾":[head,tail,passages]}
        started=time.perf_counter()
        predicted,tokens=select_evidence("酱油也要计入控盐吗？选出对应资料编号。","\n".join(arrangements[name]),ids)
        if tokens<=32768:
            raise RuntimeError("服务端记录的实际输入不足 32769 tokens")
        results.append(dict(position=name,input_tokens=tokens,gold=ids[1],predicted=predicted,
                            hit=predicted==ids[1],seconds=round(time.perf_counter()-started,2)))
        write_json(RESULTS/"iteration-positions.json",results)
        print(results[-1],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url",help="通过运行中的 FastAPI /api/ask 验证融合版的长文和追问")
    run(parser.parse_args().api_url)
