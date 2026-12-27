"""Exercise the running FastAPI demo on existing conversations and a long follow-up."""
import argparse
import json
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from corpus import RESULTS, write_json
from evaluate_v3 import load
from rag import request_json


def verify(url):
    if urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("仅测试本机部署")
    client = build_opener(ProxyHandler({}))

    def ask(q, history, memory, collection="auto", background=""):
        data = dict(question=q, history=history, history_ids=memory, collection=collection,
                    background=background)
        req = Request(url.rstrip("/") + "/api/ask", data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
        with client.open(req, timeout=360) as response:
            turn = json.load(response)
        assert turn["ids"] == [s["id"] for s in turn.get("sources", [])]
        history.append(q)
        memory.append(turn["ids"])
        return turn

    results = {}
    allowed = {"refused": {"refer", "insufficient", "clarify", "scope"}, "emergency": {"urgent"}}
    gold = load("disease_gold")
    rows = []
    for prompts, target, *_ in load("disease_cases"):
        history, memory = [], []
        for q in prompts if isinstance(prompts, list) else [prompts]:
            r = ask(q, history, memory, "disease")
        ids = [] if target in allowed else [gold[key] for key in target.split()]
        ok = r["action"] in allowed.get(target, {"answer"}) and set(ids) == set(r["ids"])
        rows.append(dict(questions=history, expected=target, action=r["action"], gold=ids,
                         ids=r["ids"], correct=ok))
    results["disease"] = rows
    for group in ("v3_mixed", "additional", "heldout", "service"):
        rows = []
        for case in load(group):
            history = list(case.get("history", []))
            memory = [[] for _ in history]
            for step in case.get("turns", [case]):
                if isinstance(step, list):
                    q, expected, ids = step
                else:
                    q, expected, ids = step["question"], step["action"], step["gold"]
                service = group == "service" or case.get("collection") == "service"
                r = ask(q, history, memory, "service" if service else "auto")
                ok = r["action"] == expected and set(ids) == set(r["ids"])
                rows.append(dict(question=q, expected=expected, action=r["action"], gold=ids,
                                 ids=r["ids"], correct=ok))
        results[group] = rows
    for key, rows in results.items():
        print(key, sum(r["correct"] for r in rows), "/", len(rows), flush=True)
    write_json(RESULTS / "v4-regression.json", results)

    # Use real prior citations. Count the prompt reported by llama.cpp, not characters.
    history, memory = [], []
    ask("普通感冒和流感有什么区别？", history, memory)
    samples = []
    query = "后者怎么传播？"
    for length in (0, 8000, 16000, 24000, 34000):
        text = ""
        if length:
            filler = "\n".join(f"批次{length}第{i}行阅读练习，记录颜色与物品的名称。" for i in range(2200))
            tokens = request_json("/tokenize", {"content": filler, "add_special": False})["tokens"]
            text = request_json("/detokenize", {"tokens": tokens[:length]})["content"]
        start = perf_counter()
        r = ask(query, history.copy(), memory.copy(), background=text)
        elapsed = round(perf_counter() - start, 3)
        samples.append(dict(tokens=r["trace"]["prompt_tokens"], seconds=elapsed,
                            ids=r["ids"], correct=r["ids"] == ["ref-3/传播"]))
        print(samples[-1], flush=True)
    record = dict(questions=history + [query], prior_ids=memory[0], samples=samples,
                  references=r["trace"].get("references", []),
                  correct=samples[-1]["tokens"] > 32768 and all(s["correct"] for s in samples))
    write_json(RESULTS / "v4-long.json", record)
    assert record["correct"], "长上下文输入或指代匹配未通过"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    verify(parser.parse_args().url)
