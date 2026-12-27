"""Exercise the actual HTTP endpoints, including a >32k-token combined-mode request."""
import argparse
import json
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from corpus import ROOT, RESULTS, write_json
from rag import request_json


def verify(url):
    if urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("仅测试本机部署")
    caller = build_opener(ProxyHandler({}))

    def api(path, **data):
        body = json.dumps(data).encode() if data else None
        req = Request(url.rstrip("/") + path, data=body, headers={"Content-Type": "application/json"})
        with caller.open(req, timeout=360) as response:
            return json.load(response)

    info = api("/api/mode")
    assert info["disease"]["topics"] > 5000 and info["library"]["questions"] > 1_000_000
    records = []
    for case in json.loads((ROOT / "eval/literature.json").read_text(encoding="utf8")):
        history, memory = [], []
        for q, section in case["turns"]:
            turn = api("/api/ask", question=q, collection="literature", history=history, history_ids=memory)
            actual = [(s["document"], s["title"]) for s in turn["sources"]]
            records.append(dict(question=q, expected=[case["title"], section], ids=turn["ids"],
                                correct=actual == [(case["title"], section)]))
            history.append(q)
            memory.append(turn["ids"])

    probes = []
    for group in json.loads((ROOT / "eval/v3_mixed.json").read_text(encoding="utf8")):
        history, memory = [], []
        for q, expected, refs in group["turns"]:
            turn = api("/api/ask", question=q, history=history, history_ids=memory)
            assert all(d["url"].startswith("https://") for d in turn.get("sources", []))
            assert [d["id"] for d in turn.get("sources", [])] == turn["ids"]
            probes.append(dict(question=q, action=turn["action"], ids=turn["ids"],
                               correct=turn["action"] == expected and turn["ids"] == refs))
            history.append(q)
            memory.append(turn["ids"])

    # Synthetic neutral background, not real patient data. Only the last question supplies the task.
    source = "\n".join(f"阅读练习第{i}行，记录颜色与普通物品的名称。" for i in range(2400))
    ids = request_json("/tokenize", {"content": source, "add_special": False})["tokens"]
    context = request_json("/detokenize", {"tokens": ids[:34000]})["content"]
    large = api("/api/ask", question="它是怎么传播的？", history=["我想了解流感"],
                history_ids=[["ref-3/概述"]], background=context)
    n = large["trace"]["prompt_tokens"]
    assert n > 32768, "The server did not process >32k tokens"
    report = dict(library=info["library"], disease=info["disease"], model=info["model"],
                  literature=records, mixed=probes, long_context=dict(tokens=n, ids=large["ids"],
                  expected=["ref-3/传播"], hit=large["ids"] == ["ref-3/传播"]))
    write_json(RESULTS / "v3-web.json", report)
    print("WHO", sum(r["correct"] for r in records), len(records),
          "混合", sum(p["correct"] for p in probes), len(probes), report["long_context"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    verify(parser.parse_args().url)
