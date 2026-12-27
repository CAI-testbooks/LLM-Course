"""Check what the live demo actually rendered, independent of A/B scoring."""
import argparse
import json
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from corpus import write_json
from evaluate_v5 import ROOT, OUT, suite


def main(url):
    if urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("仅测试本机部署")
    client = build_opener(ProxyHandler({}))
    references = json.loads((ROOT / "disease/authority.json").read_text("utf8"))
    expected = {doc["id"]+"/"+kind:(doc["name"], doc["url"], text)
                for doc in references for kind, text in doc["facts"].items()}
    cases, code = suite("heldout")
    recorded = json.loads((OUT / "heldout-phonetic.json").read_text("utf8"))
    assert recorded["cases_sha256"] == code
    checks, turns = [], 0
    for i, (case, done) in enumerate(zip(cases, recorded["rows"], strict=True),1):
        history, ids, seen = [], [], 0
        for op, value, _, _ in case["steps"]:
            if op == "reset":
                history, ids = [], []
                continue
            if seen == len(done["turns"]):
                break
            wanted = done["turns"][seen]
            q = ("确认病名：" if op == "pick" else "") + value
            assert q == wanted["q"]
            data = dict(question=q, history=history, history_ids=ids, collection="auto")
            req = Request(url.rstrip("/") + "/api/ask", json.dumps(data).encode(),
                          headers={"Content-Type":"application/json"})
            with client.open(req, timeout=180) as response:
                turn = json.load(response)
            assert (turn["action"],turn["ids"]) == (wanted["action"],wanted["ids"])
            assert turn["ids"] == [r["id"] for r in turn.get("sources",[])]
            for item in turn.get("sources",[]):
                ref = expected.get(item["id"])
                checks.append(dict(case=i,turn=seen+1,id=item["id"], matches=bool(
                    ref and ref == (item["document"],item["url"],item["answer"])
                    and item["quote"]==item["answer"] and not turn["text"])))
            history.append(q)
            ids.append(turn["ids"])
            seen += 1
            turns += 1
        assert seen == len(done["turns"])
    result = dict(cases_sha256=code, requests=turns, audited=len(checks),
                  mismatch=sum(not r["matches"] for r in checks), checks=checks)
    write_json(OUT/"audit.json", result)
    print("核查请求、引用和不匹配数", turns,len(checks),result["mismatch"])
    assert checks and not result["mismatch"]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    main(parser.parse_args().url)
