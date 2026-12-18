"""Check the integrated service on original cases, WHO retrieval and ordered long prompts."""
import argparse
import json
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from corpus import RESULTS, write_json
from evaluate_v3 import load
import verify_v4


def verify(url, output=None):
    if urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("仅测试本机部署")
    client = build_opener(ProxyHandler({}))

    def call(path, data=None):
        body = json.dumps(data).encode() if data else None
        req = Request(url.rstrip("/") + path, data=body, headers={"Content-Type": "application/json"})
        with client.open(req, timeout=360) as resp:
            return json.load(resp)

    info = call("/api/mode")
    assert info["library"]["articles"] == 138 and info["library"]["questions"] > 1000000
    assert info["disease"]["topics"] == 8799
    # Preserve the contributor's original measurements in results/v4-*.json.
    output = output or RESULTS / "team-v4"
    output.mkdir(parents=True, exist_ok=True)
    old = verify_v4.RESULTS
    try:
        verify_v4.RESULTS = output
        verify_v4.verify(url)
    finally:
        verify_v4.RESULTS = old
    old_results = json.loads((RESULTS / "v4-regression.json").read_text("utf8"))
    new_results = json.loads((output / "v4-regression.json").read_text("utf8"))
    for key, rows in old_results.items():
        actual = new_results[key]
        assert len(rows) == len(actual)
        for previous, current in zip(rows, actual):
            assert previous.get("question",previous.get("questions")) == current.get("question",current.get("questions"))
            if previous["correct"] and not current["correct"]:
                raise AssertionError((key, current))
    checks = []
    for group, q, action, ids in load("v4_boundaries"):
        r = call("/api/ask", dict(question=q, collection="auto"))
        urls = [s["url"] for s in r.get("sources", [])]
        ok = (r["action"] == action and ids == r["ids"] == [s["id"] for s in r.get("sources", [])]
              and not r.get("trace", {}).get("partial"))
        for s in r.get("sources", []):
            if s["id"] == "ref-17/症状":
                ok &= "infection-in-adults" in s["url"] and "成人" in s["answer"]
            elif s["id"] == "ref-19/症状":
                ok &= s["url"].endswith("/allergic-rhinitis/") and "花粉" in s["answer"]
        checks.append(dict(group=group, question=q, expected=action, gold=ids, action=r["action"],
                           ids=r["ids"], urls=urls, correct=ok))
    write_json(output / "boundaries.json", checks)
    print("Boundary", sum(r["correct"] for r in checks), "/", len(checks), flush=True)
    assert len(checks) == 12 and all(r["correct"] for r in checks), [r for r in checks if not r["correct"]]
    records = []
    for case in load("literature"):
        history, memory = [], []
        for q, section in case["turns"]:
            data = dict(question=q, collection="literature", history=history, history_ids=memory)
            r = call("/api/ask", data)
            actual = [[s["document"], s["title"]] for s in r.get("sources", [])]
            ok = actual == [[case["title"], section]] and r["action"] == "answer"
            records.append(dict(question=q, expected=[case["title"], section], actual=actual,
                                ids=r["ids"], correct=ok))
            history.append(q)
            memory.append(r["ids"])
    write_json(output / "literature.json", dict(library=info["library"], records=records))
    print("WHO", sum(r["correct"] for r in records), "/", len(records))
    assert len(records) == 18 and all(r["correct"] for r in records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    verify(parser.parse_args().url)
