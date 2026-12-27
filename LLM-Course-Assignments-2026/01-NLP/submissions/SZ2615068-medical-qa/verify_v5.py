"""Replay previous releases against the real local v5 HTTP service without replacing old results."""
import argparse
import json
from urllib.request import ProxyHandler, Request, build_opener

from corpus import RESULTS, write_json
from evaluate_team_v4 import cases
from verify_team_v4 import verify as previous


def verify(url, out=None):
    out = out or RESULTS / "v5" / "regression"
    previous(url, output=out)
    client = build_opener(ProxyHandler({}))
    scores = {}
    for suite, group, prompts, expected, gold in cases():
        history, ids = [], []
        for question in prompts:
            data = dict(question=question, history=history, history_ids=ids, collection="auto")
            req = Request(url.rstrip("/") + "/api/ask", json.dumps(data).encode(),
                          headers={"Content-Type": "application/json"})
            with client.open(req, timeout=180) as response:
                reply = json.load(response)
            assert reply["ids"] == [s["id"] for s in reply.get("sources", [])]
            history.append(question)
            ids.append(reply["ids"])
        ok = (reply["action"] == expected and reply["ids"] == gold
              and not reply["trace"].get("partial"))
        scores.setdefault(suite, []).append(dict(group=group, questions=prompts, gold=gold,
                                                  expected=expected, action=reply["action"],
                                                  ids=reply["ids"], correct=bool(ok)))
    write_json(out / "dialogues.json", scores)
    original = json.loads((out / "v4-regression.json").read_text("utf8"))
    groups = {**original, **scores}
    failed = []
    for key, rows in groups.items():
        print(key, sum(r["correct"] for r in rows), "/", len(rows))
        failed.extend(r for r in rows if not r["correct"])
    if failed:
        raise AssertionError(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    verify(parser.parse_args().url)
