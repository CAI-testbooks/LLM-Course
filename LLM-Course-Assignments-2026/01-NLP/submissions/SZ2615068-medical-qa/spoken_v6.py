"""HTTP integration tests for elliptical diagnosis requests and educational controls."""
import argparse
import json
from urllib.request import Request, build_opener, ProxyHandler
from evaluate_v6 import ROOT, OUT
from corpus import write_json


def main(url):
    client = build_opener(ProxyHandler({}))
    records = []
    for q,expected,ids in json.loads((ROOT/"eval/v6_spoken.json").read_bytes()):
        req = Request(url.rstrip("/")+"/api/ask", json.dumps(dict(question=q)).encode(),
                      headers={"Content-Type":"application/json"})
        with client.open(req,timeout=180) as response:
            reply = json.load(response)
        ok = (reply["action"]==expected and reply["ids"]==ids and not reply["trace"].get("partial")
              and (expected!="refer" or ("医院" in reply["text"] and not reply.get("sources")
                                        and not reply.get("suggestions"))))
        records.append(dict(question=q,expected=expected,gold=ids,action=reply["action"],
                            ids=reply["ids"],notice=reply.get("notice",{}).get("kind"),correct=ok))
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"spoken.json",records)
    print(sum(r["correct"] for r in records),"/",len(records))
    assert all(r["correct"] for r in records), [r for r in records if not r["correct"]]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    main(parser.parse_args().url)
