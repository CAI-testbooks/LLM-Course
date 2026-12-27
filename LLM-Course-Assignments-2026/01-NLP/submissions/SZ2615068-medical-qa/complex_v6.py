"""Evaluate multi-question routing and escalation. Score notice content separately."""
import json
from corpus import write_json
from evaluate_v6 import ROOT, OUT, build, digest


def main():
    raw = (ROOT/"eval/v6_complex.json").read_bytes().replace(b"\r\n",b"\n")
    cases = json.loads(raw)
    result = {"cases_sha256":digest(raw)}
    for mode in ("phonetic","guarded"):
        call = build(mode)
        rows = []
        groups = {}
        for group, question, action, ids in cases:
            reply = call(question, [], [])
            checked = reply["action"]==action and reply["ids"]==ids and not reply.get("trace",{}).get("partial")
            advice = None
            if group!="多问题":
                advice = bool(checked and ("120" if group=="紧急" else "医院") in reply.get("text","")
                              and not reply.get("sources") and not reply.get("suggestions"))
            scores = groups.setdefault(group,dict(n=0,correct=0,with_advice=0))
            scores["n"] += 1
            scores["correct"] += int(bool(checked))
            scores["with_advice"] += int(bool(advice))
            rows.append(dict(group=group,q=question,expected=action,gold=ids,action=reply["action"],
                             ids=reply["ids"],correct=bool(checked),advice=advice))
            if not checked or advice is False:
                print(mode,question,reply["action"],reply["ids"],advice,flush=True)
        print(mode,groups,flush=True)
        result[mode] = dict(groups=groups,rows=rows)
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"complex.json",result)


if __name__ == "__main__":
    main()
