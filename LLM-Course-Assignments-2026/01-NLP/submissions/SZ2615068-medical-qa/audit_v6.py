"""Dictionary stress test, source lookup checks and optional full HTTP replay."""
import argparse
from collections import Counter
from contextlib import closing
import json
import re
from urllib.parse import unquote
from urllib.request import build_opener, ProxyHandler, Request

from corpus import write_json
from disease.bridge import library
from disease.resolve_name import resolver, syllable
from disease.source_match import match_paragraph
from evaluate_v6 import ROOT, OUT
from literature import connect


def vocabulary():
    """Replace one character by a deterministic neighbouring pronunciation in the lexicon."""
    lib = library()
    match = resolver(lib)
    inventory = Counter(c for key in lib.lookup for c in key if re.fullmatch("[一-龥]", c))
    substitutions = {}
    for c in sorted(inventory, key=lambda c: (-inventory[c], c)):
        substitutions.setdefault(syllable(c), c)
    def variants(p):
        for a, b in (("an","ang"),("en","eng"),("in","ing")):
            for x, y in ((a,b),(b,a)):
                if p.endswith(x):
                    yield p[:-len(x)] + y
        if p.startswith(("z","c","s")):
            yield p[0]+(p[2:] if p[1:2]=="h" else "h"+p[1:])
    def offered(term, mode):
        check = match.suggest(term + "有什么表现？", mode) or {}
        return [c["topic"] for c in check.get("candidates", [])]
    valid = sorted((key, topic) for key,topic in lib.lookup.items()
                   if re.fullmatch("[一-龥]{2}", key) and "症状" in lib.facets[topic])
    samples = set()
    for name, topic in valid:
        for i,c in enumerate(name):
            for sound in variants(syllable(c)):
                if sound in substitutions:
                    term = name[:i] + substitutions[sound] + name[i+1:]
                    if term not in lib.lookup:
                        samples.add((term,topic))
    rows = [dict(input=q, intended=target, **{m:offered(q,m) for m in ("phonetic","guarded")})
            for q,target in sorted(samples)]
    summary = {}
    for mode in ("phonetic","guarded"):
        summary[mode] = dict(hits=sum(r["intended"] in r[mode] for r in rows),
            wrong_only=sum(bool(r[mode]) and r["intended"] not in r[mode] for r in rows),
            empty=sum(not r[mode] for r in rows),
            unnecessary=sum(bool(offered(k,mode)) for k,_ in valid))
    return dict(eligible=len(valid), variants=len(rows), inputs=len({t for t,_ in samples}),
                metrics=summary, rows=rows)


def references():
    rows = []
    with closing(connect()) as db:
        for item in json.loads((ROOT/"disease/authority.json").read_bytes()):
            for field, text in item["facts"].items():
                found = match_paragraph(item["url"],field,text)
                row = dict(id=item["id"]+"/"+field, url=item["url"], paragraph=None)
                if found:
                    source = db.execute("SELECT s.url,p.section,p.body FROM paragraph p "
                                        "JOIN source s ON p.article=s.id WHERE p.id=?",(found["id"],)).fetchone()
                    assert unquote(source[0]) == unquote(item["url"])
                    assert source[1:] == (found["section"],found["text"])
                    row.update(paragraph=found["id"],section=found["section"],shared=len(found["overlap"]))
                rows.append(row)
    return dict(total=len(rows), linked=sum(bool(r["paragraph"]) for r in rows), rows=rows)


def demo(url):
    client = build_opener(ProxyHandler({}))
    with closing(connect()) as db:
        history, memory, rows = [], [], []
        for q, gold in [
            ("平血有什么表现？", []),("确认病名：贫血",["ref-8/症状"]),
            ("换成哮喘呢？",["ref-4/症状"]),("那怎么预防？",["ref-4/预防"]),
            ("改问流感有哪些症状？",["ref-3/症状"]),("星沙有什么表现？",[]),
            ("确认病名：贫血",[]),("在家测血压怎么坐？",["posture"])]:
            data = dict(question=q, history=history, history_ids=memory, collection="auto")
            request = Request(url.rstrip("/")+"/api/ask",json.dumps(data).encode(),
                              headers={"Content-Type":"application/json"})
            with client.open(request,timeout=180) as response:
                turn = json.load(response)
            assert turn["ids"] == gold, (q,turn["action"],turn["ids"])
            if not history:
                assert any(c["topic"]=="贫血" for c in turn["trace"]["name_check"]["candidates"])
            original = []
            for card in turn["sources"]:
                ref = card.get("original")
                if card["id"].endswith("/症状"):
                    assert ref
                if ref:
                    body, origin = db.execute("SELECT p.body,s.url FROM paragraph p JOIN source s "
                                              "ON p.article=s.id WHERE p.id=?", (ref["id"],)).fetchone()
                    assert body == ref["text"] and unquote(origin) == unquote(card["url"])
                    original.append(ref["id"])
            rows.append(dict(question=q,action=turn["action"],sources=turn["ids"],paragraphs=original))
            history.append(q)
            memory.append(turn["ids"])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--regression",action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    for file, data in [("vocabulary",vocabulary()),("sources",references())]:
        write_json(OUT/(file+".json"),data)
        print(file,{k:v for k,v in data.items() if k!="rows"},flush=True)
    write_json(OUT/"demo.json",demo(args.url))
    if args.regression:
        from verify_v5 import verify
        verify(args.url,OUT/"regression")
