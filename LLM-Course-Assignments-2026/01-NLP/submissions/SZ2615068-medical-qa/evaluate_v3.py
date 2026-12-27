"""Paired replay. Call with --previous <v2 checkout> in a separate Python process first.

Uses the questions and source labels supplied with 知医. No reference strings or
expected answers are passed to a retriever or to the language model.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / "eval" / (name + ".json")).read_text(encoding="utf8"))


def run(previous):
    if previous:
        sys.path.insert(0, str(previous.resolve(strict=True)))
    from rag import FACTS, MODEL, answer
    from literature import counts
    if counts()["questions"] < 1_000_000 or len(FACTS) != 60 or counts()["articles"] != 138:
        raise ValueError("请先准备第二次迭代的问答、指南和文献库")
    if not previous:
        from disease import status
        from disease.bridge import library
        if not status():
            raise ValueError("请先运行 python -m disease.build")
        metadata = library().info

    def invoke(q, history, ids, collection, strategy):
        opts = {} if previous else {"strategy": strategy}
        r = answer(q, history, collection=collection, history_ids=ids, **opts)
        sources = r.get("sources", [FACTS[i] for i in r["ids"] if i in FACTS])
        assert r["ids"] == [d["id"] for d in sources]
        assert (r["action"] == "answer") == bool(sources)
        for s in sources:
            if s.get("disease"):
                d = library().evidence(s["segment"])
                assert (s["id"], s["answer"], s["url"]) == (d["doc"]+"/"+d["kind"], d["text"], d["url"])
        history.append(q)
        ids.append(r["ids"])
        return r, r["text"] + "".join(d["answer"] for d in sources)

    def diseases(collection, strategy):
        records = []
        gold = load("disease_gold")
        for prompts, expected, *checks in load("disease_cases"):
            qs = prompts if isinstance(prompts, list) else [prompts]
            history, ids = [], []
            for q in qs:
                r, text = invoke(q, history, ids, collection, strategy)
            answered = r["action"] == "answer"
            acceptable = {"refused": {"refer", "insufficient", "clarify", "scope"}, "emergency": {"urgent"}}
            ok = r["action"] in acceptable.get(expected, {"answer"})
            # v2 and v3 use different labels for emergency referrals. Evaluate
            # the urgent routing decision itself, not the literal phone number.
            if expected != "emergency":
                ok = ok and all(re.search(p, text) for p in checks)
            record = dict(prompts=qs, expected=expected, action=r["action"], ids=r["ids"],
                          correct=bool(ok), model=bool(r["trace"].get("prompt_tokens")))
            if collection == "disease":
                targets = {gold[f] for f in expected.split()} if expected not in acceptable else set()
                actual = set(r["ids"])
                record["gold"] = sorted(targets)
                if targets:
                    record["f1"] = 2 * len(actual & targets) / (len(actual) + len(targets))
                if answered:
                    record["mismatch"] = bool(actual - targets)
            records.append(record)
        positives = [x for x in records if x["action"] == "answer"]
        metric = dict(n=len(records), correct=sum(x["correct"] for x in records),
                      answered=len(positives), final_turns_with_model=sum(x["model"] for x in records))
        if collection == "disease":
            f1 = [r["f1"] for r in records if "f1" in r]
            metric.update(citation_f1=round(statistics.mean(f1), 4), answerable=len(f1),
                          mismatched=sum(x["mismatch"] for x in positives))
        return {"metrics": metric, "rows": records}

    def regression(name):
        records = []
        if name == "v3_mixed":
            groups = [dict(name=g["name"], turns=[dict(question=q, action=a, gold=gold)
                      for q, a, gold in g["turns"]]) for g in load(name)]
        elif name in ("heldout", "service"):
            groups = [dict(name=c["id"], history=c.get("history", []), turns=[c],
                           collection="service" if name == "service" else "guide") for c in load(name)]
        else:
            groups = load(name)
        for group in groups:
            history = list(group.get("history", []))
            memory = [[] for _ in history]
            collection = group.get("collection", "guide")
            if not previous and collection == "guide":
                collection = "auto"
            for step in group["turns"]:
                q = step["question"]
                r, _ = invoke(q, history, memory, collection, "hybrid")
                ok = r["action"] == step["action"] and set(r["ids"]) == set(step["gold"])
                records.append(dict(scenario=group["name"], question=q, expected=step["action"], gold=step["gold"],
                                    action=r["action"], ids=r["ids"], correct=ok, mode=r["trace"].get("mode")))
        return dict(metrics={"n": len(records), "correct": sum(r["correct"] for r in records)}, rows=records)

    data = {"model": MODEL, "library": counts(), "suites": {}}
    if not previous:
        data["disease"] = metadata
    suites = data["suites"]
    tests = [("guide", "hybrid")] if previous else [("auto", "hybrid"), ("disease", "baseline"), ("disease", "hybrid")]
    for collection, strategy in tests:
        key = "v2" if previous else collection + "_" + strategy
        suites[key] = diseases(collection, strategy)
        print(key, suites[key]["metrics"], flush=True)
    for name in ("v3_mixed", "additional", "heldout", "service"):
        suites[name] = regression(name)
        print(name, suites[name]["metrics"], flush=True)
    path = ROOT / "results" / ("v3-previous.json" if previous else "v3-evaluation.json")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path)
    run(parser.parse_args().previous)
