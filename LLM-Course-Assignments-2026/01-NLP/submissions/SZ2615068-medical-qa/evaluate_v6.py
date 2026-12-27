"""Single-process paired ablation. Real Qwen; explicit v5 branch retains its old matcher."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

from corpus import write_json
from evaluate_v5 import digest, metrics, run_case, suite
import rag

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/v6"


def scenarios():
    raw = (ROOT / "eval/v6.json").read_bytes().replace(b"\r\n", b"\n")
    cases = []
    def question(name, doc):
        return ["ask", name + "有哪些症状？", "answer", doc + "/症状"]
    for group, term, *args in json.loads(raw):
        if group == "近音":
            target, doc = args
            steps = [["ask", term + "有什么表现？", "clarify", ""],
                     ["pick", target, "answer", doc + "/症状"]]
        elif group == "正确名称":
            steps = [question(term, args[0])]
        elif group == "换题":
            doc, target, other = args
            steps = [question(term, doc), ["ask", "换成" + target + "呢？", "answer", other + "/症状"]]
        elif group == "未知主题":
            steps = [question("流感", "ref-3"), ["ask", term + "有什么表现？", "insufficient", ""]]
        elif group == "边界":
            steps = [["ask", term, args[0], ""]]
        else:
            raise ValueError(group)
        cases.append(dict(group=group, steps=steps))
    return cases, digest(raw)


def report(rows):
    m = metrics(rows)
    m.pop("top3")
    m.pop("interrupted")
    offered = [r for r in rows if r["group"] == "近音"]
    controls = [r for r in rows if r["group"] == "正确名称"]
    unknown = [r for r in rows if r["group"] == "未知主题"]
    m["target_offered"] = [sum(r["target"] in r["turns"][0]["options"] for r in offered), len(offered)]
    m["false_suggestion"] = [sum(bool(r["turns"][0]["options"]) for r in controls), len(controls)]
    m["old_source"] = [sum(bool(set(r["turns"][-1]["ids"]) & set(r["turns"][0]["ids"]))
                           for r in unknown), len(unknown)]
    cited = [t for r in rows for t in r["turns"] if t["ids"]]
    m["unsupported_turns"] = [sum(bool(set(t["ids"])-set(t["gold"])) for t in cited), len(cited)]
    return m


def build(version):
    def call(q, history, ids):
        return rag.answer(q, history, history_ids=ids, collection="auto", name_method=version)
    return call


def timing(calls, repeats):
    # Same requests in both arms. Alternate order to reduce warm-cache bias.
    result = {}
    for text in ("流型感冒有什么表现？", "平血有什么表现？", "流感有哪些症状？"):
        data = {version: [] for version in calls}
        for call in calls.values():
            call(text, [], [])
        for i in range(repeats):
            for name in list(calls)[::(1 if i % 2 == 0 else -1)]:
                start = time.perf_counter()
                reply = calls[name](text, [], [])
                data[name].append(dict(action=reply["action"], ms=round(1000*(time.perf_counter()-start), 3)))
        result[text] = {}
        for name, records in data.items():
            values = sorted(row["ms"] for row in records)
            result[text][name] = dict(p50=round(statistics.median(values),3),
                                      p95=values[math.ceil(.95*len(values))-1], records=records)
    return result


def main(repeats):
    from disease.bridge import library
    from literature import counts
    OUT.mkdir(exist_ok=True, parents=True)
    calls = {key: build(key) for key in ("phonetic", "guarded")}
    info = dict(index=library().info, corpus=counts(), model=rag.MODEL)
    assert calls["guarded"]("流感有哪些症状？", [], [])["trace"]["prompt_tokens"] > 0
    cases, signature = scenarios()
    for name, call in calls.items():
        rows = [run_case(call, case) for case in cases]
        scores = report(rows)
        print(name, scores, flush=True)
        print("Failed", [(r["turns"][0]["q"],r["turns"][-1]["action"],r["turns"][-1]["ids"])
                         for r in rows if not r["correct"]], flush=True)
        write_json(OUT / (name + ".json"), dict(**info, strategy=name, cases_sha256=signature,
                   metrics=scores, rows=rows))
    for split in ("dev", "heldout"):
        cases, signature = suite(split)
        rows = [run_case(calls["guarded"], case) for case in cases]
        scores = metrics(rows)
        print(split, scores, flush=True)
        write_json(OUT / ("v5-" + split + ".json"), dict(**info, cases_sha256=signature,
                   metrics=scores, rows=rows))
    write_json(OUT/"time.json", timing(calls, repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    main(parser.parse_args().repeats)
