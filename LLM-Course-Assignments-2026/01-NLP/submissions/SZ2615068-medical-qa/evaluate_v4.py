"""Replay real conversations, with the model and indexes of the specified checkout."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval/v4_followups.json"


def score(rows):
    answered = [r for r in rows if r["action"] == "answer"]
    f1 = [2 * len(set(r["ids"]) & set(r["gold"])) / (len(r["ids"]) + len(r["gold"]))
          for r in rows if r["gold"]]
    return dict(n=len(rows), correct=sum(r["correct"] for r in rows),
                answerable=len(f1), answered=len(answered),
                citation_f1=round(statistics.mean(f1), 4) if f1 else None,
                unexpected_citations=sum(bool(set(r["ids"]) - set(r["gold"])) for r in answered),
                partial=sum(r["partial"] for r in rows))


def replay(project, output):
    # Import only one version per process. Both runs read the same question file.
    sys.path.insert(0, str(project.resolve(strict=True)))
    import rag
    from disease.bridge import library
    from literature import counts

    if Path(rag.__file__).resolve().parent != project.resolve():
        raise RuntimeError("无法加载指定目录的 rag.py")
    lib = library()

    def ask(q, history=(), memory=()):
        r = rag.answer(q, history, collection="auto", history_ids=memory, strategy="hybrid")
        sources = r.get("sources", [])
        assert r["ids"] == [s["id"] for s in sources]
        assert (r["action"] == "answer") == bool(sources)
        for s in sources:
            if s.get("disease"):
                doc = lib.evidence(s["segment"])
                assert (s["id"], s["answer"], s["url"]) == (
                    doc["doc"] + "/" + doc["kind"], doc["text"], doc["url"])
        return r

    rows = []
    for group, start, query, action, gold in json.loads(CASES.read_text(encoding="utf8")):
        first = ask(start) if start else None
        r = ask(query, [start], [first["ids"]]) if first else ask(query)
        trace = r.get("trace", {})
        partial = bool(trace.get("partial"))
        correct = (r["action"], r["ids"], partial) == (action, gold, False)
        rows.append(dict(group=group, start=start, prior_ids=first["ids"] if first else [],
                         query=query, expected=action, gold=gold, action=r["action"], ids=r["ids"],
                         partial=partial, correct=correct, references=trace.get("references", []),
                         tokens=trace.get("prompt_tokens", 0)))
        print(len(rows), query, r["action"], r["ids"], correct, flush=True)

    groups = {g: score([r for r in rows if r["group"] == g])
              for g in dict.fromkeys(r["group"] for r in rows)}
    result = dict(model=rag.MODEL, corpus=counts(), disease=lib.info,
                  cases_sha256=hashlib.sha256(CASES.read_text(encoding="utf8").encode()).hexdigest(),
                  metrics=score(rows), groups=groups, rows=rows)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(result["metrics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results/v4-current.json")
    args = parser.parse_args()
    replay(args.project, args.output)
