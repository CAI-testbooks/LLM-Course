"""Replay conversations against this release or a separate checkout of the previous project."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / "eval" / name).read_text(encoding="utf-8"))


def metrics(rows):
    answered = [row for row in rows if row["predicted"]]
    hits = sum(len(set(r["predicted"]) & set(r["gold"])) for r in rows)
    predicted = sum(len(r["predicted"]) for r in rows)
    gold = sum(len(r["gold"]) for r in rows)
    followups = [r for r in rows if r["followup"]]
    return {
        "n": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "followups": len(followups),
        "followups_correct": sum(r["correct"] for r in followups),
        "citation_f1": round(2 * hits / (predicted + gold), 4) if predicted + gold else None,
        "unsupported": predicted - hits,
        "assertions": predicted,
        "unanswerable_with_citation": sum(not r["gold"] for r in answered),
        "average_answer_chars": round(sum(r["chars"] for r in answered) / len(answered), 1) if answered else 0,
    }


def replay(answer, facts, conversations, use_memory):
    records = []
    for scenario in conversations:
        history = list(scenario.get("history", []))
        prior_ids = [[] for _ in history]
        for index, turn in enumerate(scenario["turns"], 1):
            extra = {"history_ids": prior_ids} if use_memory else {}
            result = answer(turn["question"], history, collection=scenario["collection"], **extra)
            ids = result["ids"]
            sources = result.get("sources", [facts[i] for i in ids if i in facts])
            assert [r["id"] for r in sources] == ids
            correct = result["action"] == turn["action"] and set(ids) == set(turn["gold"])
            records.append(dict(
                scenario=scenario["name"], turn=index, followup=bool(history),
                expected=turn["action"], action=result["action"], gold=turn["gold"],
                predicted=ids, correct=correct, trace=result["trace"],
                chars=sum(len(r["answer"]) + len(r.get("detail", "")) for r in sources),
            ))
            history.append(turn["question"])
            prior_ids.append(ids)
    return {"metrics": metrics(records), "turns": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, help="Previous project root with its own index")
    options = parser.parse_args()
    if options.previous:
        sys.path.insert(0, str(options.previous.resolve(strict=True)))
    from rag import FACTS, answer
    from corpus import DATABASE
    import sqlite3
    from contextlib import closing

    expected = (6000, 10) if options.previous else (30000, len(FACTS))
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        counts = dict(db.execute("SELECT kind, count(*) FROM doc GROUP BY kind"))
    if (counts["qa"], counts["guide"]) != expected or len(FACTS) != counts["guide"]:
        raise RuntimeError(f"Expected QA and evidence counts {expected}, got {counts}")
    suites = {suite: read(f"{suite}.json") for suite in ("conversations", "transfer", "additional")}
    for suite, collection in [("heldout", "guide"), ("service", "service")]:
        suites[suite] = [
            dict(name=t["id"], history=t.get("history", []), collection=collection, turns=[t])
            for t in read(suite + ".json")
        ]
    if not options.previous:
        # Interface sanity check. These prompts appear verbatim in the catalog.
        suites["suggestions"] = [
            dict(name=key, collection="guide",
                 turns=[dict(question=row["ask"], action="answer", gold=[key])])
            for key, row in FACTS.items()
        ]
    results = {"index": counts}
    if not options.previous:
        from literature import counts as library_counts
        results["library"] = library_counts()
        if not results["library"]["questions"] or not results["library"]["passages"]:
            raise RuntimeError("Run python qa_library.py and python build_references.py first")
    for name, cases in suites.items():
        results[name] = replay(answer, FACTS, cases, use_memory=not options.previous)
        print(name, results[name]["metrics"], flush=True)
    output = "iteration-before.json" if options.previous else "iteration-final.json"
    (ROOT / "results" / output).write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
