"""Compare archived v4 and two v5 matchers with a real model, fixed questions and index."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "v5"
V4 = "d4f7f26eeb2999bca80e6b819b1b05689a54f8bf"
VERSIONS = ("v4", "char", "phonetic")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def suite(name):
    raw = (ROOT / "eval" / f"v5_{name}.json").read_bytes().replace(b"\r\n", b"\n")
    return json.loads(raw), digest(raw)


def run_case(answer, case):
    history, ids, offered, turns = [], [], [], []
    for op, value, action, source in case["steps"]:
        if op == "reset":
            history, ids, offered = [], [], []
            continue
        if op == "pick" and value not in offered:
            # Never supply the intended disease when the system failed to find it.
            break
        question = ("确认病名：" if op == "pick" else "") + value
        start = time.perf_counter()
        reply = answer(question, history, ids)
        elapsed = round(1000 * (time.perf_counter()-start), 2)
        trace = reply.get("trace", {})
        offered = [c["topic"] for c in trace.get("name_check", {}).get("candidates", [])]
        assert reply["ids"] == [s["id"] for s in reply.get("sources", [])]
        assert len(offered) <= 3 and len(set(offered)) == len(offered)
        if offered:
            assert reply["action"] == "clarify" and not reply["ids"]
        expect = [source] if source else []
        ok = (reply["action"] == action and reply["ids"] == expect and not trace.get("partial"))
        turns.append(dict(q=question, expected=action, gold=expect, action=reply["action"],
                          ids=reply["ids"], options=offered, correct=bool(ok), ms=elapsed))
        history.append(question)
        ids.append(reply["ids"])
    planned = [s for s in case["steps"] if s[0] != "reset"]
    complete = len(turns) == len(planned)
    final_gold = planned[-1][-1]
    return dict(group=case["group"], turns=turns, complete=complete,
                target=next((step[1] for step in planned if step[0] == "pick"), ""),
                final_gold=final_gold, final_correct=complete and turns[-1]["correct"],
                correct=complete and all(t["correct"] for t in turns))


def metrics(rows):
    group_scores = {}
    for key in dict.fromkeys(r["group"] for r in rows):
        items = [r for r in rows if r["group"] == key]
        group_scores[key] = [sum(r["correct"] for r in items), len(items)]
    typo = [r for r in rows if r["group"] == "病名纠错"]
    exact = [r for r in rows if r["group"] == "正确输入"]
    clarify = [t for r in rows for t in r["turns"] if t["expected"] == "clarify"]
    durations = sorted(t["ms"] for r in rows for t in r["turns"])
    f1 = []
    for r in rows:
        if r["final_gold"]:
            got = r["turns"][-1]["ids"] if r["complete"] else []
            f1.append(2 * int(r["final_gold"] in got) / (1 + len(got)))
    return dict(groups=group_scores, passed=sum(r["correct"] for r in rows), n=len(rows),
                final_passed=sum(r["final_correct"] for r in rows),
                top3=[sum(r["target"] in r["turns"][0]["options"] for r in typo), len(typo)],
                interrupted=[sum(r["turns"][0]["action"]=="clarify" for r in exact), len(exact)],
                premature=[sum(bool(t["ids"]) for t in clarify), len(clarify)],
                citation_f1=round(statistics.mean(f1),4), answerable=len(f1),
                requests=len(durations), median_ms=round(statistics.median(durations),2),
                p95_ms=durations[math.ceil(.95*len(durations))-1])


def run(root, version, split):
    sys.path.insert(0, str(root))
    import rag
    from disease.bridge import library
    from literature import counts
    assert Path(rag.__file__).resolve().parent == root
    index = library()
    assert int(index.info["topics"]) == 8799 and counts()["questions"] > 1000000
    options = {} if version=="v4" else {"name_method":version}

    def answer(question, history, ids):
        return rag.answer(question, history, history_ids=ids, collection="auto", **options)

    cases, signature = suite(split)
    # Common unscored warm-up. Require an actual model decision.
    warm = answer("流感有哪些症状？", [], [])
    assert warm["trace"]["prompt_tokens"] > 0
    rows = [run_case(answer, case) for case in cases]
    scores = metrics(rows)
    if version == "v4":
        scores["top3"] = None
    payload = dict(version=version, split=split, baseline=V4, cases_sha256=signature,
                   index=index.info, library=counts(), model=rag.MODEL, metrics=scores, rows=rows)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{split}-{version}.json").write_text(json.dumps(payload, ensure_ascii=False,
                                                            indent=2)+"\n", encoding="utf8")
    print(split,version,scores,flush=True)
    for i, r in enumerate(rows, 1):
        if not r["correct"]:
            print("未通过",i,r["turns"][0]["q"],r["turns"][-1]["action"],r["turns"][-1]["ids"])


def replay(version, split):
    def execute(root):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--version", version,
                        "--split", split, "--root", str(root)], check=True, cwd=ROOT)

    if version != "v4":
        execute(ROOT)
        return
    from evaluate_team_v4 import INDEXES
    data = subprocess.check_output(["git","archive","--format=zip",V4,"--","*.py","evidence.js",
                                    "service_corpus.json","disease/authority.json"], cwd=ROOT)
    with tempfile.TemporaryDirectory(dir=ROOT/".cache") as directory:
        root = Path(directory).resolve()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(root)
        source = ROOT / "disease/authority.json"
        dest = root / "disease/authority.json"
        if json.loads(source.read_bytes()) != json.loads(dest.read_bytes()):
            raise ValueError("两版资料不一致，不应共用索引")
        shutil.copyfile(source,dest)
        for name in INDEXES:
            src, dest = ROOT/".cache"/name, root/".cache"/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name != "medical.sqlite":
                try:
                    os.link(src, dest)
                    continue
                except OSError:
                    pass
            shutil.copyfile(src,dest)
        execute(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=(*VERSIONS,"all"), default="all")
    parser.add_argument("--split", choices=("dev","heldout"), default="dev")
    parser.add_argument("--root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.root:
        run(args.root, args.version, args.split)
    else:
        for item in VERSIONS if args.version == "all" else [args.version]:
            replay(item, args.split)
