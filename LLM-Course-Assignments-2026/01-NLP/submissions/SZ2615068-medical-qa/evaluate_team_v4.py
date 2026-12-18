"""Compare v3, the contributor's change, and the integrated application on identical indexes.

Run from the independent project using python evaluate_team_v4.py. Each snapshot
runs in a fresh interpreter, with the caller's model endpoint and no gold history.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
SNAPSHOTS = {
    "v3": "7ce022cda8fddc46eec66c0deb5e2803a219904e",
    "peer": "47dad19b273d6bb8441cb91a78dfec443d320865",
}
INDEXES = ["medical.sqlite", "questions.sqlite", "references.sqlite",
           "semantic/knowledge.sqlite", "semantic/tokenizer.json", "semantic/bge-small-zh.onnx"]


def read(name):
    return json.loads((ROOT / "eval" / name).read_text("utf8"))


def cases():
    for group, start, q, action, gold in read("v4_followups.json"):
        yield ["顺序专项", group, [start, q] if start else [q], action, gold]
    for group, questions, action, gold in read("v4_dialogues.json"):
        yield ["整合专项", group, questions, action, gold]


def run(root, output):
    sys.path.insert(0, str(root))
    import rag
    from literature import counts
    from disease.bridge import library
    from evaluate_v4 import score
    assert Path(rag.__file__).resolve().parent == root
    lib = library()
    corpus = counts()
    if not (corpus["questions"] > 1000000 and corpus["articles"] == 138 and int(lib.info["topics"]) == 8799):
        raise RuntimeError("请按 README 准备完整问答、文献与疾病索引。")
    items = list(cases())
    rows = []
    for suite, group, prompts, action, gold in items:
        history, memory, steps = [], [], []
        for q in prompts:
            r = rag.answer(q, history, history_ids=memory, collection="auto", strategy="hybrid")
            assert r["ids"] == [s["id"] for s in r.get("sources", [])]
            assert (r["action"] == "answer") == bool(r["ids"])
            for s in r.get("sources", []):
                if s.get("disease"):
                    d = lib.evidence(s["segment"])
                    assert (s["id"], s["answer"], s["url"]) == (d["doc"]+"/"+d["kind"], d["text"], d["url"])
            steps.append([r["action"], r["ids"]])
            history.append(q)
            memory.append(r["ids"])
        trace = r.get("trace", {})
        partial = bool(trace.get("partial"))
        correct = (r["action"], r["ids"], partial) == (action, gold, False)
        rows.append(dict(suite=suite, group=group, questions=prompts, expected=action, gold=gold,
                         prior=steps[:-1], action=r["action"], ids=r["ids"], partial=partial,
                         correct=correct, references=trace.get("references", []),
                         resumed=trace.get("resumed"), tokens=trace.get("prompt_tokens", 0)))
    metrics = {s: score([r for r in rows if r["suite"] == s]) for s in ("顺序专项", "整合专项")}
    digest = hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()
    result = dict(model=rag.MODEL, library=corpus, disease=lib.info, cases=digest, metrics=metrics, rows=rows)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print(output.name, metrics, flush=True)
    for i, row in enumerate(rows[32:], 1):
        if not row["correct"]:
            print("未通过", i, row["action"], row["ids"], row["questions"][-1])


def replay(name):
    output = ROOT / "results" / ("team-v4-" + name + ".json")
    def invoke(root):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--run", str(root),
                        "--output", str(output)], check=True, cwd=ROOT)
    if name == "team":
        invoke(ROOT)
        return
    rev = SNAPSHOTS[name]
    # Only export tracked code and data descriptions from the specified commit.
    archive = subprocess.check_output(["git", "archive", "--format=zip", rev, "--",
                                       "*.py", "evidence.js", "service_corpus.json",
                                       "disease/authority.json"], cwd=ROOT)
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as folder:
        root = Path(folder).resolve()
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            z.extractall(root)
        # This is a code comparison. All three interpreters use the same
        # current source snapshot, including its platform-specific line endings.
        shutil.copyfile(ROOT / "disease/authority.json", root / "disease/authority.json")
        for f in INDEXES:
            src, dst = ROOT / ".cache" / f, root / ".cache" / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Share read-only assets. Keep a private copy for the legacy SQLite reader.
            if f != "medical.sqlite":
                try:
                    os.link(src, dst)
                    continue
                except OSError:
                    pass
            shutil.copyfile(src, dst)
        invoke(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["v3", "peer", "team", "all"], default="all")
    parser.add_argument("--run", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run:
        run(args.run.resolve(), args.output)
    else:
        for key in (["v3", "peer", "team"] if args.version == "all" else [args.version]):
            replay(key)
