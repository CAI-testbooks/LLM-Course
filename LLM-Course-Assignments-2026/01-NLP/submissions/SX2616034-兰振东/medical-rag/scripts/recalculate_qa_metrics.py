import argparse
import json

from medical_rag.io import digest, read_jsonl, resolve_path, sha256_file, write_json, write_jsonl
from medical_rag.metrics import aggregate_qa, citation_metrics, slot_accuracy


def main():
    parser = argparse.ArgumentParser(description="Rescore immutable model answers against a declared revised matching rule.")
    parser.add_argument("folder")
    parser.add_argument("--benchmark", default="benchmarks/knowledge.jsonl")
    args = parser.parse_args()
    current = {item["id"]: item for item in read_jsonl(args.benchmark)}
    predictions = list(read_jsonl(f"{args.folder}/predictions.jsonl"))
    rows = []
    for prediction in predictions:
        item = current[prediction["id"]]
        old = prediction["benchmark"]
        for key in ["question", "history", "background"]:
            if item.get(key) != old.get(key):
                raise ValueError("Cannot rescore a changed model input")
        result = prediction["result"]
        correct = (not result["abstained"] and slot_accuracy(result["answer"], item.get("required_slots", []))) if item["answerable"] else result["abstained"]
        row = {**prediction["scores"], "correct": bool(correct), **citation_metrics(result["citations"], item.get("gold_citation_groups", []))}
        if digest(result["answer"]) != row["answer_sha256"]:
            raise ValueError("Stored answer bytes changed")
        prediction.update({"scores": row, "benchmark": item})
        rows.append(row)
    path = resolve_path(f"{args.folder}/metrics.json")
    old_metrics = json.loads(path.read_text(encoding="utf-8"))
    if not (path.parent / "metrics_original_matching.json").exists():
        write_json(path.parent / "metrics_original_matching.json", old_metrics)
    metrics = {**old_metrics, **aggregate_qa(rows), "benchmark_sha256": sha256_file(resolve_path(args.benchmark)), "matching_revision": "WHO literal phrase correction; model inputs and outputs unchanged"}
    write_json(path, metrics)
    write_jsonl(f"{args.folder}/scores.jsonl", rows)
    write_jsonl(f"{args.folder}/predictions.jsonl", predictions)
    print({key: metrics[key] for key in ["accuracy", "answerable_key_fact_accuracy", "citation_f1_answerable"]})


if __name__ == "__main__":
    main()
