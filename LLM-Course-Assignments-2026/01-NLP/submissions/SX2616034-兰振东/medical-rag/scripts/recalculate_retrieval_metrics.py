import argparse
import json

from medical_rag.io import read_jsonl, resolve_path, write_json, write_jsonl
from medical_rag.metrics import wilson_interval


def main():
    parser = argparse.ArgumentParser(
        description="Compute Hit@K and multi-answer Recall@K from saved ranked predictions."
    )
    parser.add_argument("folder")
    args = parser.parse_args()
    rows = list(read_jsonl(f"{args.folder}/predictions.jsonl"))
    for row in rows:
        gold = set(row["gold_document_ids"])
        for k in [1, 3, 5, 10, 20]:
            found = gold & set(row["top_documents"][:k])
            row[f"hit_at_{k}"] = float(bool(found))
            row[f"recall_at_{k}"] = len(found) / len(gold)
    metrics = json.loads(resolve_path(f"{args.folder}/metrics.json").read_text(encoding="utf-8"))
    for k in [1, 3, 5, 10, 20]:
        for name in ["hit_at", "recall_at"]:
            metrics[f"{name}_{k}"] = sum(row[f"{name}_{k}"] for row in rows) / len(rows)
    metrics["accuracy_at_1"] = metrics["hit_at_1"]
    metrics["accuracy_at_1_wilson_95ci"] = wilson_interval(
        sum(row["hit_at_1"] for row in rows), len(rows)
    )
    metrics["metric_definition"] = (
        "Hit@K: any relevant answer; Recall@K: fraction of all relevant answers. Accuracy@1 equals Hit@1."
    )
    write_json(f"{args.folder}/metrics.json", metrics)
    write_jsonl(f"{args.folder}/predictions.jsonl", rows)


if __name__ == "__main__":
    main()
