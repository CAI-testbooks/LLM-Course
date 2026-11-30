import argparse

from medical_rag.benchmark import CandidateBenchmark
from medical_rag.config import RetrievalConfig, load_config
from medical_rag.index import VectorStore
from medical_rag.io import read_jsonl, resolve_path, sha256_file, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Choose retrieval settings using ONLY the official development subset."
    )
    parser.add_argument("--config", default="configs/neural.json")
    parser.add_argument("--output-config", default="configs/tuned.json")
    args = parser.parse_args()
    base = load_config(args.config)
    items = list(read_jsonl("data/processed/cmedqa2_dev.jsonl"))
    store = VectorStore(base.index_path)
    runner = CandidateBenchmark(store)
    trials, best = [], None
    try:
        for weight in [0.0, 0.5, 1.0, 2.0, 4.0]:
            for rrf_k in [10, 30, 60]:
                trial = RetrievalConfig.model_validate(
                    {**base.retrieval.model_dump(), "bm25_weight": weight, "rrf_k": rrf_k}
                )
                metrics, _ = runner.evaluate(items, trial)
                row = {
                    "bm25_weight": weight,
                    "rrf_k": rrf_k,
                    "accuracy_at_1": metrics["accuracy_at_1"],
                    "mrr": metrics["mrr"],
                }
                trials.append(row)
                if best is None or (row["accuracy_at_1"], row["mrr"]) > (
                    best["accuracy_at_1"],
                    best["mrr"],
                ):
                    best = row
                print(row, flush=True)
        optimized = base.model_dump()
        optimized["name"] = "v2-bge-dev-tuned"
        optimized["retrieval"].update({"bm25_weight": best["bm25_weight"], "rrf_k": best["rrf_k"]})
        write_json(args.output_config, optimized)
        write_json(
            "artifacts/dev_tuning.json",
            {
                "executed_at": utc_now(),
                "split": "dev",
                "test_used_for_selection": False,
                "dev_sha256": sha256_file(resolve_path("data/processed/cmedqa2_dev.jsonl")),
                "best": best,
                "trials": trials,
            },
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()
