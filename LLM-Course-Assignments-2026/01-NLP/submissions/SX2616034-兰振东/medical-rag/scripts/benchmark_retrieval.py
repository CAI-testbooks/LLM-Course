import argparse
import json
import time

from medical_rag.benchmark import CandidateBenchmark
from medical_rag.config import load_config
from medical_rag.index import VectorStore
from medical_rag.io import read_jsonl, resolve_path, sha256_file, utc_now, write_json, write_jsonl
from medical_rag.metrics import wilson_interval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--output", default="artifacts/retrieval_baseline")
    args = parser.parse_args()
    config = load_config(args.config)
    path = f"data/processed/cmedqa2_{args.split}.jsonl"
    items = list(read_jsonl(path))
    store = VectorStore(config.index_path)
    started = time.perf_counter()
    try:
        metrics, rows = CandidateBenchmark(store).evaluate(items, config.retrieval)
        metrics.update(
            {
                "accuracy_at_1_wilson_95ci": wilson_interval(
                    sum(row["hit_at_1"] for row in rows), len(rows)
                ),
                "seconds": time.perf_counter() - started,
                "executed_at": utc_now(),
                "config": config.model_dump(),
                "benchmark_sha256": sha256_file(resolve_path(path)),
                "chunks_sha256": store.metadata["chunks_sha256"],
                "embedding_state": store.metadata["embedding_state"],
            }
        )
        write_json(f"{args.output}/metrics.json", metrics)
        write_jsonl(f"{args.output}/predictions.jsonl", rows)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    finally:
        store.close()


if __name__ == "__main__":
    main()
