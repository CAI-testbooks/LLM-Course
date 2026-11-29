from __future__ import annotations

import argparse
import json

from medical_rag.config import load_config
from medical_rag.io import (
    digest,
    read_jsonl,
    resolve_path,
    sha256_file,
    utc_now,
    write_json,
    write_jsonl,
)
from medical_rag.metrics import (
    aggregate_claim_annotations,
    aggregate_qa,
    citation_metrics,
    slot_accuracy,
)
from medical_rag.pipeline import RagEngine


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate WHO knowledge questions, citations, refusal and optional claim audit."
    )
    parser.add_argument("--config", default="configs/local_llm.json")
    parser.add_argument("--benchmark", default="benchmarks/knowledge.jsonl")
    parser.add_argument("--output", default="artifacts/qa_optimized")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--claim-annotations")
    args = parser.parse_args()
    config = load_config(args.config)
    engine = RagEngine(config)
    items = list(read_jsonl(args.benchmark))
    if args.limit:
        items = items[: args.limit]
    rows, predictions = [], []
    try:
        for i, item in enumerate(items, 1):
            result = engine.ask(
                item["question"], item.get("history", []), item.get("background", "")
            )
            answerable = item["answerable"]
            correct = (
                (
                    not result["abstained"]
                    and slot_accuracy(result["answer"], item.get("required_slots", []))
                )
                if answerable
                else result["abstained"]
            )
            citations = citation_metrics(result["citations"], item.get("gold_citation_groups", []))
            row = {
                "id": item["id"],
                "answerable": answerable,
                "correct": bool(correct),
                "abstained": result["abstained"],
                "seconds": result["seconds"],
                "reason": result["reason"],
                **citations,
                "answer_sha256": digest(result["answer"]),
                "type": item.get("type", "knowledge"),
            }
            rows.append(row)
            predictions.append(
                {"id": item["id"], "benchmark": item, "result": result, "scores": row}
            )
            print(
                f"{i}/{len(items)} {item['id']}: correct={correct}, abstained={result['abstained']}",
                flush=True,
            )
        metrics = aggregate_qa(rows)
        metrics.update(
            {
                "executed_at": utc_now(),
                "config": config.model_dump(),
                "benchmark_sha256": sha256_file(resolve_path(args.benchmark)),
                "chunks_sha256": engine.store.metadata["chunks_sha256"],
                "embedding_state": engine.store.metadata["embedding_state"],
                "task": "Author-constructed WHO knowledge and boundary functional suite; not an independent clinical benchmark",
            }
        )
        if args.claim_annotations:
            annotations = list(read_jsonl(args.claim_annotations))
            known = {row["id"]: row for row in rows}
            for annotation in annotations:
                if (
                    annotation["id"] not in known
                    or annotation["answer_sha256"] != known[annotation["id"]]["answer_sha256"]
                ):
                    raise ValueError("Claim annotations do not match current answer bytes")
            metrics["source_bound_claim_audit"] = aggregate_claim_annotations(annotations)
        write_json(f"{args.output}/metrics.json", metrics)
        write_jsonl(f"{args.output}/scores.jsonl", rows)
        write_jsonl(f"{args.output}/predictions.jsonl", predictions)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
