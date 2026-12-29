"""Attach a complete, hash-checked audit to saved evaluation metrics without inference."""
from __future__ import annotations

import argparse
import json

from medical_rag.io import digest, read_jsonl, resolve_path, write_json
from medical_rag.metrics import aggregate_claim_annotations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True)
    args = parser.parse_args()
    folder = resolve_path(args.folder)
    predictions = {row["id"]: row for row in read_jsonl(folder / "predictions.jsonl")}
    annotations = list(read_jsonl(folder / "claim_annotations.jsonl"))
    answered = {key for key, row in predictions.items() if not row["result"]["abstained"]}
    if {row["id"] for row in annotations} != answered or len(annotations) != len(answered):
        raise ValueError("Audit must cover every displayed non-abstained answer exactly once")
    for row in annotations:
        result = predictions[row["id"]]["result"]
        if row["answer_sha256"] != digest(result["answer"]):
            raise ValueError("Audit belongs to different answer bytes")
        keys = {hit["document_id"] + "|" + hit["article"] for hit in result["retrieved"]}
        for claim in row["claims"]:
            if claim["support"] not in {"supported", "unsupported", "unclear"}:
                raise ValueError("An unreviewed claim cannot be included")
            if not set(claim["source_keys"]).issubset(keys):
                raise ValueError("Audit refers to evidence absent from that answer's retrieval")
    summary = json.loads((folder / "claim_audit_summary.json").read_text(encoding="utf-8"))
    summary.update(aggregate_claim_annotations(annotations))
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    metrics.update({
        "source_bound_claim_audit": summary,
        "claim_hallucination_rate": summary["claim_hallucination_rate"],
        "hallucination_measurement_status": "Complete source-bound audit; see annotation provenance and claim units. Not clinical truth.",
    })
    write_json(folder / "metrics.json", metrics)
    write_json(folder / "claim_audit_summary.json", summary)
    print({key: summary[key] for key in ["claims_total", "claims_scored", "claim_hallucination_rate"]})


if __name__ == "__main__":
    main()
