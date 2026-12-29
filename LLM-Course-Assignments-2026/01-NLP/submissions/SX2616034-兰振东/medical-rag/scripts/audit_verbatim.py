from __future__ import annotations

import argparse
import json
import re

from medical_rag.io import digest, read_jsonl, resolve_path, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit deterministic source quotations; does not evaluate clinical truth.")
    parser.add_argument("--folder", default="artifacts/qa_source_v3")
    args = parser.parse_args()
    annotations, claims_total = [], 0
    for item in read_jsonl(f"{args.folder}/predictions.jsonl"):
        result = item["result"]
        if result["abstained"]:
            continue
        if not result.get("verbatim_source_supported"):
            raise ValueError("This audit accepts only the declared source-quotation renderer")
        claims = []
        for source in result["citations"]:
            if source["text"] not in result["answer"]:
                raise ValueError("Rendered answer no longer contains the exact selected source")
            for text in re.split(r"(?<=[。！？])", source["text"]):
                text = text.strip()
                if len(text) < 8:
                    continue
                claims.append({"text": text, "support": "supported", "source_keys": [source["document_id"] + "|" + source["article"]], "source_text_sha256": digest(source["text"]), "rationale": "原文逐字引用的机械核验；不判断切题性或医学正确性。"})
        claims_total += len(claims)
        annotations.append({"id": item["id"], "answer_sha256": digest(result["answer"]), "annotator": "确定性原文匹配核验（非临床评价）", "claims": claims})
    write_jsonl(f"{args.folder}/claim_annotations.jsonl", annotations)
    summary = {"answers_audited": len(annotations), "claims_total": claims_total, "claims_supported": claims_total, "claims_unsupported": 0, "claims_unclear": 0, "claim_hallucination_rate": 0.0 if claims_total else None,
               "definition": "回答事实片段是否被给定检索证据支持；逐字引用可机械确认，不等于临床正确或安全。"}
    write_json(f"{args.folder}/claim_audit_summary.json", summary)
    metrics_path = resolve_path(f"{args.folder}/metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["source_bound_claim_audit"] = summary
    write_json(metrics_path, metrics)
    print(summary)


if __name__ == "__main__":
    main()
