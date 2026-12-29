"""Fill the experiment report from stored measured receipts."""
from __future__ import annotations

import json

from medical_rag.io import resolve_path


def load(path):
    return json.loads(resolve_path(path).read_text(encoding="utf-8"))


def pct(value):
    return f"{100 * value:.2f}%"


def main() -> None:
    template = resolve_path("reports/report_template.md").read_text(encoding="utf-8")
    retrieval_rows = []
    for name, folder in [("LSA 密集检索基线", "retrieval_lsa"), ("BGE ONNX 密集检索", "retrieval_bge_dense"), ("BGE 开发集选参", "retrieval_bge_tuned")]:
        m = load(f"artifacts/{folder}/metrics.json")
        low, high = m["accuracy_at_1_wilson_95ci"]
        retrieval_rows.append(f"| {name} | {pct(m['accuracy_at_1'])} | {m['mrr']:.4f} | {pct(m['hit_at_5'])} | {pct(m['recall_at_5'])} | {pct(low)}–{pct(high)} |")
    qa_rows = []
    for name, folder in [("自由生成基线", "qa_baseline"), ("来源选择 v1", "qa_optimized"), ("来源选择 v2", "qa_source_v2"), ("来源选择 v3（最终）", "qa_source_v3")]:
        m = load(f"artifacts/{folder}/metrics.json")
        qa_rows.append(f"| {name} | {pct(m['accuracy'])} | {pct(m['answerable_key_fact_accuracy'])} | {pct(m['refusal_accuracy'])} | {m['citation_f1_answerable']:.4f} | {pct(m['answer_coverage'])} | {m['mean_latency_seconds']:.2f} |")
    d = load("artifacts/data_manifest.json")
    lc = load("artifacts/long_context.json")
    replacements = {"{{RETRIEVAL_ROWS}}": "\n".join(retrieval_rows), "{{QA_ROWS}}": "\n".join(qa_rows), "{{TRAIN_QA}}": f"{d['clean_train_qa_pairs']:,}", "{{DOCS}}": f"{d['document_count']:,}", "{{CHUNKS}}": f"{d['chunk_count']:,}", "{{LONG_INPUT}}": f"{lc['observed_usage_prompt_tokens']:,}", "{{LONG_SECONDS}}": f"{lc['seconds']:.2f}", "{{LONG_STATUS}}": lc["verification_status"]}
    for key, value in replacements.items():
        template = template.replace(key, value)
    if "{{" in template:
        raise ValueError("Unresolved report placeholder")
    output = resolve_path("SX2616034-兰振东-01-NLP.md")
    output.write_text(template, encoding="utf-8", newline="\n")
    print(output)


if __name__ == "__main__":
    main()
