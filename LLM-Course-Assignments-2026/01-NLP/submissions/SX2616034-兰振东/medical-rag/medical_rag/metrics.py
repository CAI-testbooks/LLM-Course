from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter


def citation_key(source: dict) -> str:
    return source["document_id"] + "|" + source["article"]


def citation_metrics(citations: list[dict], groups: list[list[str]]) -> dict:
    predicted = {citation_key(source) for source in citations}
    acceptable = {key for group in groups for key in group}
    correct = len(predicted & acceptable)
    precision = correct / len(predicted) if predicted else 0.0
    recall = sum(bool(predicted & set(group)) for group in groups) / len(groups) if groups else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if recall is not None and precision + recall
        else 0.0
    )
    return {"citation_precision": precision, "citation_recall": recall, "citation_f1": f1}


def slot_accuracy(answer: str, slots: list[list[str]]) -> bool:
    normalized = unicodedata.normalize("NFKC", answer.lower())

    def contains(term: str) -> bool:
        term = unicodedata.normalize("NFKC", term.lower())
        return (
            bool(re.search(r"(?<!\d)" + re.escape(term) + r"(?!\d)", normalized))
            if term.isdigit()
            else term in normalized
        )

    return all(any(contains(term) for term in alternatives) for alternatives in slots)


def wilson_interval(successes: int, count: int, z: float = 1.96) -> list[float] | None:
    if not count:
        return None
    proportion = successes / count
    denominator = 1 + z**2 / count
    center = (proportion + z**2 / (2 * count)) / denominator
    radius = (
        z * math.sqrt(proportion * (1 - proportion) / count + z**2 / (4 * count**2)) / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate_qa(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    answered = [row for row in rows if not row["abstained"]]
    successes = sum(row["correct"] for row in rows)
    return {
        "n": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "accuracy": successes / len(rows) if rows else None,
        "accuracy_wilson_95ci": wilson_interval(successes, len(rows)),
        "answerable_key_fact_accuracy": mean([float(row["correct"]) for row in answerable]),
        "refusal_accuracy": mean([float(row["abstained"]) for row in unanswerable]),
        "answer_coverage": len(answered) / len(rows) if rows else None,
        "citation_f1_answerable": mean([row["citation_f1"] for row in answerable]),
        "unsupported_by_gold_answer_rate_proxy": mean(
            [float(not row["correct"]) for row in answered]
        ),
        "claim_hallucination_rate": None,
        "hallucination_measurement_status": "requires source-bound claim annotations; proxy above is NOT semantic hallucination rate",
        "mean_latency_seconds": mean([row["seconds"] for row in rows]),
        "abstention_reasons": dict(Counter(row["reason"] for row in rows if row["abstained"])),
    }


def aggregate_claim_annotations(rows: list[dict]) -> dict:
    verdicts = [claim["support"] for row in rows for claim in row["claims"]]
    known = [value for value in verdicts if value in {"supported", "unsupported"}]
    return {
        "claims_total": len(verdicts),
        "claims_scored": len(known),
        "claims_unclear": verdicts.count("unclear"),
        "claim_hallucination_rate": verdicts.count("unsupported") / len(known) if known else None,
        "annotation_provenance": sorted({row.get("annotator", "unspecified") for row in rows}),
    }
