import argparse
import re

from medical_rag.io import digest, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare source-bound claim annotations; never assign support automatically."
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", default="work/claim_audit_packet.jsonl")
    args = parser.parse_args()
    rows = []
    for row in read_jsonl(args.predictions):
        result = row["result"]
        if result["abstained"]:
            continue
        claims = [
            part.strip()
            for part in re.split(r"(?<=[。！？])", result["answer"])
            if len(part.strip()) > 5
        ]
        rows.append(
            {
                "id": row["id"],
                "answer_sha256": digest(result["answer"]),
                "annotator": "UNASSIGNED",
                "claims": [
                    {"text": claim, "support": "unreviewed", "source_keys": [], "rationale": ""}
                    for claim in claims
                ],
                "source_evidence": result["citations"],
            }
        )
    print(
        "Prepared",
        write_jsonl(args.output, rows),
        "answers. Label claims supported / unsupported / unclear and record the actual annotator.",
    )


if __name__ == "__main__":
    main()
