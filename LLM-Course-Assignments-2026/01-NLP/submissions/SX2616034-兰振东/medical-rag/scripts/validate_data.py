from medical_rag.io import read_jsonl, resolve_path, sha256_file
import json


def main():
    train = list(read_jsonl("data/processed/train_qa.jsonl"))
    dev = list(read_jsonl("data/processed/cmedqa2_dev.jsonl"))
    test = list(read_jsonl("data/processed/cmedqa2_test.jsonl"))
    assert len(train) >= 5000
    assert not {x["question_id"] for x in train} & {x["question_id"] for x in dev + test}
    assert not {x["question_id"] for x in dev} & {x["question_id"] for x in test}
    chunks = list(read_jsonl("data/processed/chunks.jsonl"))
    documents = {x["document_id"] for x in chunks}
    keys = {x["document_id"] + "|" + x["article"] for x in chunks}
    for item in dev + test:
        assert all(f"cmed-answer-{aid}" in documents for aid in item["candidate_answer_ids"])
    for item in read_jsonl("benchmarks/knowledge.jsonl"):
        assert all(key in keys for group in item.get("gold_citation_groups", []) for key in group), item["id"]
    for index in ["lsa", "bge"]:
        path = resolve_path(f"indexes/{index}/metadata.json")
        if path.exists():
            metadata = json.loads(path.read_text(encoding="utf-8"))
            assert metadata["chunks_sha256"] == sha256_file(resolve_path("data/processed/chunks.jsonl"))
    print({"train_pairs": len(train), "dev": len(dev), "test": len(test), "chunks": len(chunks), "status": "passed"})


if __name__ == "__main__":
    main()
