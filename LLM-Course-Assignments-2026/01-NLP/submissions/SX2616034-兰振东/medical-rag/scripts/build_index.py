import argparse
import json

from medical_rag.config import load_config
from medical_rag.index import build_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/optimized.json")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    print(
        json.dumps(
            build_index(args.chunks, config.index_path, config.embedding, args.force),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
