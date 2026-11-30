import argparse
import json

from medical_rag.data import run_prepare


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-pairs", type=int, default=6000)
    parser.add_argument("--dev-size", type=int, default=64)
    parser.add_argument("--test-size", type=int, default=128)
    parser.add_argument("--chunk-chars", type=int, default=420)
    parser.add_argument("--overlap", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(
        json.dumps(
            run_prepare(
                args.train_pairs,
                args.dev_size,
                args.test_size,
                args.chunk_chars,
                args.overlap,
                args.seed,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
