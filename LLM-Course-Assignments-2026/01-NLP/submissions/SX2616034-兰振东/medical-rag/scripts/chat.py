import argparse
import json

from medical_rag.config import load_config
from medical_rag.pipeline import RagEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--config", default="configs/optimized.json")
    args = parser.parse_args()
    engine = RagEngine(load_config(args.config))
    history = []
    try:
        if args.question:
            print(json.dumps(engine.ask(args.question), ensure_ascii=False, indent=2))
            return
        while True:
            question = input("你（/clear 清空，/quit 退出）> ").strip()
            if question == "/quit":
                break
            if question == "/clear":
                history.clear()
                continue
            if not question:
                continue
            answer = engine.ask(question, history)
            print(answer["answer"])
            for cite in answer["citations"]:
                print(f"[{cite['label']}] {cite['title']} {cite['article']}: {cite['url']}")
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer["answer"]},
                ]
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
