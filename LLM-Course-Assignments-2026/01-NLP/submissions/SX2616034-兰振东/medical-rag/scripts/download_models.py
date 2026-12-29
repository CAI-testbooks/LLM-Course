from __future__ import annotations

import argparse
import zipfile

from medical_rag.download import download, download_ranges
from medical_rag.io import resolve_path, utc_now, write_json


QWEN_REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
LLAMA_RELEASE = "b12843"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download public open-model assets; never uploads data."
    )
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--encoder", action="store_true")
    parser.add_argument(
        "--encoder-revision",
        default="75c43b069aac4d136ba6bc1122f995fedcfd2781",
        help="Pinned ONNX conversion revision",
    )
    parser.add_argument("--runtime", action="store_true", help="Windows x64 CPU llama.cpp")
    parser.add_argument(
        "--hub",
        default="https://huggingface.co",
        help="Optional mirror; large weights are verified against upstream SHA256",
    )
    parser.add_argument(
        "--ranges", action="store_true", help="Resume large model downloads using HTTP byte ranges"
    )
    args = parser.parse_args()
    receipts = []
    if args.llm:
        filename = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        url = f"{args.hub}/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/{QWEN_REVISION}/{filename}?download=true"
        destination = resolve_path(f"models/{filename}")
        if args.ranges:
            import requests

            response = requests.get(
                f"https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/{QWEN_REVISION}",
                timeout=30,
            )
            response.raise_for_status()
            record = next(row for row in response.json() if row["path"] == filename)
            lfs = record["lfs"]
            receipts.append(download_ranges(url, destination, lfs["size"], lfs["oid"]))
        else:
            receipts.append(download(url, destination))
    if args.encoder:
        import requests

        model_id = "Xenova/bge-small-zh-v1.5"
        response = requests.get(
            f"https://huggingface.co/api/models/{model_id}/revision/{args.encoder_revision}",
            timeout=30,
        )
        response.raise_for_status()
        revision = response.json()["sha"]
        for filename in [
            "onnx/model_quantized.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
        ]:
            receipts.append(
                download(
                    f"{args.hub}/{model_id}/resolve/{revision}/{filename}?download=true",
                    resolve_path(f"models/bge-small-zh/{filename}"),
                )
            )
        write_json(
            "models/bge-small-zh/provenance.json",
            {
                "model_id": model_id,
                "upstream_model": "BAAI/bge-small-zh-v1.5",
                "revision": revision,
                "quantization": "ONNX int8 conversion",
                "pooling": "CLS",
                "normalization": "L2",
                "files": receipts,
            },
        )
    if args.runtime:
        filename = f"llama-{LLAMA_RELEASE}-bin-win-cpu-x64.zip"
        destination = resolve_path(f"models/{filename}")
        receipts.append(
            download(
                f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{filename}",
                destination,
            )
        )
        target = resolve_path("models/llama-cpp")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination) as archive:
            for item in archive.infolist():
                candidate = (target / item.filename).resolve()
                if not candidate.is_relative_to(target.resolve()):
                    raise ValueError("Unsafe runtime archive path")
            archive.extractall(target)
    write_json(
        "artifacts/model_downloads.json",
        {
            "time": utc_now(),
            "files": receipts,
            "qwen_revision": QWEN_REVISION,
            "llama_release": LLAMA_RELEASE,
        },
    )
    for receipt in receipts:
        print(f"{receipt['file']}: {receipt['bytes']:,} bytes; {receipt['sha256']}", flush=True)


if __name__ == "__main__":
    main()
