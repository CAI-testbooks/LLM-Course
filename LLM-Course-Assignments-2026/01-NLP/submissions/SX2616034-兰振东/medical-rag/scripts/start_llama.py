from __future__ import annotations

import argparse
import os
import shutil
import subprocess

from medical_rag.io import ROOT, resolve_path


def server_arguments(args) -> list[str]:
    default = resolve_path(
        "models/llama-cpp/llama-server.exe" if os.name == "nt" else "models/llama-cpp/llama-server"
    )
    runtime = args.runtime or (str(default) if default.exists() else shutil.which("llama-server"))
    if not runtime:
        raise FileNotFoundError("llama-server is missing. Download a runtime or build it in Colab.")
    model = resolve_path(args.model)
    if not model.exists():
        raise FileNotFoundError(f"Model not found: {model}")
    command = [
        runtime,
        "-m",
        str(model),
        "--alias",
        args.alias,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "-c",
        str(args.context),
        "-np",
        "1",
        "-t",
        str(args.threads),
        "-tb",
        str(args.threads),
        "-ngl",
        str(args.gpu_layers),
        "-fa",
        "on",
        "--no-context-shift",
    ]
    if args.context > 32768:
        command += [
            "--rope-scaling",
            "yarn",
            "--rope-scale",
            str(args.context / 32768),
            "--yarn-orig-ctx",
            "32768",
        ]
    return command


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch one-slot local Qwen serving; extended context must be verified."
    )
    parser.add_argument("--runtime")
    parser.add_argument("--model", default="models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    parser.add_argument("--alias", default="Qwen2.5-0.5B-Instruct")
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-layers", type=int, default=0)
    args = parser.parse_args()
    subprocess.run(server_arguments(args), cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
