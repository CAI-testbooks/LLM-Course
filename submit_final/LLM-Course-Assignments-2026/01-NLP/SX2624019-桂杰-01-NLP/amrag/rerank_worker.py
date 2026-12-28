# -*- coding: utf-8 -*-
"""独立的 GPU 重排子进程。

为什么需要它：
项目自己的 .venv 里 torch 是 CPU 版，而父目录的 .venv 里有 CUDA 版 torch。
为了不重装项目 venv 的 torch，rerank 支持通过 `RERANK_GPU_PYTHON` 指定一个
带 CUDA 的 python 来启动本脚本：模型只加载一次，之后通过 stdin/stdout 逐行
交换 JSON，单次打分从 CPU 的 ~2.5s 降到 GPU 的 ~0.12s。

协议：
  每行输入  {"query": "...", "docs": ["...", ...], "max_length": 512}
  每行输出  {"scores": [0.12, -1.3, ...]} 或 {"error": "..."}
"""

import argparse
import json
import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("RERANK_MODEL", ""))
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            pairs = [[req.get("query", ""), (d or "")[:2000]] for d in req.get("docs", [])]
            feats = tokenizer(
                pairs, padding=True, truncation=True,
                max_length=int(req.get("max_length", 512)), return_tensors="pt",
            )
            feats = {k: v.to(device) for k, v in feats.items()}
            with torch.no_grad():
                logits = model(**feats).logits.view(-1).float().cpu().tolist()
            out = {"scores": [float(x) for x in logits]}
        except Exception as e:  # noqa: BLE001
            out = {"error": str(e)[:200]}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
