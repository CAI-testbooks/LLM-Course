"""把 LoRA 适配器合并回基座，产出可直接转 GGUF 的完整模型。

用法：
    python merge_lora.py --base Qwen/Qwen2.5-3B-Instruct --adapter lora_out --out merged

合并后 merge_lora.py 不负责转 GGUF：那一步要用 llama.cpp 的
`convert_hf_to_gguf.py`，流程见 README 或对话说明。
"""

import argparse
import os

# 同 train_lora.py：Windows 没有 triton，关掉 transformers 5.x 的 Hub kernel 优化
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default="lora_out")
    ap.add_argument("--out", default="merged")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"已合并到 {args.out}")


if __name__ == "__main__":
    main()
