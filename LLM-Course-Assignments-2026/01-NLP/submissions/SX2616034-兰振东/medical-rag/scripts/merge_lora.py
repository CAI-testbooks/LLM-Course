import argparse

from medical_rag.io import resolve_path


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", default="models/medical-lora")
    parser.add_argument("--output", default="models/medical-merged")
    args = parser.parse_args()
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16, device_map="auto", trust_remote_code=False
    )
    merged = PeftModel.from_pretrained(base, resolve_path(args.adapter)).merge_and_unload()
    merged.save_pretrained(resolve_path(args.output), safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False).save_pretrained(
        resolve_path(args.output)
    )


if __name__ == "__main__":
    main()
