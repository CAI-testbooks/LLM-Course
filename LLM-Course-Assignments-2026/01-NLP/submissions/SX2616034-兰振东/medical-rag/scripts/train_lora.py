from __future__ import annotations

import argparse

from medical_rag.io import environment, read_jsonl, resolve_path, utc_now, write_json


def tokenize_example(example: dict, tokenizer, max_length: int) -> dict:
    prefix = tokenizer.apply_chat_template(
        example["messages"][:-1], tokenize=True, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        example["messages"], tokenize=True, add_generation_prompt=False
    )
    if len(prefix) >= max_length or full[: len(prefix)] != prefix:
        return {"input_ids": [], "attention_mask": [], "labels": []}
    ids = full[:max_length]
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(prefix) + ids[len(prefix) :],
    }


def main() -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    parser = argparse.ArgumentParser(
        description="Optional response-masked LoRA / QLoRA; requires model dependencies."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", default="data/processed/sft")
    parser.add_argument("--output", default="models/medical-lora")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--qlora", action="store_true")
    args = parser.parse_args()
    if args.qlora and not torch.cuda.is_available():
        raise ValueError("QLoRA requires a supported CUDA GPU; use Colab T4")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
        if torch.cuda.is_available()
        else torch.float32
    )
    quantization = (
        BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
        if args.qlora
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=False,
        torch_dtype=dtype,
        quantization_config=quantization,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if args.qlora:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            task_type="CAUSAL_LM",
        ),
    )
    model.config.use_cache = False
    datasets = {}
    for split in ["train", "validation"]:
        encoded = [
            tokenize_example(row, tokenizer, args.max_length)
            for row in read_jsonl(f"{args.data}/{split}.jsonl")
        ]
        datasets[split] = Dataset.from_list([row for row in encoded if row["input_ids"]])
        if not len(datasets[split]):
            raise ValueError(f"No supervised tokens in {split}")

    def collate(rows):
        width = max(len(row["input_ids"]) for row in rows)
        return {
            key: torch.tensor(
                [
                    row[key]
                    + (
                        [tokenizer.pad_token_id]
                        if key == "input_ids"
                        else [0]
                        if key == "attention_mask"
                        else [-100]
                    )
                    * (width - len(row[key]))
                    for row in rows
                ],
                dtype=torch.long,
            )
            for key in ["input_ids", "attention_mask", "labels"]
        }

    output = resolve_path(args.output)
    training = TrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        seed=42,
        data_seed=42,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=collate,
        processing_class=tokenizer,
    )
    result = trainer.train()
    evaluation = trainer.evaluate()
    trainer.save_model(str(output))
    tokenizer.save_pretrained(output)
    write_json(
        output / "training_receipt.json",
        {
            "executed_at": utc_now(),
            "base_model": args.model,
            "qlora": args.qlora,
            "train_metrics": result.metrics,
            "validation_metrics": evaluation,
            "log_history": trainer.state.log_history,
            "environment": environment(),
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    )
    print("Saved adapter and measured training receipt to", output)


if __name__ == "__main__":
    main()
