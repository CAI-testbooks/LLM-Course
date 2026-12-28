"""LoRA 微调：在基座模型上训练适配器。

为什么不用 Ollama 里的模型：
Ollama 的模型是 GGUF 量化格式，只能推理不能训练。需要在 Hugging Face 基座上
用 transformers + peft 施加 LoRA，训练完合并权重、再转成 GGUF 导回 Ollama。

用法：
    pip install torch transformers peft accelerate
    python train_lora.py --model Qwen/Qwen2.5-3B-Instruct
    python train_lora.py --model Qwen/Qwen2.5-7B-Instruct --bf16

注意：
- 基座要和线上用的一致（当前线上是 qwen2.5:3b → 基座 Qwen2.5-3B-Instruct）
- 显存参考：3B 全参加载约 6GB，LoRA 训练约 8-10GB；7B 约 15-20GB
- 训练脚本只对 assistant 回复计算 loss，user 部分的 token 置为 -100
"""

import argparse
import io
import json
import os

# transformers 5.x 默认会从 Hub 拉取需要 triton 的 kernel 优化，Windows 上没有 triton
# 会在加载模型时直接报 ModuleNotFoundError: triton，这里显式关掉
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

TRAIN_PATH = "dataset/lora_train.jsonl"
VALID_PATH = "dataset/lora_valid.jsonl"
# RAG 格式样本（system + 5 条资料 + 四行答案）约 2000-2400 token，
# 1024 会把整个答案截掉、labels 全变 -100，训练等于空转
MAX_LEN = 2560


def load_rows(path):
    rows = []
    with io.open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_ids(out):
    """取 token id 列表。

    transformers 5.x 的 apply_chat_template(tokenize=True) 返回 BatchEncoding，
    4.x 返回 list[int]；这里两种都兼容，避免把字典对象当列表去按位索引。
    """
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    elif isinstance(out, dict):
        out = out.get("input_ids", out)
    if len(out) and hasattr(out[0], "ids"):
        out = out[0].ids
    return [int(x) for x in out]


class ChatDataset(Dataset):
    """把 messages 转成 token，只对 assistant 部分计算 loss。"""

    def __init__(self, rows, tokenizer, max_len=MAX_LEN):
        self.items = []
        for row in rows:
            msgs = row["messages"]
            prompt_ids = _extract_ids(tokenizer.apply_chat_template(
                msgs[:-1], tokenize=True, add_generation_prompt=True
            ))
            full_ids = _extract_ids(tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False
            ))
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            ids = full_ids[:max_len]
            labels = labels[:max_len]
            self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class Collator:
    """按 batch 内最长序列补齐，labels 用 -100 填充。"""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, labels, attention = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_token_id] * pad)
            labels.append(x["labels"] + [-100] * pad)
            attention.append([1] * len(x["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


def build_model(model_name, r, alpha, dropout, use_bf16, load_in_4bit=False):
    from peft import LoraConfig, get_peft_model, TaskType

    if load_in_4bit:
        # QLoRA：权重 4bit 量化加载，只训练 LoRA 适配器。
        # 8GB 显存跑 3B 模型必须走这条路，bf16 全精度权重就要 6GB+
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb,
            device_map="auto",
            trust_remote_code=True,
            use_kernels=False,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            use_kernels=False,
        )

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--train", default=TRAIN_PATH)
    ap.add_argument("--valid", default=VALID_PATH)
    ap.add_argument("--out", default="lora_out")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--bf16", action="store_true", help="Ampere 以上显卡可用")
    ap.add_argument("--load-in-4bit", action="store_true", dest="load_in_4bit",
                    help="QLoRA：4bit 量化加载，8GB 显存跑 3B 需要加这个")
    ap.add_argument("--gradient-checkpointing", action="store_true", dest="grad_ckpt",
                    help="用时间换显存，显存紧张时加上")
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--resume-from-checkpoint", default=None, dest="resume",
                    help="从指定 checkpoint 目录继续训练，如 lora_rag_out/checkpoint-10")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_rows(args.train)
    valid_rows = load_rows(args.valid)
    print(f"训练 {len(train_rows)} 条 / 验证 {len(valid_rows)} 条")

    train_ds = ChatDataset(train_rows, tokenizer, args.max_len)
    valid_ds = ChatDataset(valid_rows, tokenizer, args.max_len) if valid_rows else None
    collator = Collator(tokenizer.pad_token_id)

    model = build_model(args.model, args.r, args.alpha, args.dropout, args.bf16,
                        load_in_4bit=args.load_in_4bit)
    if args.grad_ckpt:
        model.config.use_cache = False

    # transformers 5.x 把 gradient_checkpointing 更名为 activation_checkpointing，
    # 用旧名会打 FutureWarning，这里按字段存在与否自动选一个
    import dataclasses
    ckpt_field = next(
        (f.name for f in dataclasses.fields(TrainingArguments)
         if f.name in ("activation_checkpointing", "gradient_checkpointing")),
        "gradient_checkpointing",
    )

    training_args = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        # 验证批默认是 8；RAG 样本带检索上下文后一条就 2000+ token，
        # 8 条一起算 logits 要十几 GB，8GB 卡必 OOM
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if valid_ds else "no",
        report_to=[],
        bf16=args.bf16,
        save_total_limit=2,
        **{ckpt_field: args.grad_ckpt},
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"\n训练完成，适配器已保存到 {args.out}")


if __name__ == "__main__":
    main()
