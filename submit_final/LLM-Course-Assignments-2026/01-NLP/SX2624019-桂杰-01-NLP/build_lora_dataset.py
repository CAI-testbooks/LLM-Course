"""把 LoRA 问答样本转成训练数据，并做去重与难度分层划分。

输入：dataset/am_lora_qa_all.jsonl（100 条；也可用 --src 指定各领域子文件）
字段：question / answer / process / difficulty / question_type / evidence / page / source_paper
输出：
  dataset/lora_train.jsonl   训练集（messages 格式，Qwen chat 模板可直接用）
  dataset/lora_valid.jsonl   验证集
  dataset/lora_alpaca.jsonl  训练集+验证集的 Alpaca 格式（instruction/input/output）
  dataset/lora_split.json    划分清单与统计

为什么丢弃 evidence / page / question_type：
- evidence 是英文原文，训练时如果把它也喂进去，模型会学到"引用式回答"的格式，
  但线上 RAG 的上下文是检索出来的片段，分布与 evidence 不一样，容易学歪
- question_type / difficulty 只用于划分和统计，不进入训练文本

去重：问题与答案各自归一化后按内容哈希去重，重复的只保留第一条。
划分：按 difficulty 分层（easy/medium/hard），80/20，固定随机种子保证可复现。
"""

import argparse
import hashlib
import io
import json
import os
import random
import re
from collections import Counter

SRC = "dataset/am_lora_qa_all.jsonl"
OUT_DIR = "dataset"


def normalize(text):
    """归一化：去空白、统一问号、小写，用于去重。"""
    t = re.sub(r"\s+", " ", (text or "").strip()).lower()
    t = t.replace("?", "？")
    return t


def fingerprint(text):
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def to_messages(row):
    return {
        "messages": [
            {"role": "user", "content": row["question"].strip()},
            {"role": "assistant", "content": row["answer"].strip()},
        ]
    }


def to_alpaca(row):
    return {
        "instruction": row["question"].strip(),
        "input": "",
        "output": row["answer"].strip(),
    }


def load_rows(path):
    rows = []
    with io.open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dedupe(rows):
    seen_q, seen_a, kept, dropped = set(), set(), [], []
    for r in rows:
        fq = fingerprint(r.get("question", ""))
        fa = fingerprint(r.get("answer", ""))
        if fq in seen_q or fa in seen_a:
            dropped.append(r.get("question", "")[:40])
            continue
        seen_q.add(fq)
        seen_a.add(fa)
        kept.append(r)
    return kept, dropped


def stratified_split(rows, valid_ratio, seed):
    """按 difficulty 分层抽样。每条样本至少能进训练集；验证集每层至少 1 条（若该层够多）。"""
    rng = random.Random(seed)
    by_diff = {}
    for r in rows:
        by_diff.setdefault(r.get("difficulty") or "unknown", []).append(r)

    train, valid = [], []
    for diff in sorted(by_diff):
        bucket = by_diff[diff][:]
        rng.shuffle(bucket)
        n_valid = int(round(len(bucket) * valid_ratio))
        n_valid = min(n_valid, len(bucket) - 1) if len(bucket) > 1 else 0
        valid.extend(bucket[:n_valid])
        train.extend(bucket[n_valid:])
    return train, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--valid-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = load_rows(args.src)
    rows, dropped = dedupe(rows)
    train, valid = stratified_split(rows, args.valid_ratio, args.seed)

    os.makedirs(OUT_DIR, exist_ok=True)
    paths = {
        "train": os.path.join(OUT_DIR, "lora_train.jsonl"),
        "valid": os.path.join(OUT_DIR, "lora_valid.jsonl"),
        "alpaca": os.path.join(OUT_DIR, "lora_alpaca.jsonl"),
    }

    with io.open(paths["train"], "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(to_messages(r), ensure_ascii=False) + "\n")
    with io.open(paths["valid"], "w", encoding="utf-8") as f:
        for r in valid:
            f.write(json.dumps(to_messages(r), ensure_ascii=False) + "\n")
    with io.open(paths["alpaca"], "w", encoding="utf-8") as f:
        for r in train + valid:
            f.write(json.dumps(to_alpaca(r), ensure_ascii=False) + "\n")

    split_meta = {
        "source": args.src,
        "total_raw": len(rows) + len(dropped),
        "dropped_duplicates": len(dropped),
        "train": len(train),
        "valid": len(valid),
        "seed": args.seed,
        "valid_ratio": args.valid_ratio,
        "by_process": dict(Counter(r.get("process") for r in rows)),
        "by_difficulty": dict(Counter(r.get("difficulty") for r in rows)),
        "train_by_difficulty": dict(Counter(r.get("difficulty") for r in train)),
        "valid_by_difficulty": dict(Counter(r.get("difficulty") for r in valid)),
        "valid_questions": [r["question"][:60] for r in valid],
    }
    with io.open(os.path.join(OUT_DIR, "lora_split.json"), "w", encoding="utf-8") as f:
        json.dump(split_meta, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"原始 {split_meta['total_raw']} 条，去重丢弃 {len(dropped)} 条")
    if dropped:
        print("  丢弃示例:", dropped[:3])
    print(f"训练集 {len(train)} 条 → {paths['train']}")
    print(f"验证集 {len(valid)} 条 → {paths['valid']}")
    print(f"Alpaca  {len(train) + len(valid)} 条 → {paths['alpaca']}")
    print("训练集难度:", split_meta["train_by_difficulty"])
    print("验证集难度:", split_meta["valid_by_difficulty"])


if __name__ == "__main__":
    main()
