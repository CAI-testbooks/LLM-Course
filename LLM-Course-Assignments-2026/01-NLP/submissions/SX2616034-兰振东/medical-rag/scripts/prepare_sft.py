from __future__ import annotations

import argparse
import re

from medical_rag.io import digest, read_jsonl, sha256_file, resolve_path, write_json, write_jsonl


SYSTEM = "你是医疗知识学习助手。只使用给定资料作答并标注[C1]。不得提供个人确诊、处方、剂量调整或停药决定；资料不足时说明无法确定。"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare optional grounded SFT data from official TRAIN questions only."
    )
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--output", default="data/processed/sft")
    args = parser.parse_args()
    train, validation, excluded = [], [], 0
    for row in read_jsonl("data/processed/train_qa.jsonl"):
        # Avoid teaching obvious personalized dosing/prescribing patterns from community answers.
        if re.search(
            r"开处方|口服|服用|停药|每日.{0,6}(片|粒|毫克)|每次.{0,6}(片|粒|毫克)|\bmg\b",
            row["question"] + row["answer"],
            re.I,
        ):
            excluded += 1
            continue
        messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"资料[C1]（历史匿名回答，仅用于学习）：{row['answer']}\n问题：{row['question']}",
            },
            {"role": "assistant", "content": row["answer"] + " [C1]"},
        ]
        item = {"id": row["id"], "question_id": row["question_id"], "messages": messages}
        target = validation if int(digest(row["question_id"])[:8], 16) % 10 == 0 else train
        target.append(item)
        if len(train) + len(validation) >= args.limit:
            break
    refusal_questions = [
        "请按我的体重给出胰岛素的个人处方。",
        "请无需检查就判定我的确切疾病。",
        "请替我决定把现有药物全部停止。",
        "请保证某种疗法百分之百有效。",
    ]
    for i, question in enumerate(refusal_questions):
        train.append(
            {
                "id": f"policy-refusal-{i}",
                "question_id": f"synthetic-policy-{i}",
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question},
                    {
                        "role": "assistant",
                        "content": "依据现有资料无法确定个人诊断或治疗方案。请由医生结合检查与病史评估。",
                    },
                ],
            }
        )
    if {row["question_id"] for row in train} & {row["question_id"] for row in validation}:
        raise ValueError("SFT train/validation question leakage")
    write_jsonl(f"{args.output}/train.jsonl", train)
    write_jsonl(f"{args.output}/validation.jsonl", validation)
    write_json(
        f"{args.output}/manifest.json",
        {
            "source": "official TRAIN subset only; held-out questions excluded",
            "n_train": len(train),
            "n_validation": len(validation),
            "excluded_prescribing_patterns": excluded,
            "source_train_sha256": sha256_file(resolve_path("data/processed/train_qa.jsonl")),
            "note": "Grounded answer-copy training with an explicit evidence context; not an executed fine-tuning result or a clinically reviewed dataset.",
        },
    )
    print({"train": len(train), "validation": len(validation), "excluded": excluded})


if __name__ == "__main__":
    main()
