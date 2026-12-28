"""把 LoRA 问答样本改造成与线上分布一致的四行带引用训练数据。

和 build_lora_dataset.py 的区别：
- 原来的样本只有 question → 段落式答案，线上却是「问题 + 检索资料 → 四行带引用答案」，
  直接训会让模型忘掉四行结构（实测格式完整率从 20/20 掉到 7/20）
- 这里对每个问题先跑一遍线上检索，用 rag.build_user_prompt 拼出用户消息，
  再把参考答案按规则整理成四行、给每条补上资料编号

四行化规则（确定性的，不用模型改写，避免它丢内容）：
- 首句          → 结论
- 末句含风险提示 → 局限（否则写"无"）
- 其余句子：含参数词的归影响因素，其余归机理；若机理为空则全部归机理
- 引用编号 j：取检索结果中与 evidence 英文重合度最高的那条
"""

import io
import json
import os
import re
import sys
from collections import Counter

from amrag.config import process_label
from amrag.rag import SYSTEM_PROMPT, answer_question, build_user_prompt
from build_lora_dataset import dedupe, fingerprint, load_rows, stratified_split

SRC = "dataset/am_lora_qa_all.jsonl"
OUT_DIR = "dataset"

_CAVEAT = re.compile(r"需注意|该综述|未给出|不能直接|局限|注意|不能替代|不能据此|尚未|需进一步|不能泛化|仅供参考")
_FACTOR = re.compile(r"参数|温度|速度|层厚|线宽|压力|功率|时间|浓度|取向|环境|工艺参数|含量|粒径|曝光|扫描")
_WORD = re.compile(r"[a-z]{4,}")
_STOP = {
    "with", "that", "this", "from", "were", "have", "been", "which", "their",
    "these", "those", "using", "such", "also", "than", "then", "when", "where",
    "into", "over", "between", "under", "after", "before", "during", "because",
    "based", "more", "most", "other", "some", "only", "both", "each", "does",
    "done", "made", "make", "used", "they", "them", "there", "about", "while",
    "could", "should", "would", "will", "not", "but", "for", "and", "the",
    "are", "was", "has", "had", "its", "can", "how", "why",
}


def _tokens(text):
    return {t for t in _WORD.findall((text or "").lower()) if t not in _STOP}


def _best_hit(hits, evidence):
    """返回与 evidence 英文重合度最高的资料编号（从 1 开始）。"""
    ev = _tokens(evidence)
    if not ev or not hits:
        return 1
    best_i, best_score = 1, -1
    for i, h in enumerate(hits, 1):
        sc = len(ev & _tokens(h["text"]))
        if sc > best_score:
            best_i, best_score = i, sc
    return best_i


def to_four_lines(answer, cite_idx):
    """把段落式参考答案整理成四行。返回 None 表示句子太少无法整理。"""
    sents = [s.strip() for s in re.split(r"(?<=[。！？])", (answer or "").strip()) if s.strip()]
    if len(sents) < 2:
        return None

    conclusion = sents[0]
    rest = sents[1:]
    limitation = "无"
    if rest and _CAVEAT.search(rest[-1]):
        limitation = rest[-1]
        rest = rest[:-1]
    if not rest:
        return None

    mechanics = [s for s in rest if not _FACTOR.search(s)]
    factors = [s for s in rest if _FACTOR.search(s)]
    if not mechanics:
        mechanics, factors = rest, []

    mech_line = "；".join(f"[{cite_idx}] {s}" for s in mechanics)
    fac_line = "；".join(f"[{cite_idx}] {s}" for s in factors) if factors else "资料未涉及"
    return "\n".join([
        f"结论：{conclusion}",
        f"机理：{mech_line}",
        f"影响因素：{fac_line}",
        f"局限：{limitation}",
    ])


def build_messages(row):
    """跑检索 → 拼 user prompt → 四行答案，返回 messages 或 None（检索/整理失败）。"""
    question = row["question"].strip()
    process = (row.get("process") or "全部").strip()
    try:
        _, hits, meta = answer_question(question, process=process, top_k=5, generate=False)
    except Exception as e:
        print(f"[WARN] 检索失败 {question[:20]}: {e}")
        return None
    if not hits:
        print(f"[WARN] 无检索结果，跳过：{question[:30]}")
        return None

    cite_idx = _best_hit(hits, row.get("evidence", ""))
    answer = to_four_lines(row["answer"], cite_idx)
    if not answer:
        print(f"[WARN] 答案无法四行化，跳过：{question[:30]}")
        return None

    effective = meta.get("process") or process
    process_hint = "全部工艺" if effective == "全部" else f"{effective}（{process_label(effective)}）"
    user_prompt = build_user_prompt(f"用户问题：{meta['question']}", process_hint, hits)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": answer},
        ]
    }


def main():
    rows = load_rows(SRC)
    rows, dropped = dedupe(rows)
    print(f"原始 {len(rows) + len(dropped)} 条，去重丢弃 {len(dropped)} 条")

    train_src, valid_src = stratified_split(rows, 0.2, 42)
    train_q = {fingerprint(r["question"]) for r in train_src}

    train_out, valid_out, skipped = [], [], 0
    for i, row in enumerate(rows, 1):
        rec = build_messages(row)
        if rec is None:
            skipped += 1
            continue
        if fingerprint(row["question"]) in train_q:
            train_out.append(rec)
        else:
            valid_out.append(rec)
        if i % 10 == 0:
            print(f"进度 {i}/{len(rows)}")

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, items in (("lora_rag_train.jsonl", train_out), ("lora_rag_valid.jsonl", valid_out)):
        with io.open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"训练 {len(train_out)} 条 / 验证 {len(valid_out)} 条 / 跳过 {skipped} 条")
    print("输出：dataset/lora_rag_train.jsonl, dataset/lora_rag_valid.jsonl")


if __name__ == "__main__":
    main()
