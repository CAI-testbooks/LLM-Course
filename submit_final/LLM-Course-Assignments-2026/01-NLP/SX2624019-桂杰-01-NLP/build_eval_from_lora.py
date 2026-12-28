"""把 LoRA 问答样本转成评估集用例。

输入：dataset/am_lora_qa_all.jsonl（100 条）
输出：eval_cases_lora.json（字段与 eval_cases.json 兼容，另带 reference / evidence / page）

为什么要把训练样本转成评测集：
样本本身带 evidence 原文和来源论文，天然是一条"检索能否命中该证据"的用例；
用它评测不需要额外标注，还能反过来检验样本质量（如果某条样本的问题
根本检索不到它自己的证据，那这条样本大概率有问题）。

注意两个字段在评估里的作用：
- reference：参考答案，用于算答案与参考的语义相似度，衡量"答得对不对"
- evidence ：证据原文，用于算检索到的片段有没有覆盖这段证据，衡量"检索到没到"
page 字段只作记录：向量库按片段存储，没有页码元数据，无法精确到页。
"""

import io
import json
import re
from collections import Counter

SRC = "dataset/am_lora_qa_all.jsonl"
OUT = "eval_cases_lora.json"


def load_samples(path):
    rows = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def paper_prefixes(source_paper):
    """从 "F2 · ...（Dey & Yodo, ...）" 取出 ["F2 ·"]。

    少数样本的来源是多篇，用 "；" 分隔（如 "S1 · ...；S2 · ..."），
    要把所有来源都放进 accept_docs，否则只要证在第二篇就会误判成检索失败。
    """
    text = (source_paper or "").replace(";", "；")
    out = []
    for part in text.split("；"):
        head = part.strip().split("（")[0]
        if "·" in head:
            prefix = head.split("·")[0].strip() + " ·"
            if prefix not in out:
                out.append(prefix)
        elif head:
            out.append(head.strip())
    return out


def build_case(index, row):
    prefixes = paper_prefixes(row.get("source_paper"))
    proc = (row.get("process") or "").strip() or "全部"
    qtype = (row.get("question_type") or "").strip()
    topic = (row.get("topic") or "").strip()
    diff = (row.get("difficulty") or "").strip()
    return {
        "id": f"lora-{proc}-{index:02d}",
        "note": " / ".join(x for x in (qtype, topic, diff) if x),
        "turns": [],
        "query": row["question"].strip(),
        "process": proc,
        "accept_docs": prefixes or [],
        "reference": row.get("answer", "").strip(),
        "evidence": row.get("evidence", "").strip(),
        "page": row.get("page", "").strip(),
    }


def main():
    rows = load_samples(SRC)
    cases = [build_case(i + 1, r) for i, r in enumerate(rows)]

    # 基本校验：问题不能重复，accept_docs 不能为空
    seen, dup = set(), []
    for c in cases:
        if c["query"] in seen:
            dup.append(c["id"])
        seen.add(c["query"])
    no_doc = [c["id"] for c in cases if not c["accept_docs"]]

    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"转换完成：{len(cases)} 条 → {OUT}")
    print("工艺分布：", dict(Counter(c["process"] for c in cases)))
    print("来源文档：", dict(Counter(c["accept_docs"][0] if c["accept_docs"] else "-" for c in cases)))
    if dup:
        print(f"[WARN] 重复问题 {len(dup)} 条：{dup[:5]}")
    if no_doc:
        print(f"[WARN] 缺少来源文档 {len(no_doc)} 条：{no_doc[:5]}")


if __name__ == "__main__":
    main()
