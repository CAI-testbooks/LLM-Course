"""Recount the final report's archived results. No downloads, model or writes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text("utf-8"))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def cases(file, archive):
    data = (ROOT / "eval" / file).read_bytes().replace(b"\r\n", b"\n")
    check(sha256(data).hexdigest() == archive["cases_sha256"], file + " 与评测记录不匹配")
    return json.loads(data)


def ranking():
    data = load("v3-ranking")
    ranks = data["first_positive_ranks"]["bge"]
    check(len(set(data["question_ids"])) == len(data["question_ids"]) == len(ranks) == 100,
          "cMedQA2 样本数或题号异常")
    check(all(isinstance(r, int) and r > 0 for r in ranks), "首个正确排名必须是正整数")
    hits = [sum(r <= k for r in ranks) for k in (1, 5, 7)]
    mrr = mean(1 / r for r in ranks)
    print(f"BGE  Hit@1/5/7 = {hits} / 100，MRR = {mrr:.4f}")
    print("前五以外的正确答案排名", sorted(r for r in ranks if r > 5))
    check(hits == [80, 94, 97] and round(mrr, 4) == 0.8535, "请同步更新报告 §5.3")


def dialogue(mode):
    data = load("v6/" + mode)
    rows = data["rows"]
    passed = cited = 0
    wrong, f1 = Counter(), []
    check(len(rows) == 48, "对话组数异常")
    for i, (case, row) in enumerate(zip(cases("v6.json", data), rows, strict=True), 1):
        turns = row["turns"]
        check(row["group"] == case[0] and turns, f"{mode} 第 {i} 组缺失或错位")
        # The saved per-turn flag also accounts for partial replies.
        passed += int(row["complete"] and all(t["correct"] for t in turns))
        for turn in turns:
            if turn["ids"]:
                cited += 1
                if set(turn["ids"]) - set(turn["gold"]):
                    wrong[row["group"]] += 1
        if row["final_gold"]:
            predicted = set(turns[-1]["ids"]) if row["complete"] else set()
            f1.append(2 * int(row["final_gold"] in predicted) / (1 + len(predicted)))
    score = round(mean(f1), 4)
    print(f"{mode}  联合准确率 {passed}/48，末轮引用 F1 {score:.3f}（{len(f1)} 组），"
          f"标注外引用 {wrong.total()}/{cited}，分组 {dict(wrong)}")
    expected = {"phonetic": (20, .375, 38, {"换题": 2, "未知主题": 8}),
                "guarded": (48, 1., 48, {})}
    check(len(f1) == 32 and (passed, score, cited, dict(wrong)) == expected[mode],
          "对话统计变化，请复核 §5.4")


def routing(mode):
    data = load("v6/complex")
    rows = data[mode]["rows"]
    for i, (given, row) in enumerate(zip(cases("v6_complex.json", data), rows, strict=True), 1):
        check(given == [row[k] for k in ("group", "q", "expected", "gold")],
              f"{mode} 复杂题第 {i} 条标注不一致")
    # The evaluation saves flags for the notice checks, not complete medical replies.
    notices = [r for r in rows if r["group"] in ("就医", "紧急")]
    correct = sum(r["correct"] for r in rows)
    advice = sum(r["advice"] is True for r in notices)
    print(f"{mode}  复杂题动作与有序引用 {correct}/{len(rows)}，提示检查 {advice}/{len(notices)}")
    check(len(rows) == 24 and len(notices) == 16 and
          (correct, advice) == {"phonetic": (11, 2), "guarded": (24, 16)}[mode],
          "复杂问答统计变化，请复核 §5.4")


if __name__ == "__main__":
    ranking()
    for strategy in ("phonetic", "guarded"):
        dialogue(strategy)
        routing(strategy)
    print("报告 §5.3、§5.4 的上述指标与归档记录一致。未调用模型。")
