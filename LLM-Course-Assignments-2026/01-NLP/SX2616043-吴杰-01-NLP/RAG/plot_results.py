"""从真实评估结果文件生成图表（不训练、不重算，只读 results/ 下已生成的产物）。

用法：
    python plot_results.py

读取：
    results/evaluation_results.csv      两组真实指标（Baseline / RAG-v1，各 20 条 smoke 样本）
    results/validation_tuning.json      验证集 5 个检索配置的真实准确率（36 条）
    results/evaluation_details.jsonl    逐条明细（用于按数据源统计拒答率）
输出：
    results/figures/validation_accuracy.png      验证集：各检索配置准确率
    results/figures/test_group_comparison.png    测试集：两组准确率/拒答率/幻觉率
    results/figures/refusal_by_source.png        RAG-v1 各数据源拒答率
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SOURCE_ZH = {
    "cardiology": "心内科知识",
    "ecg_knowledge": "心电图知识",
    "complex": "疑难病例",
    "medical_inquiry": "医患多轮问询",
}


def load_csv() -> list[dict]:
    with (RESULTS_DIR / "evaluation_results.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def plot_validation() -> Path:
    data = json.loads((RESULTS_DIR / "validation_tuning.json").read_text(encoding="utf-8"))
    labels = [c["label"] for c in data["candidates"]]
    accs = [data["results"][lb]["accuracy"] for lb in labels]
    n = data["results"][labels[0]]["n"]

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=150)
    best = data["chosen"]["label"]
    colors = ["#c0392b" if lb == best else "#7f8fa6" for lb in labels]
    bars = ax.bar(labels, accs, color=colors)
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("验证集准确率（judge 判定）")
    ax.set_xlabel(f"RAG-v2 候选检索配置（验证集 n={n}）")
    ax.set_title("验证集上不同检索配置的准确率")
    ax.set_ylim(0, max(accs) * 1.30)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.text(0.99, 0.95, f"选定配置：{best}", transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#c0392b")
    fig.tight_layout()
    out = FIG_DIR / "validation_accuracy.png"
    fig.savefig(out)
    plt.close(fig)
    return out


SHORT_LABELS = {
    "baseline": "Baseline",
    "rag_v1": "RAG-v1",
    "rag_v2": "RAG-v2",
    "rag_qe": "RAG-QE",
    "rag_hybrid": "RAG-H",
    "rag_hc": "RAG-HC",
    "rag_hm": "RAG-HM",
    "ablation": "Ablation",
}


def plot_validation_curve() -> Path:
    data = json.loads((RESULTS_DIR / "validation_tuning.json").read_text(encoding="utf-8"))
    res = data["results"]
    dense_k = [3, 4]
    dense_acc = [res[f"k={k} dense"]["accuracy"] for k in dense_k]
    hybrid_k = [6, 8]
    hybrid_acc = [res[f"k={k} hybrid"]["accuracy"] for k in hybrid_k]

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=150)
    ax.plot(dense_k, dense_acc, marker="o", linewidth=2, color="#2e86de", label="dense")
    ax.plot(hybrid_k, hybrid_acc, marker="s", linewidth=2, color="#27ae60", label="hybrid")
    for xs, ys in ((dense_k, dense_acc), (hybrid_k, hybrid_acc)):
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.012, f"{y:.3f}", ha="center", fontsize=9)
    ax.set_xlabel("top_k")
    ax.set_ylabel("验证集准确率（judge 判定）")
    ax.set_title("验证集准确率随 top_k 的变化（n=36）")
    ax.set_xticks([3, 4, 6, 8])
    ax.set_ylim(0, max(dense_acc + hybrid_acc) * 1.35)
    ax.grid(linestyle=":", alpha=0.6)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "validation_topk_curve.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_groups(rows: list[dict]) -> Path:
    labels = [SHORT_LABELS.get(r["group"], r["group_label"]) for r in rows]
    metrics = {
        "准确率": [to_float(r["accuracy"]) for r in rows],
        "拒答率": [to_float(r["refusal_rate"]) for r in rows],
        "幻觉率": [to_float(r["hallucination_rate"]) for r in rows],
    }
    colors = ["#2e86de", "#e17055", "#7f8fa6"]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=150)
    width = 0.26
    for i, (name, vals) in enumerate(metrics.items()):
        offsets = [v + (i - 1) * width for v in x]
        bars = ax.bar(offsets, [v or 0 for v in vals], width=width, label=name, color=colors[i])
        for b, v in zip(bars, vals):
            if v is not None:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("比例")
    n = rows[0].get("n_samples", "") if rows else ""
    ax.set_title(f"测试集分组结果（每组 {n} 条抽样样本）")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    out = FIG_DIR / "test_group_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_refusal_by_source() -> Path:
    recs = [json.loads(l) for l in (RESULTS_DIR / "evaluation_details.jsonl").open(encoding="utf-8")]
    groups = [g for g in ("rag_v1", "rag_v2", "rag_qe", "rag_hybrid", "rag_hc", "rag_hm", "ablation")
              if any(r["group"] == g for r in recs)]
    stat = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in recs:
        if r["group"] not in groups:
            continue
        s = r["source"]
        stat[r["group"]][s][0] += 1
        if r.get("refused"):
            stat[r["group"]][s][1] += 1

    order = ["cardiology", "ecg_knowledge", "complex", "medical_inquiry"]
    labels = [SOURCE_ZH[s] for s in order]
    n_per_source = [stat[groups[0]][s][0] for s in order]
    x = range(len(order))
    width = 0.8 / max(1, len(groups))
    colors = {"rag_v1": "#2e86de", "rag_v2": "#27ae60", "rag_qe": "#8172b2",
              "rag_hybrid": "#16a085", "rag_hc": "#c0392b", "rag_hm": "#2c3e50",
              "ablation": "#e17055"}
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=150)
    for i, g in enumerate(groups):
        vals = [stat[g][s][1] / max(1, stat[g][s][0]) for s in order]
        offsets = [v + (i - (len(groups) - 1) / 2) * width for v in x]
        bars = ax.bar(offsets, vals, width=width, label=SHORT_LABELS[g], color=colors[g])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{lb}\n(n={n})" for lb, n in zip(labels, n_per_source)], fontsize=9)
    ax.set_ylabel("拒答率")
    ax.set_title("各 RAG 组在评测数据源上的拒答率")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    out = FIG_DIR / "refusal_by_source.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_csv()
    outs = [plot_validation(), plot_validation_curve(), plot_groups(rows), plot_refusal_by_source()]
    for p in outs:
        print(f"[图] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
