"""Plot only recorded metrics; no simulated scores or training losses."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from medical_rag.io import resolve_path, sha256_file, utc_now, write_json


def load(folder):
    return json.loads(resolve_path(f"artifacts/{folder}/metrics.json").read_text(encoding="utf-8"))


def main() -> None:
    output = resolve_path("artifacts/figures")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    retrieval = [("LSA", "retrieval_lsa", "#777777"), ("BGE dense", "retrieval_bge_dense", "#0072B2"), ("BGE tuned", "retrieval_bge_tuned", "#D55E00")]
    ks = [1, 3, 5, 10, 20]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for label, folder, color in retrieval:
        metrics = load(folder)
        for ax, key, title in zip(axes, ["hit", "recall"], ["Hit@K (any correct answer)", "Recall@K (all correct answers)"]):
            ax.plot(ks, [metrics[f"{key}_at_{k}"] for k in ks], marker="o", color=color, label=label)
            ax.set(title=title, xlabel="K", ylabel="Proportion", ylim=(0, 1.03), xticks=ks)
            ax.grid(alpha=0.2)
    axes[0].legend(loc="lower right")
    fig.suptitle("cMedQA2 candidate answer selection · fixed test subset n=128")
    fig.savefig(output / "retrieval_curves.png", dpi=200)
    plt.close(fig)

    folders = ["qa_baseline", "qa_optimized", "qa_source_v2", "qa_source_v3"]
    values = [load(folder) for folder in folders]
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    for key, label, color in [("accuracy", "Functional accuracy (40)", "#0072B2"), ("citation_f1_answerable", "Citation F1 (30 answerable)", "#D55E00"), ("refusal_accuracy", "Refusal accuracy (10)", "#009E73"), ("answer_coverage", "Answer coverage (40)", "#CC79A7")]:
        ax.plot(range(4), [item[key] for item in values], marker="o", label=label, color=color)
    ax.set(xticks=range(4), xticklabels=["Free generation", "Selection v1", "Selection v2", "Selection v3"], ylim=(0, 1.08), ylabel="Proportion", title="Development iterations on author-constructed functional suite")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(output / "qa_iterations.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    tuning = json.loads(resolve_path("artifacts/dev_tuning.json").read_text(encoding="utf-8"))
    for rrf, color in [(10, "#0072B2"), (30, "#D55E00"), (60, "#009E73")]:
        trials = [row for row in tuning["trials"] if row["rrf_k"] == rrf]
        ax.plot([row["bm25_weight"] for row in trials], [row["accuracy_at_1"] for row in trials], marker="o", label=f"RRF k={rrf}", color=color)
    ax.set(xlabel="BM25 weight", ylabel="Accuracy@1", title="cMedQA2 development-only retrieval tuning (n=64)", ylim=(0.45, 0.75))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(output / "dev_tuning.png", dpi=200)
    plt.close(fig)
    write_json(output / "manifest.json", {"generated_at": utc_now(), "inputs": {folder: sha256_file(resolve_path(f"artifacts/{folder}/metrics.json")) for folder in [*(row[1] for row in retrieval), *folders]}, "scope": "Measured retrieval and functional-suite curves only; iteration curves are development results, not a blind test or training loss."})
    print("Generated 3 figures from measured metrics:", output)


if __name__ == "__main__":
    main()
