"""Rebuild report figures from the measured JSON outputs."""
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from corpus import RESULTS


def read(name):
    return json.loads((RESULTS/name).read_text(encoding="utf-8"))


def plot():
    benchmark=read("cmedqa.json")
    dialogues=read("dialogues.json")["metrics"]
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.7),layout="constrained")
    colors=("#637887","#19725f")
    for (name,values),color,label in zip(benchmark["metrics"].items(),colors,["Character TF","1–2 gram TF-IDF"]):
        ranks=values["hit_at_k"]
        axes[0].plot([int(k) for k in ranks],[100*v for v in ranks.values()],"o-",color=color,label=label)
    axes[0].set(xlabel="Candidates retained (k)",ylabel="Hit rate (%)",title=f"cMedQA2 · {benchmark['n']} held-out questions",xticks=[1,3,5,10])
    for i,(version,color) in enumerate(zip(["baseline","optimized"],colors)):
        metrics=dialogues[version]
        vals=[100*metrics[k] for k in ["accuracy","citation_f1","hallucination_proxy"]]
        bars=axes[1].bar([x+(i-.5)*.36 for x in range(3)],vals,.36,color=color,label=version.capitalize())
        axes[1].bar_label(bars,fmt="%.1f",fontsize=8)
    axes[1].set(xticks=[0,1,2],xticklabels=["Accuracy","Cite F1","Unsupported¹"],ylabel="Percent",title=f"Medical QA · {dialogues['optimized']['n']} held-out cases")
    for ax in axes:
        ax.set_ylim(0,105)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.17)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right" if ax is axes[1] else "upper left",fontsize=8)
    fig.text(.65,-.045,"¹ Lower is better.",fontsize=8)
    fig.savefig(RESULTS/"comparison.png",dpi=180,bbox_inches="tight")


def plot_iteration():
    old, new = read("iteration-before.json"), read("iteration-after.json")
    benchmarks = [read("cmedqa.json"), read("cmedqa-expanded.json")]
    assert benchmarks[0]["question_ids"] == benchmarks[1]["question_ids"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained")
    for i, (run, bench, label, color) in enumerate(zip(
            [old, new], benchmarks, ["Previous", "Expanded"], ["#72849a", "#126b59"])):
        dev, extra = [run[k]["metrics"] for k in ("conversations", "transfer")]
        values = [m["correct"] / m["n"] for m in (dev, extra)]
        values += [extra["followups_correct"] / extra["followups"], extra["citation_f1"]]
        bars = left.bar([x + (i - .5) * .36 for x in range(4)],
                        [100 * value for value in values], .36, color=color, label=label)
        left.bar_label(bars, fmt="%.1f", fontsize=9)
        ranks = bench["metrics"]["tfidf_1_2gram"]["hit_at_k"]
        right.plot([int(k) for k in ranks], [100 * v for v in ranks.values()],
                   "o-" if i else "s--", color=color, label=label, linewidth=2)
    left.set(xticks=range(4), xticklabels=["Dev\n60 turns", "New\n24 turns",
             "New follow-ups\n18 turns", "New\ncitation F1"], ylim=(0, 115),
             title="Dialogue accuracy and citation F1", ylabel="Percent")
    right.set(xticks=[1, 3, 5, 10], ylim=(50, 85), xlabel="Candidates retained (k)",
              ylabel="Hit rate (%)", title="cMedQA2 · Same 100 test questions")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right" if ax is left else "lower right", fontsize=9)
    fig.savefig(RESULTS / "iteration-comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_followups():
    previous, current = read("iteration-before.json"), read("iteration-final.json")
    fig, ax = plt.subplots(figsize=(8.2, 3.6), layout="constrained")
    for i, (run, label, color) in enumerate([
            (previous, "Original", "#72849a"), (current, "Current", "#126b59")]):
        metrics = run["additional"]["metrics"]
        values = [metrics["correct"] / metrics["n"],
                  metrics["followups_correct"] / metrics["followups"], metrics["citation_f1"]]
        bars = ax.barh([x + (.5 - i) * .3 for x in range(3)],
                       [value * 100 for value in values], .3, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set(yticks=[0, 1, 2], yticklabels=["All turns (20)", "Follow-ups (15)", "Citation F1"],
           xticks=range(0, 101, 20), xlim=(0, 111), xlabel="Percent",
           title="Five conversations · Matched replay")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False)
    fig.savefig(RESULTS / "iteration-followups.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration", action="store_true", help="Plot the expansion versus the previous release")
    if parser.parse_args().iteration:
        plot_iteration()
        plot_followups()
    else:
        plot()
