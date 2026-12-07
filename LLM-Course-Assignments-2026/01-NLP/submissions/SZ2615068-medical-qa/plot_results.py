"""Rebuild report figures from the measured JSON outputs."""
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


if __name__=="__main__":
    plot()
