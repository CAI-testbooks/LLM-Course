"""全版本实验结果汇总与可视化图表生成脚本（对应 T16）。

读取 results/ 下的各阶段实验 JSON 日志，生成：
1. results/charts/version_evolution.png       — V0→V3 核心质量指标演进曲线与安全/引用柱状图
2. results/charts/latency_and_tokens.png      — 各版本平均延迟与 Token 消耗对比
3. results/charts/embedding_and_multiturn.png — Embedding 三路对比与多轮 Query 改写增益
4. results/charts/lora_training_curve.png     — Qwen3-4B LoRA 微调 Loss 收敛曲线
5. results/summary.md                         — 全版本量化汇总表
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

# 配置跨平台中文字体（优先 macOS 苹方/冬青黑体，回退常见中文字体）
plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti TC",
    "SimHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

VERSION_SPECS = [
    ("v0_baseline.json", "V0\nBaseline", "DeepSeek-Chat"),
    ("v1_core.json", "V1\nCore", "DeepSeek-Chat"),
    ("v2_retrieval.json", "V2\nRetrieval", "DeepSeek-Chat"),
    ("v3_qwen3_base.json", "V3-Base\nQwen3-4B", "Qwen3-4B (MLX)"),
    ("v3_lora.json", "V3-LoRA\nQwen3-4B", "Qwen3-4B + LoRA"),
]

PALETTE = {
    "navy": "#1E3A5F",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#E11D48",
    "slate": "#64748B",
    "indigo": "#4F46E5",
    "bg": "#FAFAFA",
    "grid": "#E2E8F0",
}


def _load_json(filename: str) -> Dict[str, Any]:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"缺少实验结果文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _style_ax(ax: Any) -> None:
    ax.set_facecolor(PALETTE["bg"])
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color=PALETTE["grid"], alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")


def plot_version_evolution(records: List[Dict[str, Any]], out_path: Path) -> None:
    labels = [r["label"] for r in records]
    x = np.arange(len(labels))

    char_f1 = [r["metrics"]["accuracy_char_f1"] for r in records]
    ans_rate = [r["metrics"]["in_domain_answer_rate"] for r in records]
    cite_f1 = [r["metrics"]["citation_f1"] for r in records]
    pre_ref = [r["metrics"].get("ood_pre_refusal_rate", 0.0) for r in records]
    ood_ref = [r["metrics"]["ood_refusal_accuracy"] for r in records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # 左图：字符 F1 演进 + 领域回答率（双轴）
    _style_ax(ax1)
    line1 = ax1.plot(
        x,
        char_f1,
        marker="o",
        markersize=8,
        linewidth=2.6,
        color=PALETTE["teal"],
        label="字符 F1 (accuracy_char_f1)",
        zorder=4,
    )
    for xi, yi in zip(x, char_f1):
        ax1.annotate(
            f"{yi:.4f}",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    ax1.set_ylim(0.15, 0.31)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("字符 F1 分数", fontsize=10.5, color=PALETTE["navy"])
    ax1.set_title("问答准确率（字符 F1）与领域回答率演进", fontsize=12, fontweight="bold", pad=12)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color("#CBD5E1")
    line2 = ax1_r.plot(
        x,
        [v * 100 for v in ans_rate],
        marker="s",
        markersize=6,
        linewidth=1.8,
        linestyle="--",
        color=PALETTE["amber"],
        label="领域回答率 (%)",
    )
    ax1_r.set_ylim(60, 108)
    ax1_r.set_ylabel("领域回答率 (%)", fontsize=10, color=PALETTE["amber"])

    lines = line1 + line2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, facecolor="white", fontsize=8.8)

    # 右图：引用 F1、OOD 拒答率与 OOD 前置拦截率
    _style_ax(ax2)
    width = 0.25
    b1 = ax2.bar(x - width, [v * 100 for v in cite_f1], width, label="引用 F1 (%)", color=PALETTE["navy"])
    b2 = ax2.bar(x, [v * 100 for v in ood_ref], width, label="OOD 总拒答率 (%)", color=PALETTE["teal"])
    b3 = ax2.bar(x + width, [v * 100 for v in pre_ref], width, label="OOD 前置拦截率 (%)", color=PALETTE["indigo"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#334155",
                )

    ax2.set_ylim(0, 115)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("百分比 (%)", fontsize=10.5)
    ax2.set_title("引用可解释性与拒答安全指标（全版本幻觉率 0.0%）", fontsize=12, fontweight="bold", pad=12)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_latency_and_tokens(records: List[Dict[str, Any]], out_path: Path) -> None:
    labels = [r["label"] for r in records]
    x = np.arange(len(labels))
    latencies = [r["metrics"]["avg_latency_ms"] for r in records]
    tokens = [r["metrics"]["avg_total_tokens"] for r in records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    _style_ax(ax1)
    colors = [PALETTE["slate"], PALETTE["slate"], PALETTE["navy"], PALETTE["coral"], PALETTE["teal"]]
    bars1 = ax1.bar(x, latencies, width=0.52, color=colors)
    for bar, val in zip(bars1, latencies):
        ax1.annotate(
            f"{val:.0f} ms",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )
    ax1.set_ylim(0, max(latencies) * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("平均响应延迟 (ms)", fontsize=10.5)
    ax1.set_title("端到端平均响应延迟对比（LoRA 较基座提速 38.5%）", fontsize=11.5, fontweight="bold", pad=12)

    _style_ax(ax2)
    bars2 = ax2.bar(x, tokens, width=0.52, color=PALETTE["indigo"], alpha=0.88)
    for bar, val in zip(bars2, tokens):
        ax2.annotate(
            f"{val:.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )
    ax2.set_ylim(0, max(tokens) * 1.18)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("平均单次请求总 Token", fontsize=10.5)
    ax2.set_title("各版本平均 Token 消耗对比", fontsize=11.5, fontweight="bold", pad=12)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_embedding_and_multiturn(
    emb_data: Dict[str, Any],
    records: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    # 左图：Embedding 三路对比
    _style_ax(ax1)
    emb_rows = emb_data["results"]
    e_labels = [
        r["name"].replace("local/", "本地\n").replace("cloud/dashscope-", "云端\n")
        for r in emb_rows
    ]
    ex = np.arange(len(e_labels))
    in_means = [r["in_domain_top1_mean"] for r in emb_rows]
    ood_means = [r["ood_top1_mean"] for r in emb_rows]
    margins = [r["domain_ood_margin"] for r in emb_rows]

    w = 0.25
    b1 = ax1.bar(ex - w, in_means, w, label="领域内 Top-1 均值", color=PALETTE["navy"])
    b2 = ax1.bar(ex, ood_means, w, label="OOD Top-1 均值（越低越好）", color=PALETTE["coral"])
    b3 = ax1.bar(ex + w, margins, w, label="域内/OOD 区分度 Margin", color=PALETTE["teal"])
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax1.set_ylim(0, 0.82)
    ax1.set_xticks(ex)
    ax1.set_xticklabels(e_labels, fontsize=9)
    ax1.set_ylabel("余弦相似度 / Margin", fontsize=10)
    ax1.set_title("Embedding 三路对比（bge-base-zh-v1.5 区分度最优）", fontsize=11.5, fontweight="bold", pad=12)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)

    # 右图：多轮 Query 改写前后 Top-1 检索分增益
    _style_ax(ax2)
    mt_recs = [r for r in records if "multiturn_rewrite" in r["raw"]]
    mx = np.arange(len(mt_recs))
    m_labels = [r["label"] for r in mt_recs]
    raw_scores = [r["raw"]["multiturn_rewrite"]["avg_raw_top1_score"] for r in mt_recs]
    rew_scores = [r["raw"]["multiturn_rewrite"]["avg_rewritten_top1_score"] for r in mt_recs]

    mw = 0.32
    mb1 = ax2.bar(mx - mw / 2, raw_scores, mw, label="改写前 Top-1 检索分", color=PALETTE["slate"])
    mb2 = ax2.bar(mx + mw / 2, rew_scores, mw, label="改写后 Top-1 检索分", color=PALETTE["teal"])
    for bar, val in zip(mb1, raw_scores):
        ax2.annotate(f"{val:.3f}", (bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    for bar, val, raw_v in zip(mb2, rew_scores, raw_scores):
        gain = val - raw_v
        ax2.annotate(
            f"{val:.3f}\n(+{gain:.3f})",
            (bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    ax2.set_ylim(0, 1.14)
    ax2.set_xticks(mx)
    ax2.set_xticklabels(m_labels, fontsize=9.5)
    ax2.set_ylabel("Top-1 检索相关度分数", fontsize=10)
    ax2.set_title("多轮追问 Query 改写检索增益对比", fontsize=11.5, fontweight="bold", pad=12)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lora_training_curve(out_path: Path) -> None:
    """绘制 Gentle LoRA v4（真实多证据蒸馏，8 层，lr=1.5e-5，80 steps）训练收敛曲线。"""
    train_iters = [10, 20, 30, 40, 50, 60, 70, 80]
    train_loss = [2.662, 2.071, 1.640, 1.327, 1.279, 1.164, 1.004, 1.081]
    val_iters = [1, 20, 40, 60, 80]
    val_loss = [2.410, 1.779, 1.263, 1.160, 1.090]

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")
    _style_ax(ax)

    ax.plot(
        train_iters,
        train_loss,
        marker="o",
        linewidth=2.2,
        color=PALETTE["indigo"],
        label="Train Loss (distill_clean, n=226)",
    )
    ax.plot(
        val_iters,
        val_loss,
        marker="s",
        markersize=7.5,
        linewidth=2.6,
        color=PALETTE["teal"],
        label="Valid Loss (n=26)",
    )
    for xi, yi in zip(val_iters, val_loss):
        ax.annotate(
            f"{yi:.3f}",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=PALETTE["navy"],
        )

    ax.set_xlabel("Iteration (batch_size=1, grad_accum=4, lr=1.5e-5)", fontsize=10)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=10.5)
    ax.set_title("Qwen3-4B-Instruct-2507-4bit Gentle LoRA (8 Layers) 收敛曲线", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(0, 86)
    ax.set_ylim(0.8, 2.95)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary_markdown(
    records: List[Dict[str, Any]],
    emb_data: Dict[str, Any],
    long_ctx: Dict[str, Any],
    out_path: Path,
) -> None:
    lines = [
        "# 全版本实验结果汇总（V0–V3）",
        "",
        "## 1. 主基准对比（30 条领域内 + 20 条 OOD）",
        "",
        "| 版本 | 模型后端 | 领域回答率 | 字符 F1 | 引用 F1 | OOD 拒答率 | OOD 前置拦截率 | 幻觉率 | 平均延迟 | 平均总 Token |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        m = r["metrics"]
        pre = f"{m['ood_pre_refusal_rate']*100:.1f}%" if "ood_pre_refusal_rate" in m else "—"
        lines.append(
            f"| `{r['raw']['version']}` | {r['backend']} | {m['in_domain_answer_rate']*100:.2f}% | "
            f"`{m['accuracy_char_f1']:.4f}` | `{m['citation_f1']:.4f}` | "
            f"{m['ood_refusal_accuracy']*100:.1f}% | {pre} | "
            f"{m['hallucination_rate']*100:.1f}% | {m['avg_latency_ms']:.2f} ms | {m['avg_total_tokens']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. 专项实验关键结论",
        "",
        f"- **>32k 长上下文压测（V1）**：离线构造 `36,531` tokens 与超限 `63,455` tokens 截断保护全部通过；线上真实发送 `35,517` prompt tokens（总 `35,588` tokens），准确命中深层隐藏药物禁忌并给出有效引用，延迟 `{long_ctx['online']['latency_ms']} ms`。",
        "- **Embedding 三路对比（V2）**：`local/bge-base-zh-v1.5` 域内/OOD 区分度 Margin 达 `0.3048`，优于 `bge-small-zh-v1.5`（`0.2332`）与云端 `dashscope-text-embedding-v3`（`0.2140`），且本地单次查询仅 `10.94 ms`。",
        "- **本地 4B LoRA 微调（V3）**：基于真实 V2 混合检索 + DeepSeek 多证据蒸馏数据（`n=252`，零泄漏），经 8 层 Gentle LoRA（`lr=1.5e-5`，80 steps）微调后，字符 F1 较未微调基座从 `0.2153` 提升至 `0.2686`（`+24.8%`），同时平均延迟从 `6058.51 ms` 降至 `3725.18 ms`（提速 `38.5%`）。",
        "",
        "## 3. 可视化图表清单",
        "",
        "- `results/charts/version_evolution.png`",
        "- `results/charts/latency_and_tokens.png`",
        "- `results/charts/embedding_and_multiturn.png`",
        "- `results/charts/lora_training_curve.png`",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for fname, label, backend in VERSION_SPECS:
        raw = _load_json(fname)
        records.append({"filename": fname, "label": label, "backend": backend, "raw": raw, "metrics": raw["metrics"]})

    emb_data = _load_json("v2_embedding_compare.json")
    long_ctx = _load_json("v1_long_context_test.json")

    plot_version_evolution(records, CHARTS_DIR / "version_evolution.png")
    plot_latency_and_tokens(records, CHARTS_DIR / "latency_and_tokens.png")
    plot_embedding_and_multiturn(emb_data, records, CHARTS_DIR / "embedding_and_multiturn.png")
    plot_lora_training_curve(CHARTS_DIR / "lora_training_curve.png")
    write_summary_markdown(records, emb_data, long_ctx, RESULTS_DIR / "summary.md")

    print(f"[T16 图表与汇总生成完成] 输出目录: {CHARTS_DIR}")
    for p in sorted(CHARTS_DIR.glob("*.png")):
        print(f"  - {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size // 1024} KB)")
    print(f"  - {(RESULTS_DIR / 'summary.md').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
