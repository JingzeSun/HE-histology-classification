"""Generate figures for results/TUTOR_CONSULTATION.tex.

Outputs:
  results/findings/tau_sweep_combined.png   — three-architecture LA τ sweep
  results/findings/per_class_ambiguity.png  — cross-model ambiguity bar chart
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIND = ROOT / "results" / "findings"


def plot_tau_sweep() -> None:
    sources = {
        "flat v2":   FIND / "la_flat_v2"    / "tau_sweep.csv",
        "stagewise": FIND / "la_stagewise"  / "tau_sweep.csv",
        "e2e v4":    FIND / "la_e2e_v4_aux" / "tau_sweep.csv",
    }
    colors = {"flat v2": "#1f77b4", "stagewise": "#2ca02c", "e2e v4": "#d62728"}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for label, path in sources.items():
        df = pd.read_csv(path)
        axL.plot(df["tau"], df["macro_f1_val"], "o-", color=colors[label], label=label, lw=2, ms=5)
        axR.plot(df["tau"], df["accuracy_val"], "o-", color=colors[label], label=label, lw=2, ms=5)

    e2e = pd.read_csv(sources["e2e v4"])
    best_tau = 0.25
    best_f1 = e2e.loc[e2e["tau"] == best_tau, "macro_f1_val"].iloc[0]
    best_acc = e2e.loc[e2e["tau"] == best_tau, "accuracy_val"].iloc[0]
    axL.scatter([best_tau], [best_f1], s=160, facecolors="none",
                edgecolors=colors["e2e v4"], lw=2.2, zorder=5)
    axR.scatter([best_tau], [best_acc], s=160, facecolors="none",
                edgecolors=colors["e2e v4"], lw=2.2, zorder=5)
    axL.annotate("e2e best τ=0.25\n(+0.9pp F1)", (best_tau, best_f1),
                 xytext=(0.55, 0.31), fontsize=8.5, color=colors["e2e v4"])
    axR.annotate("(−8.9pp acc)", (best_tau, best_acc),
                 xytext=(0.55, 0.50), fontsize=8.5, color=colors["e2e v4"])

    axL.set_xlabel("τ  (logit-adjustment strength)")
    axL.set_ylabel("Macro F1 (val)")
    axL.set_title("Macro F1 vs τ")
    axL.grid(alpha=0.3)
    axL.legend(loc="lower left", fontsize=9)

    axR.set_xlabel("τ  (logit-adjustment strength)")
    axR.set_ylabel("Accuracy (val)")
    axR.set_title("Accuracy vs τ")
    axR.grid(alpha=0.3)
    axR.legend(loc="lower left", fontsize=9)

    fig.suptitle("Logit-adjustment τ sweep — only e2e v4 has a usable trade-off region",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    out = FIND / "tau_sweep_combined.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def plot_per_class_ambiguity(source_dir: str | Path = "cross_model_agreement_test",
                              output_name: str = "per_class_ambiguity.png",
                              n_models: int = 3) -> None:
    csv_path = Path(source_dir)
    if not csv_path.is_absolute():
        csv_path = FIND / csv_path
    df = pd.read_csv(csv_path / "agreement_per_class.csv")
    df = df.sort_values("ambiguity_rate", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    same_pct  = df["all_same_wrong"]    / df["n"] * 100
    disagree_pct = df["all_disagree_wrong"] / df["n"] * 100
    correct_or_partial_pct = (df["all_correct"] + df["partial_agreement"]) / df["n"] * 100

    classes = df["class"].tolist()
    ax.barh(classes, correct_or_partial_pct, color="#9bcd9b", label="≥1 model correct")
    ax.barh(classes, same_pct, left=correct_or_partial_pct,
            color="#d62728", label=f"all {n_models} same wrong")
    ax.barh(classes, disagree_pct, left=correct_or_partial_pct + same_pct,
            color="#f4a582", label=f"all {n_models} disagree wrong")

    for i, (cls, n) in enumerate(zip(classes, df["n"])):
        ax.text(101, i, f"n={n}", va="center", fontsize=8, color="#555")

    ax.set_xlim(0, 115)
    ax.set_xlabel("Share of test cells (%)")
    ax.set_title("Cross-model agreement per class — minorities are universally unrecoverable")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.08), ncol=3, fontsize=9, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = FIND / output_name
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    plot_tau_sweep()
    plot_per_class_ambiguity()
