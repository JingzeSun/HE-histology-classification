"""Phikon ablation — spatial features on vs off.

Controlled comparison: same E2E + Phikon ViT-B/16 + LoRA + EMA recipe,
same spatial split, same held-out test set; the only variable is
whether the 5-dim spatial neighbour-features branch is wired up.

Numbers come straight from the existing eval summaries:
    results/e2e/phikon_v7_full_ema_test/evaluation_summary.txt           (spatial)
    results/e2e/phikon_v7_full_nospatial_ema_test/evaluation_summary.txt (no spatial)

Output: results/findings/phikon_spatial_ablation.png — 2-panel:
    left  : aggregate metrics (acc, lineage F1, subtype F1, lin-acc, sub-acc)
    right : per-class subtype F1 delta (spatial − nospatial), coloured by lineage
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "findings" / "phikon_spatial_ablation.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2",
    "T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2",
    "Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Perivascular-Like", "Stromal",
]
LINEAGE_OF = ["Tumour"] * 4 + ["Immune"] * 4 + ["Stromal"] * 5
LINEAGE_COLOUR = {"Tumour": "#d62728", "Immune": "#1f77b4", "Stromal": "#2ca02c"}

NOSPATIAL = {
    "hier_acc":   0.5878,
    "lineage_f1": 0.6731,
    "subtype_f1": 0.2923,
    "lineage_acc": 0.7337,
    "subtype_acc": 0.6276,
    # f1_per_class (CLASSES order)
    "per_class_f1": [
        0.7641, 0.0482, 0.6605, 0.6859,
        0.4160, 0.0035, 0.0197, 0.0091,
        0.0760, 0.2686, 0.1745, 0.0165, 0.6578,
    ],
}
SPATIAL = {
    "hier_acc":   0.6107,
    "lineage_f1": 0.6937,
    "subtype_f1": 0.3067,
    "lineage_acc": 0.7470,
    "subtype_acc": 0.6528,
    "per_class_f1": [
        0.7818, 0.0181, 0.6794, 0.6952,
        0.4749, 0.0035, 0.0067, 0.0000,
        0.1389, 0.2456, 0.2121, 0.0455, 0.6859,
    ],
}

NOSPATIAL_COLOUR = "#bbbbbb"
SPATIAL_COLOUR   = "#1f77b4"


def panel_aggregate(ax) -> None:
    metrics = [
        ("hier_acc",   "Hier. acc"),
        ("lineage_f1", "Lineage F1"),
        ("subtype_f1", "Subtype F1"),
        ("lineage_acc", "Lineage acc"),
        ("subtype_acc", "Subtype acc"),
    ]
    x = np.arange(len(metrics))
    w = 0.36
    no_vals = [NOSPATIAL[k] for k, _ in metrics]
    sp_vals = [SPATIAL[k] for k, _ in metrics]

    b1 = ax.bar(x - w / 2, no_vals, width=w, color=NOSPATIAL_COLOUR,
                label="no spatial features")
    b2 = ax.bar(x + w / 2, sp_vals, width=w, color=SPATIAL_COLOUR,
                label="+ 5-dim spatial features")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012,
                    f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)

    # Annotate the delta above each metric.
    for xi, no_v, sp_v in zip(x, no_vals, sp_vals):
        d = sp_v - no_v
        sign = "+" if d >= 0 else "−"
        ax.text(xi, max(no_v, sp_v) + 0.06,
                f"Δ {sign}{abs(d) * 100:.2f} pp",
                ha="center", va="bottom", fontsize=8.5,
                fontweight="bold", color="#444")

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=9.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score (test split)")
    ax.set_title("Aggregate — spatial features add a small "
                 "but consistent gain on every metric")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, frameon=True)


def panel_per_class_delta(ax) -> None:
    deltas = np.array(SPATIAL["per_class_f1"]) - np.array(NOSPATIAL["per_class_f1"])
    n = len(CLASSES)
    y = np.arange(n)
    colours = [LINEAGE_COLOUR[LINEAGE_OF[i]] for i in range(n)]
    bars = ax.barh(y, deltas, color=colours, edgecolor="white", linewidth=0.6)

    for bar, d, no_v, sp_v in zip(bars, deltas, NOSPATIAL["per_class_f1"], SPATIAL["per_class_f1"]):
        sign = "+" if d >= 0 else "−"
        offset = 0.004 if d >= 0 else -0.004
        ha = "left" if d >= 0 else "right"
        ax.text(bar.get_width() + offset, bar.get_y() + bar.get_height() / 2,
                f"{sign}{abs(d):.3f}  ({no_v:.2f}→{sp_v:.2f})",
                va="center", ha=ha, fontsize=8, color="#444")

    ax.set_yticks(y)
    ax.set_yticklabels(CLASSES, fontsize=9)
    for tick, idx in zip(ax.get_yticklabels(), range(n)):
        tick.set_color(LINEAGE_COLOUR[LINEAGE_OF[idx]])
    ax.invert_yaxis()
    ax.axvline(0, color="#333", linewidth=0.7, linestyle="--")
    ax.set_xlim(-0.10, 0.13)
    ax.set_xlabel("Δ Subtype F1  (spatial − no spatial)")
    ax.set_title("Per-class — biggest gains on context-y classes "
                 "(T_Cells, Endothelial, Stromal);\n"
                 "minorities mostly unmoved or slightly worse "
                 "(Tumour=red, Immune=blue, Stromal=green)")
    ax.grid(axis="x", alpha=0.3)


def main() -> None:
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 6.8),
                                   gridspec_kw={"width_ratios": [1.0, 1.4]})
    panel_aggregate(axL)
    panel_per_class_delta(axR)

    fig.suptitle(
        "Phikon spatial-feature ablation — same checkpoint recipe, "
        "the 5-dim neighbour features are the only variable",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
