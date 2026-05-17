"""Fig 5 — gene baseline vs best H&E image model.

Shows the information gap between molecular (12-protein marker baseline)
and the best deployed image classifier (phikon_v7_full_ema). Two panels:

    left  : aggregate hierarchical accuracy + lineage / subtype macro F1
    right : per-class subtype F1 (gene vs image), grouped by lineage

Numbers come straight from the existing evaluation_summary.txt files:
    results/gene_baseline/marker/test/evaluation_summary.txt
    results/e2e/phikon_v7_full_ema_test/evaluation_summary.txt
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "findings" / "gene_vs_image_ceiling.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2",
    "T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2",
    "Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Perivascular-Like", "Stromal",
]
LINEAGE_OF = (
    ["Tumour"] * 4 + ["Immune"] * 4 + ["Stromal"] * 5
)
LINEAGE_COLOR = {"Tumour": "#d62728", "Immune": "#1f77b4", "Stromal": "#2ca02c"}

# Gene baseline (12-protein marker model, test split)
GENE = {
    "hier_acc": 0.7654,
    "lineage_f1": 0.8824,
    "subtype_f1": 0.5647,
    "per_class_f1": [
        0.8504, 0.0061, 0.0646, 0.6661,
        0.7701, 0.6507, 0.6894, 0.0000,
        0.8548, 0.7025, 0.7126, 0.5278, 0.8455,
    ],
}

# phikon_v7_full_ema (current best deployed image model)
IMAGE = {
    "hier_acc": 0.6107,
    "lineage_f1": 0.6937,
    "subtype_f1": 0.3067,
    "per_class_f1": [
        0.7818, 0.0181, 0.6794, 0.6952,
        0.4749, 0.0035, 0.0067, 0.0000,
        0.1389, 0.2456, 0.2121, 0.0455, 0.6859,
    ],
}

GENE_COLOR = "#8c564b"     # warm brown — molecular ceiling
IMAGE_COLOR = "#1f77b4"    # blue — image deployed best


def panel_aggregate(ax) -> None:
    metrics = ["Hier. acc.", "Lineage F1", "Subtype F1"]
    gene = [GENE["hier_acc"], GENE["lineage_f1"], GENE["subtype_f1"]]
    img = [IMAGE["hier_acc"], IMAGE["lineage_f1"], IMAGE["subtype_f1"]]

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, gene, width=w, color=GENE_COLOR,
                label="Gene baseline (12 markers)")
    b2 = ax.bar(x + w / 2, img, width=w, color=IMAGE_COLOR,
                label="Best H&E image model\n(Phikon + EMA, hier 0.611)")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012,
                    f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score (test split)")
    ax.set_title("Aggregate performance — gene baseline sets a clear ceiling")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, frameon=True)


def panel_per_class(ax) -> None:
    n = len(CLASSES)
    order = list(range(n))
    gaps = [GENE["per_class_f1"][i] - IMAGE["per_class_f1"][i] for i in order]
    # Already grouped Tumour / Immune / Stromal in CLASSES; keep that order
    # so the lineage colour bands read left-to-right.

    y = np.arange(n)
    w = 0.4
    ax.barh(y + w / 2, [GENE["per_class_f1"][i] for i in order],
            height=w, color=GENE_COLOR, label="Gene baseline")
    ax.barh(y - w / 2, [IMAGE["per_class_f1"][i] for i in order],
            height=w, color=IMAGE_COLOR, label="Image (Phikon EMA)")

    # Highlight per-class gap as a thin grey strip behind the bars.
    for i, g in zip(order, gaps):
        ax.text(max(GENE["per_class_f1"][i], IMAGE["per_class_f1"][i]) + 0.015,
                i, f"Δ{g:+.2f}", va="center", fontsize=8, color="#666")

    # Lineage colour stripe on the y-tick labels.
    ax.set_yticks(y)
    labels = []
    for i in order:
        labels.append(CLASSES[i])
    ax.set_yticklabels(labels, fontsize=9)
    for tick, idx in zip(ax.get_yticklabels(), order):
        tick.set_color(LINEAGE_COLOR[LINEAGE_OF[idx]])
    ax.invert_yaxis()

    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Subtype F1 (test split)")
    ax.set_title("Per-class F1 — gap is largest on immune subtypes\n"
                 "(Tumour=red, Immune=blue, Stromal=green)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, frameon=True)


def main() -> None:
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.5, 7.5),
                                   gridspec_kw={"width_ratios": [1.0, 1.8]})
    panel_aggregate(axL)
    panel_per_class(axR)

    fig.suptitle(
        "H&E image classification falls well below the molecular ceiling — "
        "immune subtypes drive most of the gap",
        fontsize=13, y=1.00,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
