"""Fig 2 — Four-model side-by-side comparison.

Compares four deployment-grade variants on hier-acc, lineage F1, subtype
F1, and ECE:

    1. Flat ViT v2          — baseline (ImageNet ViT, no hierarchy, no spatial)
    2. Stagewise 8-L1       — final hierarchical ResNet18 ensemble
    3. Phikon + EMA         — pathology-SSL foundation backbone
    4. Gene baseline        — 12-protein molecular ceiling

Numbers come from each model's evaluation_summary.txt and are
hard-coded here to avoid re-running evals on every plot regeneration.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "findings" / "model_comparison.png"
OUT.parent.mkdir(parents=True, exist_ok=True)


MODELS = [
    {
        # Same backbone, spatial features, TTA as the stagewise track —
        # the controlled flat baseline. Numbers from
        # results/flat/resnet_spatial_baseline/evaluation_summary.txt
        # (macro-F1 selection).
        "label": "Flat ResNet18\n+ spatial (macro-F1)",
        "color": "#888888",
        "hier_acc": 0.5849,
        "lineage_f1": 0.6996,
        "subtype_f1": 0.3587,
        "ece": 0.0476,
    },
    {
        "label": "Stagewise\nResNet18 8-L1",
        "color": "#ff7f0e",
        "hier_acc": 0.6148,
        "lineage_f1": 0.7226,
        "subtype_f1": 0.3105,
        "ece": 0.0246,
    },
    {
        "label": "Phikon\n(SSL) + EMA",
        "color": "#1f77b4",
        "hier_acc": 0.6107,
        "lineage_f1": 0.6937,
        "subtype_f1": 0.3067,
        "ece": 0.0050,
    },
    {
        "label": "Gene baseline\n(12 markers)",
        "color": "#8c564b",
        "hier_acc": 0.7654,
        "lineage_f1": 0.8824,
        "subtype_f1": 0.5647,
        "ece": 0.1372,
    },
]


PANELS = [
    ("hier_acc",   "Hierarchical accuracy",        (0, 1.0),  False),
    ("lineage_f1", "Lineage macro F1",             (0, 1.0),  False),
    ("subtype_f1", "Subtype macro F1",             (0, 0.7),  False),
    ("ece",        "ECE  (lower = better)",        (0, 0.16), True),
]


def _bar_panel(ax, key: str, title: str, ylim: tuple[float, float], is_ece: bool) -> None:
    x = np.arange(len(MODELS))
    vals = [m[key] for m in MODELS]
    colors = [m["color"] for m in MODELS]
    bars = ax.bar(x, vals, color=colors, width=0.7, edgecolor="white")

    # Highlight the best (or lowest for ECE) image-only model with an outline.
    image_idx = [i for i, m in enumerate(MODELS) if "Gene" not in m["label"]]
    if is_ece:
        best_img = min(image_idx, key=lambda i: MODELS[i]["ece"])
    else:
        best_img = max(image_idx, key=lambda i: MODELS[i][key])
    bars[best_img].set_edgecolor("#222")
    bars[best_img].set_linewidth(1.8)

    # Annotate values.
    pad = (ylim[1] - ylim[0]) * 0.02
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + pad,
                f"{v:.3f}" if is_ece else f"{v:.2f}",
                ha="center", va="bottom", fontsize=9,
                fontweight="bold" if bar is bars[best_img] else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in MODELS], fontsize=8.5)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def main() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, (key, title, ylim, is_ece) in zip(axes, PANELS):
        _bar_panel(ax, key, title, ylim, is_ece)

    fig.suptitle(
        "Test-set comparison — same backbone (ResNet18) + same spatial split: "
        "hierarchy adds +3 pp acc over flat; molecular ceiling sits +15 pp above image best",
        fontsize=12.5, y=1.04,
    )
    # Footnote-style note for the gene-baseline split difference.
    fig.text(
        0.5, -0.04,
        "Image models: 20,142-cell spatial test split.   "
        "Gene baseline: 15,484-cell test split on the same schema (different filtering).   "
        "Black outline = best image model on that metric.",
        ha="center", fontsize=8.5, color="#444",
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
