"""Fig 2 — Five-model side-by-side comparison.

Compares the deployment-grade variants on hier-acc, lineage F1, subtype
F1, and ECE, anchored by a pixel-level floor and a molecular ceiling:

    0. Pixel LogReg         — flat 32x32 RGB pixels (no learned vision; floor)
    1. Flat ViT v2          — baseline (ImageNet ViT, no hierarchy, no spatial)
    2. Stagewise 8-L1       — final hierarchical ResNet18 ensemble
    3. Phikon + EMA         — pathology-SSL foundation backbone
    4. Gene baseline        — 12-protein molecular ceiling

The three core metrics (hier acc, lineage F1, subtype F1) are read at
runtime from each model's committed result file under results/ so the
figure reproduces directly from saved data. ECE is not stored in the
.txt summaries (it comes from the reliability step), so it is carried as
a documented constant per model — except the pixel baseline, whose JSON
does record ECE. If a result file is missing (e.g. a partial checkout),
the script falls back to the last-known constant and warns, so the
one-click figure build never hard-fails.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _eval_io import read_eval_summary, read_flat_summary, read_pixel_summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "findings" / "model_comparison.png"
OUT.parent.mkdir(parents=True, exist_ok=True)
# Mirror the figure into the LaTeX include path so Overleaf picks it up
# without a manual copy step. latex_template/ is gitignored, local-only.
LATEX_FIG = ROOT / "latex_template" / "figures" / "fig2_model_comparison.png"

_SUMMARY = "evaluation_summary.txt"


# Each entry points at the committed result file the 3 core metrics are
# parsed from; `ece` is the calibration constant (not in the .txt summaries)
# and `fallback` is the last-known value used only if the file is absent.
_SPEC = [
    {
        "label": "Pixel\nLogReg", "color": "#bbbbbb",
        "kind": "pixel",
        "path": RESULTS / "pixel_baseline_32" / "summary.json",
        "ece": 0.0425,  # test.ece_lineage in the same JSON (read when present)
        "fallback": {"hier_acc": 0.3875, "lineage_f1": 0.4762, "subtype_f1": 0.1251},
    },
    {
        "label": "Flat\nResNet18", "color": "#888888",
        "kind": "flat",
        "path": RESULTS / "flat" / "resnet_spatial_baseline" / _SUMMARY,
        "ece": 0.0476,
        "fallback": {"hier_acc": 0.5849, "lineage_f1": 0.6996, "subtype_f1": 0.3587},
    },
    {
        "label": "Stagewise\n8-L1", "color": "#ff7f0e",
        "kind": "txt",
        "path": RESULTS / "stagewise" / "C_l2_l1_multiseed_shape_seeds_4101_4102_4103_v2" / _SUMMARY,
        "ece": 0.0246,
        "fallback": {"hier_acc": 0.6148, "lineage_f1": 0.7226, "subtype_f1": 0.3105},
    },
    {
        "label": "Phikon\n+EMA", "color": "#1f77b4",
        "kind": "txt",
        "path": RESULTS / "e2e" / "phikon_v7_full_ema_test" / _SUMMARY,
        "ece": 0.0050,
        "fallback": {"hier_acc": 0.6107, "lineage_f1": 0.6937, "subtype_f1": 0.3067},
    },
    {
        "label": "Gene MLP\n(12 markers)", "color": "#8c564b",
        "kind": "txt",
        "path": RESULTS / "gene_baseline" / "marker" / "test" / _SUMMARY,
        "ece": 0.1372,
        "fallback": {"hier_acc": 0.7654, "lineage_f1": 0.8824, "subtype_f1": 0.5647},
    },
]


def _load_models() -> list[dict]:
    models = []
    print("Reading model metrics from committed result files:")
    for spec in _SPEC:
        path, ece = spec["path"], spec["ece"]
        try:
            if spec["kind"] == "pixel":
                m = read_pixel_summary(path)
                ece = m.get("ece") or ece
            elif spec["kind"] == "flat":
                m = read_flat_summary(path)
                ece = m.get("ece") or ece
            else:
                m = read_eval_summary(path)
            src = path.relative_to(ROOT)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            m = dict(spec["fallback"])
            src = f"FALLBACK constant ({type(exc).__name__}: {path.name} unreadable)"
        label = spec["label"].replace("\n", " ")
        print(f"  {label:22s} <- {src}")
        models.append({
            "label": spec["label"], "color": spec["color"],
            "hier_acc": m["hier_acc"], "lineage_f1": m["lineage_f1"],
            "subtype_f1": m["subtype_f1"], "ece": ece,
        })
    return models


MODELS = _load_models()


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
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    for ax, (key, title, ylim, is_ece) in zip(axes, PANELS):
        _bar_panel(ax, key, title, ylim, is_ece)

    fig.suptitle(
        "Test-set comparison: pixel floor (0.39 hier acc) "
        "→ learned-vision band (~0.61) → molecular ceiling (0.77). "
        "Modality jump (+16 pp) dominates architecture jump (+3 pp).",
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
    if LATEX_FIG.parent.exists():
        shutil.copyfile(OUT, LATEX_FIG)
        print(f"mirrored to {LATEX_FIG}")


if __name__ == "__main__":
    main()
