"""Regenerate Figure 1 (hierarchical-pipeline flowchart) reproducibly.

Replaces the previously hand-drawn fig1_hierarchical_pipeline.png, which
carried stale / incorrect labels:
  * "14 cell types"  -> 13 (CD4+/CD8+ T cells merged into a single T_Cells class)
  * stale metrics "Subtype F1 = 0.336" and "Hier acc = 0.559"
  * "Interactive Shiny app" -> the deployed app is Streamlit

Routing is strictly orthogonal (right-angle), using horizontal "bus" lines for
one-to-many branches and many-to-one merges, to match the original diagram.

Output: latex_template/figures/fig1_hierarchical_pipeline.png
Run:    python scripts/plot_pipeline_figure.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
# Canonical output lives under results/ (committed, repo-portable); also
# mirrored into latex_template/figures/ for Overleaf when that dir exists.
OUT = ROOT / "results" / "findings" / "fig1_hierarchical_pipeline.png"
LATEX_FIG = ROOT / "latex_template" / "figures" / "fig1_hierarchical_pipeline.png"

LINE = "#9aa0a6"          # connector grey

# ---- palette (fill, edge, text) -------------------------------------------
BLUE_L   = ("#dbeafe", "#3b82f6", "#1e3a8a")
GREY_L   = ("#eceef1", "#9ca3af", "#374151")
PURPLE_L = ("#ede9fe", "#8b5cf6", "#5b21b6")
CORAL_F  = ("#ef6a5a", "#d1462f", "#ffffff")
GREEN_F  = ("#16a34a", "#0f7a37", "#ffffff")
AMBER_F  = ("#f0a022", "#c97f12", "#ffffff")
GREEN_L  = ("#bbf7d0", "#22c55e", "#14532d")

XL, XC, XR = 20, 50, 80          # column centres
HH = 4.2                         # box half-height

# key: (x, y, title, subtitle, palette, width)
BOXES = {
    "he":    (XC, 152, "H & E Cell Images",        "13 cell types",                       BLUE_L,   34),
    "prep":  (XC, 137, "Data Preparation",         "Resize · augment · split 70/15/15 · class weight", GREY_L, 44),
    "appr":  (XC, 122, "Classification approach?",  "Flat · Hierarchical",                PURPLE_L, 34),
    "flat":  (XL, 105, "Flat ViT classifier",       "13 classes directly",                CORAL_F,  30),
    "hier":  (XR, 105, "Hierarchical pipeline",     "E2E / Stagewise ViT",                PURPLE_L, 30),
    "fpred": (XL, 90,  "Prediction",                "Subtype F1 = 0.36",                  CORAL_F,  30),
    "lin":   (XR, 90,  "Level 1 – Lineage",     "Tumour · Immune · Stromal",  PURPLE_L, 30),
    "tum":   (XL, 72,  "Tumour L2",                 "4 subtypes",                         CORAL_F,  26),
    "imm":   (XC, 72,  "Immune L2",                 "4 subtypes",                         GREEN_F,  26),
    "str":   (XR, 72,  "Stromal L2",                "5 subtypes",                         AMBER_F,  26),
    "hpred": (XR, 56,  "Prediction",                "Hier acc = 0.61",                    PURPLE_L, 30),
    "eval":  (XC, 40,  "Model Evaluation",          "F1 · hier acc · cross-model agreement", BLUE_L, 44),
    "pca":   (XL, 24,  "PCA/UMAP",                  "Immune separability",                GREEN_F,  26),
    "irr":   (XC, 24,  "30% irreducible",           "cross-model agreement",              CORAL_F,  26),
    "gene":  (XR, 24,  "Gene baseline",             "76.5% hier acc ceiling",             GREEN_L,  26),
    "app":   (XC, 8,   "Interactive Streamlit app", "upload · predict · explore",         PURPLE_L, 34),
}


def cx(k):  return BOXES[k][0]
def cy(k):  return BOXES[k][1]
def hw(k):  return BOXES[k][5] / 2
def top(k):    return (cx(k), cy(k) + HH)
def bottom(k): return (cx(k), cy(k) - HH)
def left(k):   return (cx(k) - hw(k), cy(k))
def right(k):  return (cx(k) + hw(k), cy(k))


def draw_box(ax, k):
    x, y, title, sub, pal, w = BOXES[k]
    fill, edge, txt = pal
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - HH), w, 2 * HH,
        boxstyle="round,pad=0,rounding_size=2.2",
        linewidth=1.6, edgecolor=edge, facecolor=fill, zorder=2))
    ax.text(x, y + 1.2, title, ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=txt, zorder=3)
    ax.text(x, y - 1.9, sub, ha="center", va="center",
            fontsize=7.8, color=txt, zorder=3)


def polyline(ax, pts, dashed=False):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=LINE, lw=1.3, zorder=1,
            solid_capstyle="round", solid_joinstyle="round",
            linestyle=(0, (4, 3)) if dashed else "solid")


def head(ax, p_from, p_to, size=2.0):
    p_from = np.asarray(p_from, float)
    p_to = np.asarray(p_to, float)
    d = p_to - p_from
    n = np.linalg.norm(d)
    if n == 0:
        return
    d /= n
    perp = np.array([-d[1], d[0]])
    base = p_to - d * size
    tri = [p_to, base + perp * size * 0.5, base - perp * size * 0.5]
    ax.add_patch(Polygon(tri, closed=True, facecolor=LINE, edgecolor=LINE, zorder=4))


def vlink(ax, src_bottom, dst_top):
    """Straight vertical connector with arrowhead into dst."""
    p0, p1 = src_bottom, dst_top
    polyline(ax, [p0, p1])
    head(ax, p0, p1)


def branch(ax, src_bottom, dst_tops, bus_y):
    """One source fanning out to several targets via a horizontal bus."""
    sx, sy = src_bottom
    xs = [p[0] for p in dst_tops] + [sx]
    polyline(ax, [(sx, sy), (sx, bus_y)])                 # drop to bus
    polyline(ax, [(min(xs), bus_y), (max(xs), bus_y)])    # the bus
    for (tx, ty) in dst_tops:                             # drops into targets
        polyline(ax, [(tx, bus_y), (tx, ty)])
        head(ax, (tx, bus_y), (tx, ty))


def merge(ax, src_bottoms, dst_top, bus_y):
    """Several sources collected onto a bus, then into one target."""
    tx, ty = dst_top
    xs = [p[0] for p in src_bottoms] + [tx]
    for (sx, sy) in src_bottoms:
        polyline(ax, [(sx, sy), (sx, bus_y)])
    polyline(ax, [(min(xs), bus_y), (max(xs), bus_y)])
    polyline(ax, [(tx, bus_y), (tx, ty)])
    head(ax, (tx, bus_y), (tx, ty))


def elbow(ax, p0, corner, p1):
    """Two-segment right-angle link, arrowhead into p1."""
    polyline(ax, [p0, corner, p1])
    head(ax, corner, p1)


def main():
    fig, ax = plt.subplots(figsize=(7.2, 11.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(2, 158)
    ax.axis("off")

    for k in BOXES:
        draw_box(ax, k)

    # spine
    vlink(ax, bottom("he"),   top("prep"))
    vlink(ax, bottom("prep"), top("appr"))

    # classification approach -> flat / hierarchical
    branch(ax, bottom("appr"), [top("flat"), top("hier")], bus_y=114)

    # the two model branches
    vlink(ax, bottom("flat"), top("fpred"))
    vlink(ax, bottom("hier"), top("lin"))

    # lineage -> three L2 heads
    branch(ax, bottom("lin"), [top("tum"), top("imm"), top("str")], bus_y=81)

    # three L2 heads -> hierarchical prediction (collected then right into hpred)
    merge(ax, [bottom("tum"), bottom("imm"), bottom("str")], top("hpred"), bus_y=64)

    # hierarchical prediction -> model evaluation (down, then left into right edge)
    elbow(ax, bottom("hpred"), (cx("hpred"), cy("eval")), right("eval"))

    # flat prediction -> model evaluation (dashed loop down the left margin)
    fx, fy = bottom("fpred")
    lx, ly = left("eval")
    polyline(ax, [(fx, fy), (fx, 48), (10, 48), (10, cy("eval")), (lx, cy("eval"))], dashed=True)
    head(ax, (10, cy("eval")), (lx, cy("eval")))

    # evaluation -> three analyses
    branch(ax, bottom("eval"), [top("pca"), top("irr"), top("gene")], bus_y=31)

    # analyses -> app
    merge(ax, [bottom("pca"), bottom("irr"), bottom("gene")], top("app"), bus_y=15)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.01)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")
    if LATEX_FIG.parent.exists():
        import shutil
        shutil.copyfile(OUT, LATEX_FIG)
        print(f"mirrored to {LATEX_FIG}")


if __name__ == "__main__":
    main()
