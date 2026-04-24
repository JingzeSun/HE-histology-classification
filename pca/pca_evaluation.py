"""
Step 2 — PCA Evaluation (run locally)
=======================================
Loads pre-extracted .npy arrays from pca/features/<lineage>/
and produces PCA / t-SNE visualisations for one lineage at a time.

No data, no model, no GPU required.

Usage:
    python pca/pca_evaluation.py --lineage immune
    python pca/pca_evaluation.py --lineage stromal
    python pca/pca_evaluation.py --lineage tumour
    python pca/pca_evaluation.py --lineage all     # runs all three

    python pca/pca_evaluation.py --lineage immune --no-tsne   # skip t-SNE

Outputs saved to pca/plots/<lineage>/.
"""

import argparse
import sys
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Per-lineage config ─────────────────────────────────────────────────────────
LINEAGE_CONFIG = {
    "immune": {
        "subtypes": ["CD4+_T_Cells", "CD8+_T_Cells", "B_Cells",
                     "Macrophages_1", "Macrophages_2"],
        "colors": {
            "CD4+_T_Cells":  "#e74c3c",
            "CD8+_T_Cells":  "#e67e22",
            "B_Cells":       "#3498db",
            "Macrophages_1": "#2ecc71",
            "Macrophages_2": "#1abc9c",
        },
    },
    "stromal": {
        "subtypes": ["Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+",
                     "Perivascular-Like", "Stromal"],
        "colors": {
            "Endothelial":       "#9b59b6",
            "Myoepi_ACTA2+":     "#8e44ad",
            "Myoepi_KRT15+":     "#d35400",
            "Perivascular-Like": "#e91e63",
            "Stromal":           "#795548",
        },
    },
    "tumour": {
        "subtypes": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2"],
        "colors": {
            "Invasive_Tumor":       "#c0392b",
            "Prolif_Invasive_Tumor": "#e74c3c",
            "DCIS_1":               "#f39c12",
            "DCIS_2":               "#f1c40f",
        },
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lineage", choices=["immune", "stromal", "tumour", "all"],
                   default="all")
    p.add_argument("--features-dir", type=str, default=None,
                   help="Base features dir (default: pca/features). "
                        "Lineage subdir is appended automatically.")
    p.add_argument("--no-tsne", action="store_true",
                   help="Skip t-SNE (faster)")
    p.add_argument("--n-pca", type=int, default=50,
                   help="Max PCA components to compute")
    return p.parse_args()


# ── Shared plot helpers ────────────────────────────────────────────────────────

def scatter_by_subtype(ax, coords, labels, subtypes, colors, title, xlabel, ylabel):
    for subtype in subtypes:
        mask = labels == subtype
        if mask.sum() == 0:
            continue
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=colors[subtype], label=subtype, s=8, alpha=0.6)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, ncol=2, markerscale=2)


def scree_panels(axes, evr, title_prefix):
    xs = range(1, len(evr) + 1)
    axes[0].bar(xs, evr * 100, color="steelblue", alpha=0.8)
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance (%)")
    axes[0].set_title(f"{title_prefix} — Scree")

    cum = np.cumsum(evr) * 100
    axes[1].plot(xs, cum, "s-", color="darkorange", markersize=4)
    for thresh, ls in [(80, "--"), (90, ":")]:
        nc = int(np.searchsorted(cum, thresh)) + 1
        axes[1].axhline(thresh, linestyle=ls, color="gray", linewidth=1,
                        label=f"{thresh}% @ PC{nc}")
    axes[1].legend(fontsize=9)
    axes[1].set_xlabel("# components")
    axes[1].set_ylabel("Cumulative variance (%)")
    axes[1].set_title(f"{title_prefix} — Cumulative variance")


def class_means_bar(ax, pca_coords, labels, subtypes, colors, n_pcs=15):
    width = 0.8 / len(subtypes)
    x = np.arange(n_pcs)
    for i, subtype in enumerate(subtypes):
        mask = labels == subtype
        if mask.sum() == 0:
            continue
        means = pca_coords[mask, :n_pcs].mean(axis=0)
        ax.bar(x + i * width, means, width, label=subtype,
               color=colors[subtype], alpha=0.8)
    ax.set_xticks(x + width * (len(subtypes) - 1) / 2)
    ax.set_xticklabels([f"PC{i+1}" for i in range(n_pcs)], rotation=45)
    ax.set_ylabel("Mean projection")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend(fontsize=7, ncol=3)


# ── Per-lineage evaluation ─────────────────────────────────────────────────────

def _run_hog_pca(x_hog, labels, subtypes, colors, lineage, plot_dir, n_pca, no_tsne):
    n_comp    = min(n_pca, x_hog.shape[1], len(labels) - 1)
    pca_hog   = PCA(n_components=n_comp, random_state=42)
    x_hog_pca = pca_hog.fit_transform(StandardScaler().fit_transform(x_hog))
    evr       = pca_hog.explained_variance_ratio_
    ev90 = int(np.searchsorted(np.cumsum(evr) * 100, 90)) + 1
    print(f"  PCs for 90% variance: {ev90}")

    cap   = lineage.capitalize()
    title = f"{cap} HOG"
    n_bar = min(15, n_comp)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    scree_panels(axes, evr, title)
    plt.suptitle(f"PCA on HOG Features — {cap} Cells", fontsize=13)
    plt.tight_layout()
    fig.savefig(plot_dir / "01_hog_scree.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 01_hog_scree.png")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    scatter_by_subtype(axes[0], x_hog_pca[:, [0, 1]], labels, subtypes, colors,
                       f"{title} PCA — PC1 vs PC2", "PC1", "PC2")
    scatter_by_subtype(axes[1], x_hog_pca[:, [0, 2]], labels, subtypes, colors,
                       f"{title} PCA — PC1 vs PC3", "PC1", "PC3")
    plt.suptitle(f"HOG Feature PCA — {cap} Subtypes", fontsize=13)
    plt.tight_layout()
    fig.savefig(plot_dir / "02_hog_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 02_hog_scatter.png")

    fig, ax = plt.subplots(figsize=(13, 5))
    class_means_bar(ax, x_hog_pca, labels, subtypes, colors, n_bar)
    ax.set_title(f"Per-subtype mean HOG-PCA projection (PC 1-{n_bar})")
    plt.tight_layout()
    fig.savefig(plot_dir / "03_hog_class_means.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 03_hog_class_means.png")

    fig, ax = plt.subplots(figsize=(13, 5))
    for subtype in subtypes:
        mask = labels == subtype
        if mask.sum() > 0:
            stds = x_hog_pca[mask, :n_bar].std(axis=0)
            ax.plot(range(1, n_bar + 1), stds, "o-", markersize=4,
                    color=colors[subtype], label=subtype, alpha=0.8)
    ax.set_xlabel("PC")
    ax.set_ylabel("Within-subtype std")
    ax.set_title(f"Within-subtype spread — {cap}")
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    fig.savefig(plot_dir / "04_hog_within_spread.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 04_hog_within_spread.png")

    if not no_tsne:
        print("  t-SNE on HOG (top 20 PCs) ...")
        x_tsne = TSNE(n_components=2, perplexity=40, random_state=42,
                      max_iter=1000, learning_rate="auto", init="pca") \
                 .fit_transform(x_hog_pca[:, :20])
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter_by_subtype(ax, x_tsne, labels, subtypes, colors,
                           f"t-SNE of HOG Features — {cap} Subtypes",
                           "t-SNE 1", "t-SNE 2")
        plt.tight_layout()
        fig.savefig(plot_dir / "05_hog_tsne.png", dpi=150, bbox_inches="tight")
        plt.close()
        np.save(plot_dir / "hog_tsne_coords.npy", x_tsne)
        print("  Saved 05_hog_tsne.png")

    np.save(plot_dir / "hog_pca_coords.npy", x_hog_pca)
    return ev90


def _run_cnn_pca(x_cnn, labels, subtypes, colors, lineage, plot_dir, no_tsne, n):
    cap       = lineage.capitalize()
    n_cnn     = min(50, x_cnn.shape[1], n - 1)
    pca_cnn   = PCA(n_components=n_cnn, random_state=42)
    x_cnn_pca = pca_cnn.fit_transform(x_cnn)
    evr_cnn   = pca_cnn.explained_variance_ratio_
    ev90_cnn  = int(np.searchsorted(np.cumsum(evr_cnn) * 100, 90)) + 1
    print(f"  PCs for 90% variance: {ev90_cnn}")

    cnn_title = f"{cap} ViT"

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    scree_panels(axes, evr_cnn, f"{cnn_title} Backbone")
    plt.suptitle(f"PCA on ViT Backbone Embeddings — {cap} Cells", fontsize=12)
    plt.tight_layout()
    fig.savefig(plot_dir / "06_cnn_scree.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 06_cnn_scree.png")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    scatter_by_subtype(axes[0], x_cnn_pca[:, [0, 1]], labels, subtypes, colors,
                       f"{cnn_title}-PCA — PC1 vs PC2", "PC1", "PC2")
    scatter_by_subtype(axes[1], x_cnn_pca[:, [0, 2]], labels, subtypes, colors,
                       f"{cnn_title}-PCA — PC1 vs PC3", "PC1", "PC3")
    plt.suptitle(f"Hierarchical ViT Backbone PCA — {cap} Subtypes", fontsize=13)
    plt.tight_layout()
    fig.savefig(plot_dir / "07_cnn_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved 07_cnn_scatter.png")

    if not no_tsne:
        print("  t-SNE on ViT embeddings (top 20 PCs) ...")
        x_cnn_tsne = TSNE(n_components=2, perplexity=40, random_state=42,
                          max_iter=1000, learning_rate="auto", init="pca") \
                     .fit_transform(x_cnn_pca[:, :20])
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter_by_subtype(ax, x_cnn_tsne, labels, subtypes, colors,
                           f"t-SNE of ViT Embeddings — {cap} Subtypes",
                           "t-SNE 1", "t-SNE 2")
        plt.tight_layout()
        fig.savefig(plot_dir / "08_cnn_tsne.png", dpi=150, bbox_inches="tight")
        plt.close()
        np.save(plot_dir / "cnn_tsne_coords.npy", x_cnn_tsne)
        print("  Saved 08_cnn_tsne.png")

    np.save(plot_dir / "cnn_pca_coords.npy", x_cnn_pca)
    return ev90_cnn


def evaluate_lineage(lineage: str, base_feat_dir: Path, no_tsne: bool, n_pca: int):
    cfg      = LINEAGE_CONFIG[lineage]
    subtypes = cfg["subtypes"]
    colors   = cfg["colors"]

    feat_dir = base_feat_dir / lineage
    plot_dir = SCRIPT_DIR / "plots" / lineage
    plot_dir.mkdir(parents=True, exist_ok=True)

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"PCA Evaluation — {lineage.upper()}")
    print(f"Features : {feat_dir}")
    print(f"Plots    : {plot_dir}")
    print(sep)

    hog_path = feat_dir / "hog_features.npy"
    if not hog_path.exists():
        sys.exit(f"ERROR: {hog_path} not found.\n"
                 "Run extract_hog_features.py on the server first.")

    x_hog  = np.load(hog_path)
    labels = np.load(feat_dir / "labels.npy", allow_pickle=True).astype(str)
    n      = len(labels)

    for s in subtypes:
        count = (labels == s).sum()
        if count:
            print(f"  {s:<25}: {count}")
    print(f"  HOG dim: {x_hog.shape[1]}")

    cnn_path = feat_dir / "cnn_features.npy"
    has_cnn  = cnn_path.exists()
    x_cnn    = np.load(cnn_path) if has_cnn else None
    print(f"  CNN dim: {x_cnn.shape[1]}" if has_cnn
          else "  cnn_features.npy not found — CNN section skipped")

    print("\nHOG PCA ...")
    ev90 = _run_hog_pca(x_hog, labels, subtypes, colors,
                        lineage, plot_dir, n_pca, no_tsne)

    ev90_cnn = None
    if has_cnn:
        print("\nCNN (ViT backbone) PCA ...")
        ev90_cnn = _run_cnn_pca(x_cnn, labels, subtypes, colors,
                                lineage, plot_dir, no_tsne, n)

    print(f"\n{sep}")
    print(f"Done — {lineage.upper()}  plots -> {plot_dir}/")
    print(sep)
    for f in sorted(plot_dir.glob("*.png")):
        print(f"  {f.name}")
    print(f"\n  N={n}  HOG dim={x_hog.shape[1]}  HOG PCs@90%={ev90}")
    if has_cnn:
        print(f"  CNN dim={x_cnn.shape[1]}  CNN PCs@90%={ev90_cnn}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    base_feat = (Path(args.features_dir) if args.features_dir
                 else SCRIPT_DIR / "features")
    targets = (list(LINEAGE_CONFIG.keys()) if args.lineage == "all"
               else [args.lineage])
    for lineage in targets:
        evaluate_lineage(lineage, base_feat, args.no_tsne, args.n_pca)


if __name__ == "__main__":
    main()
