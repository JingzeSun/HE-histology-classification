"""
t-SNE comparison with merged T Cells (CD4+ + CD8+ → T_Cells)
Shows HOG, ViT, and Phikon side by side in one figure.

Run from project root:
    python pca/tsne_merged_tcells.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

VIT_DIR    = Path("pca/features/immune")
PHIKON_DIR = Path("pca/features/immune_phikon")
PLOT_DIR   = Path("pca/plots/immune")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Original classes and merged classes
MERGED_CLASSES = ["T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2"]
COLORS = {
    "T_Cells":       "#e74c3c",
    "B_Cells":       "#3498db",
    "Macrophages_1": "#2ecc71",
    "Macrophages_2": "#1abc9c",
}

def merge_labels(labels):
    """Merge CD4+_T_Cells and CD8+_T_Cells into T_Cells."""
    merged = labels.copy()
    merged[merged == "CD4+_T_Cells"] = "T_Cells"
    merged[merged == "CD8+_T_Cells"] = "T_Cells"
    return merged

def run_tsne(coords, name):
    print(f"  Running t-SNE for {name}...")
    return TSNE(n_components=2, perplexity=40, random_state=42,
                max_iter=1000, learning_rate="auto", init="pca").fit_transform(coords[:, :20])

def scatter(ax, coords, labels, title, sil):
    for cls in MERGED_CLASSES:
        mask = labels == cls
        if mask.sum() == 0:
            continue
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=COLORS[cls], label=cls, s=6, alpha=0.5)
    ax.set_title(f"{title}\nSilhouette = {sil:.4f}", fontsize=10)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=7, markerscale=3, ncol=2)

# Load features
hog_coords    = np.load(VIT_DIR    / "hog_pca_coords.npy")
hog_labels    = np.load(VIT_DIR    / "labels.npy", allow_pickle=True).astype(str)
vit_coords    = np.load(VIT_DIR    / "cnn_pca_coords.npy")
phikon_coords = np.load(PHIKON_DIR / "cnn_pca_coords.npy")
phikon_labels = np.load(PHIKON_DIR / "labels.npy", allow_pickle=True).astype(str)

# Merge labels
hog_merged    = merge_labels(hog_labels)
vit_merged    = merge_labels(hog_labels)
phikon_merged = merge_labels(phikon_labels)

print("Silhouette scores (merged T Cells):")
hog_sil    = silhouette_score(hog_coords,    hog_merged)
vit_sil    = silhouette_score(vit_coords,    vit_merged)
phikon_sil = silhouette_score(phikon_coords, phikon_merged)
print(f"  HOG:    {hog_sil:.4f}")
print(f"  ViT:    {vit_sil:.4f}")
print(f"  Phikon: {phikon_sil:.4f}")

# Run t-SNE
hog_tsne    = run_tsne(hog_coords,    "HOG")
vit_tsne    = run_tsne(vit_coords,    "ViT")
phikon_tsne = run_tsne(phikon_coords, "Phikon")

# Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
scatter(axes[0], hog_tsne,    hog_merged,    "HOG Features",              hog_sil)
scatter(axes[1], vit_tsne,    vit_merged,    "ViT/ImageNet Features",      vit_sil)
scatter(axes[2], phikon_tsne, phikon_merged, "Phikon (Pathology-Pretrained)", phikon_sil)

plt.suptitle("t-SNE of Immune Cell Features — Merged T Cells\n(CD4+ and CD8+ merged into T_Cells)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(PLOT_DIR / "15_tsne_merged_tcells.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved pca/plots/immune/15_tsne_merged_tcells.png")
print("\nDone.")
