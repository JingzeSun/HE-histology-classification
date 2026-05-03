"""
Compare Phikon vs ViT/ImageNet PCA for immune cells.
Generates side-by-side scatter plots and scree plots.

Run from project root:
    python pca/compare_phikon_vit.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE

# ── CONFIG ────────────────────────────────────────────────────────────────────
VIT_DIR    = Path("pca/features/immune")
PHIKON_DIR = Path("pca/features/immune_phikon")
PLOT_DIR   = Path("pca/plots/immune")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

IMMUNE_CLASSES = ["CD4+_T_Cells", "CD8+_T_Cells", "B_Cells",
                  "Macrophages_1", "Macrophages_2"]

COLORS = {
    "CD4+_T_Cells":  "#e74c3c",
    "CD8+_T_Cells":  "#e67e22",
    "B_Cells":       "#3498db",
    "Macrophages_1": "#2ecc71",
    "Macrophages_2": "#1abc9c",
}
# ─────────────────────────────────────────────────────────────────────────────

# Load both sets of features
vit_coords    = np.load(VIT_DIR    / "cnn_pca_coords.npy")
vit_evr       = np.load(VIT_DIR    / "cnn_evr.npy")
vit_labels    = np.load(VIT_DIR    / "labels.npy", allow_pickle=True).astype(str)

phikon_coords = np.load(PHIKON_DIR / "cnn_pca_coords.npy")
phikon_evr    = np.load(PHIKON_DIR / "cnn_evr.npy")
phikon_labels = np.load(PHIKON_DIR / "labels.npy", allow_pickle=True).astype(str)

print(f"ViT features:    {vit_coords.shape}")
print(f"Phikon features: {phikon_coords.shape}")

# Silhouette scores
vit_sil    = silhouette_score(vit_coords,    vit_labels)
phikon_sil = silhouette_score(phikon_coords, phikon_labels)
print(f"\nSilhouette Scores:")
print(f"  ViT/ImageNet: {vit_sil:.4f}")
print(f"  Phikon:       {phikon_sil:.4f}")

# Variance explained
vit_cum    = np.cumsum(vit_evr) * 100
phikon_cum = np.cumsum(phikon_evr) * 100
print(f"\nVariance explained by PC1+PC2:")
print(f"  ViT/ImageNet: {vit_evr[:2].sum()*100:.1f}%")
print(f"  Phikon:       {phikon_evr[:2].sum()*100:.1f}%")

# ── Plot 1: Side-by-side PCA scatter ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax, coords, labels, title, sil in [
    (axes[0], vit_coords,    vit_labels,    "ViT/ImageNet Features", vit_sil),
    (axes[1], phikon_coords, phikon_labels, "Phikon (Pathology-Pretrained)", phikon_sil),
]:
    for cls in IMMUNE_CLASSES:
        mask = labels == cls
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=COLORS[cls], label=cls, s=8, alpha=0.6)
    ax.set_title(f"{title}\nSilhouette = {sil:.4f}", fontsize=12)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=7, ncol=2, markerscale=3)

plt.suptitle("PCA of Immune Cell Features — ViT/ImageNet vs Phikon", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig(PLOT_DIR / "12_phikon_vs_vit_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved 12_phikon_vs_vit_scatter.png")

# ── Plot 2: Scree comparison ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
xs = range(1, len(vit_evr) + 1)
ax.plot(xs, vit_cum,    "o-", color="#3498db", markersize=4, label="ViT/ImageNet")
ax.plot(xs, phikon_cum, "s-", color="#e74c3c", markersize=4, label="Phikon")
ax.axhline(80, linestyle="--", color="gray", linewidth=1, label="80% variance")
ax.axhline(90, linestyle=":",  color="gray", linewidth=1, label="90% variance")
ax.set_xlabel("Number of PCA components")
ax.set_ylabel("Cumulative variance explained (%)")
ax.set_title("Cumulative Variance — ViT/ImageNet vs Phikon (Immune Cells)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(PLOT_DIR / "13_phikon_vs_vit_scree.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 13_phikon_vs_vit_scree.png")

# ── Plot 3: Per-subtype mean projection comparison ────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
n_pcs = 10

for ax, coords, labels, title in [
    (axes[0], vit_coords,    vit_labels,    "ViT/ImageNet"),
    (axes[1], phikon_coords, phikon_labels, "Phikon"),
]:
    width = 0.8 / len(IMMUNE_CLASSES)
    x = np.arange(n_pcs)
    for i, cls in enumerate(IMMUNE_CLASSES):
        mask  = labels == cls
        means = coords[mask, :n_pcs].mean(axis=0)
        ax.bar(x + i * width, means, width, label=cls,
               color=COLORS[cls], alpha=0.8)
    ax.set_xticks(x + width * (len(IMMUNE_CLASSES) - 1) / 2)
    ax.set_xticklabels([f"PC{i+1}" for i in range(n_pcs)], rotation=45)
    ax.set_ylabel("Mean projection")
    ax.set_title(f"Per-subtype mean projection — {title}")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend(fontsize=7, ncol=2)

plt.suptitle("Per-subtype PCA Mean Projection — ViT/ImageNet vs Phikon", fontsize=13)
plt.tight_layout()
fig.savefig(PLOT_DIR / "14_phikon_vs_vit_means.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 14_phikon_vs_vit_means.png")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"{'Metric':<35} {'ViT/ImageNet':>12} {'Phikon':>12}")
print("-"*50)
print(f"{'Silhouette score':<35} {vit_sil:>12.4f} {phikon_sil:>12.4f}")
print(f"{'Variance PC1+PC2 (%)':<35} {vit_evr[:2].sum()*100:>12.1f} {phikon_evr[:2].sum()*100:>12.1f}")
print(f"{'Variance PC1-10 (%)':<35} {vit_cum[9]:>12.1f} {phikon_cum[9]:>12.1f}")
print(f"{'PCs needed for 80% variance':<35} {int(np.searchsorted(vit_cum, 80))+1:>12} {int(np.searchsorted(phikon_cum, 80))+1:>12}")
print("="*50)
print(f"\nPlots saved to {PLOT_DIR}/")
