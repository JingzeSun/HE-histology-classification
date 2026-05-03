"""
Immune Cell HOG + PCA Analysis
================================
Loads all images from the 5 Immune subtype folders, extracts HOG features,
runs PCA, and also extracts 768-d embeddings from the hierarchical ViT
backbone for a CNN-based PCA / t-SNE.

Feature hierarchy:
  1. Raw pixels  — PCA baseline
  2. HOG         — main analysis (texture / gradient structure)
  3. ViT backbone embedding (768-d from hierarchical model) — CNN-PCA

Model path: saved_models/vit_hierarchical.pt
            (end-to-end hierarchical ViT trained by baseline/run_train.py --type 1)

Output: w5_SampleAnalysis/immune_visualizations/
"""

import os
import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
BASELINE_DIR = PROJECT_ROOT / "baseline"
DATA_ROOT    = PROJECT_ROOT / "Data"
MODEL_PATH   = PROJECT_ROOT / "saved_models" / "vit_hierarchical.pt"
VIZ_DIR      = SCRIPT_DIR / "immune_visualizations"
VIZ_DIR.mkdir(exist_ok=True)

# Add baseline to path so we can import config + model
sys.path.insert(0, str(BASELINE_DIR))

# ── Immune subtypes (order matches config.SUBTYPE_MAP["Immune"]) ───────────────
IMMUNE_SUBTYPES = [
    "CD4+_T_Cells",
    "CD8+_T_Cells",
    "B_Cells",
    "Macrophages_1",
    "Macrophages_2",
]
SUBTYPE_COLORS = {
    "CD4+_T_Cells":   "#e74c3c",
    "CD8+_T_Cells":   "#e67e22",
    "B_Cells":        "#3498db",
    "Macrophages_1":  "#2ecc71",
    "Macrophages_2":  "#1abc9c",
}
TARGET_SIZE = 100
MAX_PER_CLASS = 600   # cap per class so runtime stays manageable

# ── 1. Load images ─────────────────────────────────────────────────────────────
print("=" * 60)
print("1. Loading Immune cell images")
print("=" * 60)

images, labels, label_names = [], [], []
for subtype in IMMUNE_SUBTYPES:
    folder = DATA_ROOT / subtype
    if not folder.exists():
        print(f"   WARNING: {folder} not found — skipping")
        continue
    paths = sorted(folder.glob("*.png"))
    rng = np.random.default_rng(42)
    if len(paths) > MAX_PER_CLASS:
        paths = rng.choice(paths, MAX_PER_CLASS, replace=False).tolist()
    for p in paths:
        img = Image.open(p).convert("RGB")
        if img.size != (TARGET_SIZE, TARGET_SIZE):
            img = img.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
        images.append(np.array(img))
        labels.append(subtype)
        label_names.append(subtype)
    print(f"   {subtype}: {len(paths)} images loaded")

images = np.array(images, dtype=np.uint8)   # (N, H, W, 3)
labels = np.array(labels)
N, H, W, C = images.shape
print(f"\n   Total: {N} images  shape={images.shape}")

unique_labels = IMMUNE_SUBTYPES
label_to_int  = {s: i for i, s in enumerate(unique_labels)}
label_ints    = np.array([label_to_int[l] for l in labels])
point_colors  = [SUBTYPE_COLORS[l] for l in labels]

# ── 2. Sample grid ─────────────────────────────────────────────────────────────
print("\n2. Sample grid")
rng0 = np.random.default_rng(0)
fig, axes = plt.subplots(5, 6, figsize=(13, 11))
for subtype, row in zip(unique_labels, axes):
    idx_pool = np.where(labels == subtype)[0]
    chosen   = rng0.choice(idx_pool, min(6, len(idx_pool)), replace=False)
    for ax, idx in zip(row, chosen):
        ax.imshow(images[idx])
        ax.axis("off")
    row[0].set_ylabel(subtype.replace("_", "\n"), fontsize=7, rotation=0,
                      labelpad=60, va="center")
plt.suptitle("Immune Cell H&E Images — 6 per subtype", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "01_sample_grid.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 01_sample_grid.png")

# ── 3. Per-subtype pixel statistics ───────────────────────────────────────────
print("\n3. Per-subtype colour statistics")
brightness = images.mean(axis=(1, 2, 3))
r_mean     = images[:, :, :, 0].mean(axis=(1, 2))
g_mean     = images[:, :, :, 1].mean(axis=(1, 2))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for subtype in unique_labels:
    mask = labels == subtype
    axes[0].hist(brightness[mask], bins=30, alpha=0.5,
                 color=SUBTYPE_COLORS[subtype], label=subtype, density=True)
    axes[1].scatter(r_mean[mask], g_mean[mask], s=4, alpha=0.4,
                    color=SUBTYPE_COLORS[subtype], label=subtype)
axes[0].set_title("Brightness distribution by subtype")
axes[0].set_xlabel("Mean pixel value")
axes[0].legend(fontsize=7, ncol=2)
axes[1].set_title("R vs G mean colour")
axes[1].set_xlabel("Mean Red"); axes[1].set_ylabel("Mean Green")
axes[1].legend(fontsize=7, ncol=2)
plt.suptitle("Colour Statistics — Immune Subtypes", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "02_colour_stats.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 02_colour_stats.png")

# ── 4. HOG feature extraction ─────────────────────────────────────────────────
print("\n4. HOG feature extraction")
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    channel_axis=-1,
    feature_vector=True,
)
hog_features = []
for i, img in enumerate(images):
    hog_features.append(hog(img, **HOG_PARAMS))
    if (i + 1) % 500 == 0:
        print(f"   HOG {i+1}/{N}", end="\r")
X_hog = np.array(hog_features, dtype=np.float32)
print(f"\n   HOG feature matrix: {X_hog.shape}")

# ── 5. PCA on HOG features ────────────────────────────────────────────────────
print("\n5. PCA on HOG features (main analysis)")
scaler_hog = StandardScaler()
X_hog_sc   = scaler_hog.fit_transform(X_hog)

n_pca = min(50, X_hog_sc.shape[1], N - 1)
pca_hog   = PCA(n_components=n_pca, random_state=42)
X_hog_pca = pca_hog.fit_transform(X_hog_sc)
ev90 = int(np.searchsorted(np.cumsum(pca_hog.explained_variance_ratio_) * 100, 90)) + 1
print(f"   HOG PCs for 90% variance: {ev90}")

# Scree + cumulative
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].bar(range(1, n_pca + 1), pca_hog.explained_variance_ratio_ * 100,
            color="steelblue", alpha=0.8)
axes[0].set_xlabel("Principal component")
axes[0].set_ylabel("Explained variance (%)")
axes[0].set_title("Scree plot — HOG features")
cum_hog = np.cumsum(pca_hog.explained_variance_ratio_) * 100
axes[1].plot(range(1, n_pca + 1), cum_hog, "s-", color="darkorange")
for thresh, ls in [(80, "--"), (90, ":")]:
    nc = int(np.searchsorted(cum_hog, thresh)) + 1
    axes[1].axhline(thresh, linestyle=ls, color="gray", linewidth=1,
                    label=f"{thresh}% @ PC{nc}")
axes[1].legend(fontsize=9)
axes[1].set_xlabel("# components"); axes[1].set_ylabel("Cumulative var. (%)")
axes[1].set_title("Cumulative variance — HOG features")
plt.suptitle("PCA on HOG Features (Immune Cells)", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "03_hog_pca_scree.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 03_hog_pca_scree.png")

# HOG-PCA scatter: PC1 vs PC2, coloured by subtype
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, pc_y, lbl in zip(axes, [1, 2], ["PC2", "PC3"]):
    for subtype in unique_labels:
        mask = labels == subtype
        ax.scatter(X_hog_pca[mask, 0], X_hog_pca[mask, pc_y],
                   c=SUBTYPE_COLORS[subtype], label=subtype, s=8, alpha=0.6)
    ax.set_xlabel("PC1"); ax.set_ylabel(lbl)
    ax.set_title(f"HOG PCA — PC1 vs {lbl}")
    ax.legend(fontsize=7, ncol=2, markerscale=2)
plt.suptitle("HOG Feature PCA — Immune Subtypes", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "04_hog_pca_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 04_hog_pca_scatter.png")

# Class separation: per-PC mean ± std
fig, ax = plt.subplots(figsize=(13, 5))
pcs_to_plot = min(15, n_pca)
x = np.arange(pcs_to_plot)
width = 0.15
for i, subtype in enumerate(unique_labels):
    mask = labels == subtype
    means = X_hog_pca[mask, :pcs_to_plot].mean(axis=0)
    ax.bar(x + i * width, means, width, label=subtype,
           color=SUBTYPE_COLORS[subtype], alpha=0.8)
ax.set_xticks(x + width * 2)
ax.set_xticklabels([f"PC{i+1}" for i in range(pcs_to_plot)], rotation=45)
ax.set_ylabel("Mean projection")
ax.set_title("Per-subtype mean HOG-PCA projection (PC 1–15)")
ax.legend(fontsize=7, ncol=3)
ax.axhline(0, color="black", linewidth=0.5)
plt.tight_layout()
fig.savefig(VIZ_DIR / "05_hog_pca_class_means.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 05_hog_pca_class_means.png")

# HOG-PCA extremes along PC1
fig, axes = plt.subplots(2, 6, figsize=(16, 6))
pc1 = X_hog_pca[:, 0]
for ax, idx in zip(axes[0], np.argsort(pc1)[-6:][::-1]):
    ax.imshow(images[idx]); ax.set_title(f"{labels[idx].split('_')[0]}\nPC1={pc1[idx]:.1f}", fontsize=7); ax.axis("off")
for ax, idx in zip(axes[1], np.argsort(pc1)[:6]):
    ax.imshow(images[idx]); ax.set_title(f"{labels[idx].split('_')[0]}\nPC1={pc1[idx]:.1f}", fontsize=7); ax.axis("off")
axes[0][0].set_ylabel("High HOG-PC1", fontsize=9)
axes[1][0].set_ylabel("Low HOG-PC1",  fontsize=9)
plt.suptitle("Extreme images along HOG PC1 — Immune cells", fontsize=12)
plt.tight_layout()
fig.savefig(VIZ_DIR / "06_hog_pca_extremes.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 06_hog_pca_extremes.png")

# Save HOG-PCA arrays
np.save(VIZ_DIR / "hog_features.npy",    X_hog)
np.save(VIZ_DIR / "hog_pca50.npy",       X_hog_pca)
np.save(VIZ_DIR / "labels.npy",          labels)
print("   Saved hog_features.npy / hog_pca50.npy / labels.npy")

# ── 6. t-SNE on HOG features ──────────────────────────────────────────────────
print("\n6. t-SNE on HOG features (top 20 PCs) ...")
X_tsne_in = X_hog_pca[:, :20]
tsne = TSNE(n_components=2, perplexity=40, random_state=42,
            max_iter=1000, learning_rate="auto", init="pca")
X_tsne = tsne.fit_transform(X_tsne_in)

fig, ax = plt.subplots(figsize=(10, 8))
for subtype in unique_labels:
    mask = labels == subtype
    ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
               c=SUBTYPE_COLORS[subtype], label=subtype, s=8, alpha=0.6)
ax.set_title("t-SNE of HOG Features — Immune Subtypes", fontsize=13)
ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
ax.legend(fontsize=8, markerscale=2)
plt.tight_layout()
fig.savefig(VIZ_DIR / "07_hog_tsne.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 07_hog_tsne.png")
np.save(VIZ_DIR / "hog_tsne.npy", X_tsne)

# ── 7. CNN feature extraction — Hierarchical ViT backbone ────────────────────
print("\n7. CNN feature extraction — Hierarchical ViT backbone")
print(f"   Model: {MODEL_PATH}")
cnn_ok = False

if not MODEL_PATH.exists():
    print(f"   WARNING: {MODEL_PATH} not found — skipping CNN section")
    print("   Train the model first: python baseline/run_train.py --type 1 --model vit --epochs 30")
else:
    try:
        import torch
        import torchvision.transforms as T
        from models.vit_hierarchy import HierarchicalViT
        import config as cfg

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"   Device: {device}")

        subtype_counts = [len(cfg.SUBTYPE_MAP[l]) for l in cfg.LINEAGES]
        model = HierarchicalViT(
            num_lineages=len(cfg.LINEAGES),
            subtype_counts=subtype_counts,
            mlp_head=False,
        )
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        # checkpoint may be a dict with 'model_state_dict' or bare state dict
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state, strict=False)
        model = model.to(device).eval()
        print("   Model loaded")

        transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        BATCH = 64
        cnn_feats = []
        with torch.no_grad():
            for start in range(0, N, BATCH):
                batch = torch.stack([transform(img) for img in images[start:start + BATCH]])
                # Extract shared embedding: backbone → projection (768-d)
                emb = model.backbone(batch.to(device))
                emb = model.projection(emb)
                cnn_feats.append(emb.cpu().numpy())
                print(f"   Processed {min(start + BATCH, N):>4}/{N}", end="\r")

        X_cnn = np.vstack(cnn_feats)   # (N, 768)
        print(f"\n   CNN embedding matrix: {X_cnn.shape}")

        # PCA on CNN features
        pca_cnn   = PCA(n_components=50, random_state=42)
        X_cnn_pca = pca_cnn.fit_transform(X_cnn)
        ev90_cnn  = int(np.searchsorted(np.cumsum(pca_cnn.explained_variance_ratio_) * 100, 90)) + 1
        print(f"   CNN PCs for 90% variance: {ev90_cnn}")

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].bar(range(1, 51), pca_cnn.explained_variance_ratio_ * 100,
                    color="teal", alpha=0.8)
        axes[0].set_xlabel("PC"); axes[0].set_ylabel("Explained variance (%)")
        axes[0].set_title("Scree — ViT backbone embeddings")
        cum_cnn = np.cumsum(pca_cnn.explained_variance_ratio_) * 100
        axes[1].plot(range(1, 51), cum_cnn, "s-", color="crimson")
        for thresh, ls in [(80, "--"), (90, ":")]:
            nc = int(np.searchsorted(cum_cnn, thresh)) + 1
            axes[1].axhline(thresh, linestyle=ls, color="gray", linewidth=1,
                            label=f"{thresh}% @ PC{nc}")
        axes[1].legend(fontsize=9)
        axes[1].set_xlabel("# components"); axes[1].set_ylabel("Cumulative var. (%)")
        axes[1].set_title("Cumulative variance — ViT backbone")
        plt.suptitle("PCA on Hierarchical ViT Backbone Embeddings (Immune Cells)", fontsize=12)
        plt.tight_layout()
        fig.savefig(VIZ_DIR / "08_cnn_pca_scree.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("   Saved 08_cnn_pca_scree.png")

        # CNN-PCA scatter by subtype
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for ax, pc_y, lbl in zip(axes, [1, 2], ["PC2", "PC3"]):
            for subtype in unique_labels:
                mask = labels == subtype
                ax.scatter(X_cnn_pca[mask, 0], X_cnn_pca[mask, pc_y],
                           c=SUBTYPE_COLORS[subtype], label=subtype, s=8, alpha=0.6)
            ax.set_xlabel("PC1"); ax.set_ylabel(lbl)
            ax.set_title(f"ViT-backbone PCA — PC1 vs {lbl}")
            ax.legend(fontsize=7, ncol=2, markerscale=2)
        plt.suptitle("Hierarchical ViT Backbone PCA — Immune Subtypes", fontsize=13)
        plt.tight_layout()
        fig.savefig(VIZ_DIR / "09_cnn_pca_scatter.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("   Saved 09_cnn_pca_scatter.png")

        # t-SNE on CNN features
        print("   t-SNE on ViT embeddings (top 20 PCs) ...")
        X_cnn_tsne = TSNE(n_components=2, perplexity=40, random_state=42,
                          max_iter=1000, learning_rate="auto", init="pca") \
                     .fit_transform(X_cnn_pca[:, :20])
        fig, ax = plt.subplots(figsize=(10, 8))
        for subtype in unique_labels:
            mask = labels == subtype
            ax.scatter(X_cnn_tsne[mask, 0], X_cnn_tsne[mask, 1],
                       c=SUBTYPE_COLORS[subtype], label=subtype, s=8, alpha=0.6)
        ax.set_title("t-SNE of Hierarchical ViT Embeddings — Immune Subtypes", fontsize=12)
        ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.legend(fontsize=8, markerscale=2)
        plt.tight_layout()
        fig.savefig(VIZ_DIR / "10_cnn_tsne.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("   Saved 10_cnn_tsne.png")

        np.save(VIZ_DIR / "cnn_embeddings_vit.npy", X_cnn)
        np.save(VIZ_DIR / "cnn_pca50.npy",          X_cnn_pca)
        np.save(VIZ_DIR / "cnn_tsne.npy",            X_cnn_tsne)
        print("   Saved .npy feature arrays")
        cnn_ok = True

    except Exception as e:
        print(f"   CNN section failed: {e}")
        import traceback; traceback.print_exc()

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"Done.  Visualisations → {VIZ_DIR}/")
print("=" * 60)
for f in sorted(VIZ_DIR.glob("*.png")):
    print(f"   {f.name}")
print(f"\nDataset stats")
print(f"   Total images : {N}")
for subtype in unique_labels:
    print(f"   {subtype:<22}: {(labels == subtype).sum()}")
print(f"   HOG feature dim : {X_hog.shape[1]}")
print(f"   HOG PCs for 90% : {ev90}")
if cnn_ok:
    print(f"   CNN PCs for 90% : {ev90_cnn}")
    print(f"   Model used      : {MODEL_PATH.name}")
