"""
B Cell Dataset Exploration
===========================
Loads all images from B_Cells/, runs pixel-level EDA, PCA on raw pixels,
and CNN feature extraction (ResNet18, GPU if available), then saves all
visualisations to visualizations/.
"""

import os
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

# ── Paths ─────────────────────────────────────────────────────────────────────
CELL_DIR = Path(__file__).parent / "../../B_Cells"
VIZ_DIR  = Path(__file__).parent / "visualizations"
VIZ_DIR.mkdir(exist_ok=True)

# ── 1. Load images ────────────────────────────────────────────────────────────
print("=" * 60)
print("1. Loading images")
print("=" * 60)

img_paths = sorted(CELL_DIR.glob("*.png"))
print(f"   Found {len(img_paths)} images in {CELL_DIR}/")

# Cap at 2000 for manageable runtime
MAX_IMAGES = 2000
if len(img_paths) > MAX_IMAGES:
    rng = np.random.default_rng(42)
    img_paths = rng.choice(img_paths, MAX_IMAGES, replace=False).tolist()
    print(f"   Randomly sampling {MAX_IMAGES} images (seed=42)")

TARGET_SIZE = 100   # resize all images to 100×100 for uniformity
images = []
raw_sizes = set()
for p in img_paths:
    pil_img = Image.open(p).convert("RGB")
    raw_sizes.add(pil_img.size)
    if pil_img.size != (TARGET_SIZE, TARGET_SIZE):
        pil_img = pil_img.resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR)
    images.append(np.array(pil_img))

images = np.array(images, dtype=np.uint8)  # (N, H, W, 3)
N, H, W, C = images.shape
print(f"   Array shape: {images.shape}  dtype: {images.dtype}")
print(f"   Unique raw sizes found: {raw_sizes}")
print(f"   All resized to: {W}×{H} px")

# ── 2. Sample grid ────────────────────────────────────────────────────────────
print("\n2. Sample grid")
rng0   = np.random.default_rng(0)
idx25  = rng0.choice(N, 25, replace=False)
fig, axes = plt.subplots(5, 5, figsize=(10, 10))
for ax, idx in zip(axes.flat, idx25):
    ax.imshow(images[idx])
    ax.axis("off")
fig.suptitle("B Cell H&E Images – Random Sample", fontsize=14, y=1.01)
plt.tight_layout()
fig.savefig(VIZ_DIR / "01_sample_grid.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 01_sample_grid.png")

# ── 3. Per-channel pixel histogram ───────────────────────────────────────────
print("\n3. Pixel intensity histograms")
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
ch_names  = ["Red", "Green", "Blue"]
ch_colors = ["#e74c3c", "#2ecc71", "#3498db"]
for i, (ax, name, color) in enumerate(zip(axes, ch_names, ch_colors)):
    vals = images[:, :, :, i].ravel()
    ax.hist(vals, bins=64, color=color, alpha=0.75, edgecolor="none")
    ax.set_title(f"{name} channel")
    ax.set_xlabel("Pixel value (0–255)")
    ax.set_ylabel("Count")
plt.suptitle("Pixel Intensity Distribution per Channel – B Cells", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "02_pixel_histograms.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 02_pixel_histograms.png")

# ── 4. Mean & Std image ───────────────────────────────────────────────────────
print("\n4. Mean / Std images")
mean_img = images.mean(axis=0).astype(np.uint8)
std_img  = images.std(axis=0)
std_norm = ((std_img - std_img.min()) / (std_img.max() - std_img.min()) * 255).astype(np.uint8)

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(mean_img);  axes[0].set_title("Mean image");        axes[0].axis("off")
axes[1].imshow(std_norm);  axes[1].set_title("Std image (norm.)"); axes[1].axis("off")
plt.suptitle("Average B Cell Appearance", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "03_mean_std_image.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 03_mean_std_image.png")

# ── 5. Per-image statistics ───────────────────────────────────────────────────
print("\n5. Per-image statistics")
brightness  = images.mean(axis=(1, 2, 3))                          # (N,)
r_mean      = images[:, :, :, 0].mean(axis=(1, 2))
g_mean      = images[:, :, :, 1].mean(axis=(1, 2))
b_mean      = images[:, :, :, 2].mean(axis=(1, 2))
contrast    = images.reshape(N, -1).std(axis=1)                    # pixel-level std per image

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, vals, label, color in zip(
        axes,
        [brightness, r_mean, g_mean, b_mean],
        ["Mean brightness", "Mean red", "Mean green", "Mean blue"],
        ["slateblue", "#e74c3c", "#2ecc71", "#3498db"]):
    ax.hist(vals, bins=40, color=color, alpha=0.8, edgecolor="none")
    ax.set_title(label)
    ax.set_xlabel("Value")
plt.suptitle("Per-image Colour Statistics", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "04_per_image_stats.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 04_per_image_stats.png")

# Correlation between channels
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
pairs = [(r_mean, g_mean, "R", "G", "#e67e22"),
         (r_mean, b_mean, "R", "B", "#8e44ad"),
         (g_mean, b_mean, "G", "B", "#16a085")]
for ax, (x, y, xl, yl, c) in zip(axes, pairs):
    ax.scatter(x, y, s=4, alpha=0.4, color=c)
    ax.set_xlabel(f"Mean {xl}")
    ax.set_ylabel(f"Mean {yl}")
    r = np.corrcoef(x, y)[0, 1]
    ax.set_title(f"{xl} vs {yl}  (r={r:.3f})")
plt.suptitle("Channel Correlations across Images", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "05_channel_correlation.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 05_channel_correlation.png")

# ── 6. PCA on raw pixels ──────────────────────────────────────────────────────
print("\n6. PCA on raw pixels")
X_flat  = images.reshape(N, -1).astype(np.float32) / 255.0
scaler  = StandardScaler()
X_sc    = scaler.fit_transform(X_flat)

pca = PCA(n_components=50, random_state=42)
X_pca = pca.fit_transform(X_sc)
print(f"   Explained variance by first 10 PCs: "
      f"{pca.explained_variance_ratio_[:10].sum()*100:.1f}%")

# Scree + cumulative
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(range(1, 51), pca.explained_variance_ratio_ * 100, color="steelblue", alpha=0.8)
axes[0].set_xlabel("Principal component");  axes[0].set_ylabel("Explained variance (%)")
axes[0].set_title("Scree plot – raw pixels")

cum = np.cumsum(pca.explained_variance_ratio_) * 100
axes[1].plot(range(1, 51), cum, "s-", color="darkorange")
for thresh, ls in [(80, "--"), (90, ":")]:
    n_comp = np.searchsorted(cum, thresh) + 1
    axes[1].axhline(thresh, linestyle=ls, color="gray", linewidth=1,
                    label=f"{thresh}% @ PC{n_comp}")
axes[1].legend(fontsize=9)
axes[1].set_xlabel("# components");  axes[1].set_ylabel("Cumulative var. (%)")
axes[1].set_title("Cumulative variance – raw pixels")

plt.suptitle("PCA on Raw Pixels (B Cells)", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "06_pca_scree_raw.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 06_pca_scree_raw.png")

# PCA scatter (PC1 vs PC2 / PC3), coloured by brightness
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, pc_y, label in zip(axes, [1, 2], ["PC2", "PC3"]):
    sc = ax.scatter(X_pca[:, 0], X_pca[:, pc_y],
                    c=brightness, cmap="plasma", s=6, alpha=0.6)
    plt.colorbar(sc, ax=ax, label="Mean brightness")
    ax.set_xlabel("PC1");  ax.set_ylabel(label)
    ax.set_title(f"PC1 vs {label}")
plt.suptitle("PCA Scatter – Raw Pixels (coloured by brightness)", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "07_pca_scatter_raw.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 07_pca_scatter_raw.png")

# Top-10 PCA eigenvectors visualised as images ("eigen-cells")
fig, axes = plt.subplots(2, 5, figsize=(14, 6))
for i, ax in enumerate(axes.flat):
    comp = pca.components_[i].reshape(H, W, C)
    comp = (comp - comp.min()) / (comp.max() - comp.min())
    ax.imshow(comp)
    ax.set_title(f"PC{i+1}  {pca.explained_variance_ratio_[i]*100:.1f}%", fontsize=9)
    ax.axis("off")
plt.suptitle("Top-10 PCA Components (\"Eigen-cells\")", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "08_pca_eigencells.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 08_pca_eigencells.png")

# Images at extremes of PC1
fig, axes = plt.subplots(2, 6, figsize=(16, 6))
pc1 = X_pca[:, 0]
top_idx = np.argsort(pc1)[-6:][::-1]
bot_idx = np.argsort(pc1)[:6]
for ax, idx in zip(axes[0], top_idx):
    ax.imshow(images[idx]);  ax.set_title(f"PC1={pc1[idx]:.1f}", fontsize=8);  ax.axis("off")
for ax, idx in zip(axes[1], bot_idx):
    ax.imshow(images[idx]);  ax.set_title(f"PC1={pc1[idx]:.1f}", fontsize=8);  ax.axis("off")
axes[0][0].set_ylabel("High PC1", fontsize=10)
axes[1][0].set_ylabel("Low PC1",  fontsize=10)
plt.suptitle("Extreme Images along PC1 (raw pixels)", fontsize=13)
plt.tight_layout()
fig.savefig(VIZ_DIR / "09_pca_extremes_pc1.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved 09_pca_extremes_pc1.png")

# ── 7. CNN feature extraction (ResNet18) ─────────────────────────────────────
print("\n7. CNN feature extraction – ResNet18")
try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as T

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Device: {device}")
    if device.type == "cuda":
        print(f"   GPU   : {torch.cuda.get_device_name(0)}")

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()          # strip classifier → 512-d features
    model = model.to(device).eval()

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((64, 64)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std =[0.229, 0.224, 0.225]),
    ])

    BATCH    = 128
    features = []
    with torch.no_grad():
        for start in range(0, N, BATCH):
            batch = torch.stack([transform(img) for img in images[start:start + BATCH]])
            feats = model(batch.to(device))
            features.append(feats.cpu().numpy())
            print(f"   Processed {min(start + BATCH, N):>4}/{N}", end="\r")

    X_cnn = np.vstack(features)            # (N, 512)
    print(f"\n   CNN feature matrix: {X_cnn.shape}")

    # ── PCA on CNN features ────────────────────────────────────────────────
    print("   PCA on CNN features")
    pca_cnn   = PCA(n_components=50, random_state=42)
    X_cnn_pca = pca_cnn.fit_transform(X_cnn)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(range(1, 51), pca_cnn.explained_variance_ratio_ * 100, color="teal", alpha=0.8)
    axes[0].set_xlabel("PC");  axes[0].set_ylabel("Explained variance (%)")
    axes[0].set_title("Scree – CNN features")

    cum_cnn = np.cumsum(pca_cnn.explained_variance_ratio_) * 100
    axes[1].plot(range(1, 51), cum_cnn, "s-", color="crimson")
    for thresh, ls in [(80, "--"), (90, ":")]:
        n_comp = np.searchsorted(cum_cnn, thresh) + 1
        axes[1].axhline(thresh, linestyle=ls, color="gray", linewidth=1,
                        label=f"{thresh}% @ PC{n_comp}")
    axes[1].legend(fontsize=9)
    axes[1].set_xlabel("# components");  axes[1].set_ylabel("Cumulative var. (%)")
    axes[1].set_title("Cumulative variance – CNN features")

    plt.suptitle("PCA on ResNet18 CNN Features (B Cells)", fontsize=13)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "10_pca_scree_cnn.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   Saved 10_pca_scree_cnn.png")

    # CNN-PCA scatter
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, pc_y, label in zip(axes, [1, 2], ["PC2", "PC3"]):
        sc = ax.scatter(X_cnn_pca[:, 0], X_cnn_pca[:, pc_y],
                        c=brightness, cmap="plasma", s=6, alpha=0.6)
        plt.colorbar(sc, ax=ax, label="Mean brightness")
        ax.set_xlabel("PC1");  ax.set_ylabel(label)
        ax.set_title(f"PC1 vs {label}")
    plt.suptitle("CNN Feature PCA Scatter (brightness coloured)", fontsize=13)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "11_pca_scatter_cnn.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   Saved 11_pca_scatter_cnn.png")

    # Red-channel colour in CNN PCA space
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, vals, label, cmap in zip(
            axes,
            [r_mean, g_mean],
            ["Mean red", "Mean green"],
            ["Reds", "Greens"]):
        sc = ax.scatter(X_cnn_pca[:, 0], X_cnn_pca[:, 1],
                        c=vals, cmap=cmap, s=6, alpha=0.6)
        plt.colorbar(sc, ax=ax, label=label)
        ax.set_xlabel("PC1");  ax.set_ylabel("PC2")
        ax.set_title(f"Coloured by {label}")
    plt.suptitle("CNN-PCA – H&E Stain Characteristics", fontsize=13)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "12_pca_cnn_he_stain.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   Saved 12_pca_cnn_he_stain.png")

    # Extremes along CNN-PC1
    cpc1    = X_cnn_pca[:, 0]
    top_cnn = np.argsort(cpc1)[-6:][::-1]
    bot_cnn = np.argsort(cpc1)[:6]
    fig, axes = plt.subplots(2, 6, figsize=(16, 6))
    for ax, idx in zip(axes[0], top_cnn):
        ax.imshow(images[idx]);  ax.set_title(f"{cpc1[idx]:.0f}", fontsize=8);  ax.axis("off")
    for ax, idx in zip(axes[1], bot_cnn):
        ax.imshow(images[idx]);  ax.set_title(f"{cpc1[idx]:.0f}", fontsize=8);  ax.axis("off")
    axes[0][0].set_ylabel("High CNN-PC1", fontsize=10)
    axes[1][0].set_ylabel("Low CNN-PC1",  fontsize=10)
    plt.suptitle("Extreme Images along CNN PC1 (ResNet18)", fontsize=13)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "13_cnn_extremes_pc1.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   Saved 13_cnn_extremes_pc1.png")

    # Save feature arrays (save BEFORE t-SNE so they're always available)
    np.save(VIZ_DIR / "cnn_features_resnet18.npy", X_cnn)
    np.save(VIZ_DIR / "cnn_pca50.npy",            X_cnn_pca)
    print("   Saved .npy feature arrays for reuse")

    # ── t-SNE on CNN features ──────────────────────────────────────────────
    print("   t-SNE on CNN features (top-20 PCs) …")
    X_tsne_in = X_cnn_pca[:, :20]
    tsne      = TSNE(n_components=2, perplexity=30, random_state=42,
                     max_iter=1000, learning_rate="auto", init="pca")
    X_tsne    = tsne.fit_transform(X_tsne_in)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    data_cols = [brightness, r_mean, g_mean]
    col_labels = ["Mean brightness", "Mean red", "Mean green"]
    cmaps      = ["plasma", "Reds", "Greens"]
    for ax, vals, label, cmap in zip(axes, data_cols, col_labels, cmaps):
        sc = ax.scatter(X_tsne[:, 0], X_tsne[:, 1],
                        c=vals, cmap=cmap, s=6, alpha=0.6)
        plt.colorbar(sc, ax=ax, label=label)
        ax.set_title(f"Colour: {label}")
        ax.set_xlabel("t-SNE 1");  ax.set_ylabel("t-SNE 2")
    plt.suptitle("t-SNE of ResNet18 CNN Features – B Cells", fontsize=13)
    plt.tight_layout()
    fig.savefig(VIZ_DIR / "14_tsne_cnn.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   Saved 14_tsne_cnn.png")

    np.save(VIZ_DIR / "tsne_cnn.npy",  X_tsne)
    cnn_ok = True

except ImportError as e:
    print(f"   PyTorch not available ({e}) – skipping CNN section")
    cnn_ok = False

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"Done.  Visualisations → {VIZ_DIR}/")
print("=" * 60)
saved = sorted(VIZ_DIR.glob("*.png"))
for f in saved:
    print(f"   {f.name}")

print(f"\nDataset quick stats")
print(f"   N images        : {N}")
print(f"   Image size      : {W}×{H} px")
print(f"   Mean brightness : {brightness.mean():.1f}  (std {brightness.std():.1f})")
print(f"   Mean R/G/B      : {r_mean.mean():.1f} / {g_mean.mean():.1f} / {b_mean.mean():.1f}")
n_raw_pcs_90 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_)*100, 90)) + 1
print(f"   Raw-pixel PCs for 90% var: {n_raw_pcs_90}")
if cnn_ok:
    n_cnn_pcs_90 = int(np.searchsorted(np.cumsum(pca_cnn.explained_variance_ratio_)*100, 90)) + 1
    print(f"   CNN-feature PCs for 90% var: {n_cnn_pcs_90}")
