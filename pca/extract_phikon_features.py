"""
Extract Phikon features for immune cells and save in same format
as existing cnn_pca_coords.npy for comparison with ViT/ImageNet features.

Run from project root:
    python pca/extract_phikon_features.py

Saves to pca/features/immune_phikon/
"""

import numpy as np
import torch
from PIL import Image
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel
import os

# ── CONFIG ────────────────────────────────────────────────────────────────────
IMG_DIR = Path("/Users/ayeshamansuri/Documents/DATA3888/DATA3888_GROUP/100")
OUT_DIR = Path("pca/features/immune_phikon")
N_SAMPLES = 800       # per subtype (same as existing analysis)
N_COMPONENTS = 50     # PCA components to save
BATCH_SIZE = 32
RANDOM_SEED = 42
# ─────────────────────────────────────────────────────────────────────────────

IMMUNE_CLASSES = [
    "CD4+_T_Cells", "CD8+_T_Cells", "B_Cells",
    "Macrophages_1", "Macrophages_2"
]

DEVICE = (torch.device("mps")  if torch.backends.mps.is_available() else
          torch.device("cuda") if torch.cuda.is_available() else
          torch.device("cpu"))
print(f"Using device: {DEVICE}")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load Phikon
print("\nLoading Phikon model from HuggingFace...")
processor = AutoImageProcessor.from_pretrained("owkin/phikon")
model     = AutoModel.from_pretrained("owkin/phikon")
model.eval().to(DEVICE)
print("Phikon loaded.")

def extract_batch(images):
    inputs = processor(images=images, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    # CLS token = overall image representation
    return outputs.last_hidden_state[:, 0, :].cpu().numpy()

# Collect image paths
all_features = []
all_labels   = []

for cls in IMMUNE_CLASSES:
    cls_dir = IMG_DIR / cls
    if not cls_dir.exists():
        print(f"  WARNING: {cls_dir} not found — skipping")
        continue

    paths = sorted(cls_dir.glob("*.png"))
    rng   = np.random.default_rng(RANDOM_SEED)
    if len(paths) > N_SAMPLES:
        paths = [paths[i] for i in rng.choice(len(paths), N_SAMPLES, replace=False)]

    print(f"\n  {cls}: {len(paths)} images")

    cls_features = []
    for i in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[i:i+BATCH_SIZE]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        feats  = extract_batch(images)
        cls_features.append(feats)
        print(f"    batch {i//BATCH_SIZE + 1}/{(len(paths)-1)//BATCH_SIZE + 1} done", end="\r")

    cls_features = np.concatenate(cls_features, axis=0)
    all_features.append(cls_features)
    all_labels.extend([cls] * len(paths))
    print(f"    {cls_features.shape[1]}-d features extracted for {len(paths)} images")

features = np.concatenate(all_features, axis=0)
labels   = np.array(all_labels)
print(f"\nTotal features shape: {features.shape}")

# PCA
print(f"Running PCA (n_components={N_COMPONENTS})...")
scaler  = StandardScaler()
features_scaled = scaler.fit_transform(features)

pca    = PCA(n_components=N_COMPONENTS, random_state=RANDOM_SEED)
coords = pca.fit_transform(features_scaled)
evr    = pca.explained_variance_ratio_

cum90 = int(np.searchsorted(np.cumsum(evr) * 100, 90)) + 1
print(f"PCs for 90% variance: {cum90}")
print(f"Variance explained PC1+PC2: {evr[:2].sum()*100:.1f}%")

# Save in same format as existing features
np.save(OUT_DIR / "cnn_pca_coords.npy", coords)
np.save(OUT_DIR / "cnn_evr.npy", evr)
np.save(OUT_DIR / "labels.npy", labels)

print(f"\nSaved to {OUT_DIR}/")
print("  cnn_pca_coords.npy")
print("  cnn_evr.npy")
print("  labels.npy")
print("\nNow run:")
print("  python pca/pca_evaluation.py --lineage immune --features-dir pca/features/immune_phikon")
