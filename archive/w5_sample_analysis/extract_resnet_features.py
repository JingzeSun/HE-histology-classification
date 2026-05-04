"""
Extract ResNet18 immune model features for PCA analysis.
Saves files to pca/features/immune/ in the format expected
by pca_evaluation.py:
  - cnn_pca_coords.npy   (N, n_components)
  - cnn_evr.npy          (explained variance ratio)
  - labels.npy           (N,) string array of subtype names
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from PIL import Image
from pathlib import Path
import os

# ── CONFIG — edit these ───────────────────────────────────────────────────────
WEIGHTS_PATH = "h_model_outputs/l2_immune/best_model.pth"  # your trained immune ResNet
SPLIT_DIR    = "h_data_splits"
N_COMPONENTS = 50     # how many PCA dims to save
BATCH_SIZE   = 64
NUM_WORKERS  = 0
IMG_SIZE     = 224
# ─────────────────────────────────────────────────────────────────────────────

IMMUNE_CLASSES = ["CD4+_T_Cells", "CD8+_T_Cells", "B_Cells",
                  "Macrophages_1", "Macrophages_2"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

DEVICE = (torch.device("mps")  if torch.backends.mps.is_available() else
          torch.device("cuda") if torch.cuda.is_available() else
          torch.device("cpu"))

print(f"Using device: {DEVICE}")


class CellImageDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, row["subtype"]   # return subtype name as label


def build_feature_extractor():
    """Load trained ResNet18, strip the FC head, return feature extractor."""
    model = models.resnet18(weights=None)

    # Rebuild head to match training (5 immune classes)
    model.fc = nn.Linear(model.fc.in_features, len(IMMUNE_CLASSES))

    # Load your trained weights
    state = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)

    # Remove final FC layer — everything before it gives 512-d features
    feature_extractor = nn.Sequential(*list(model.children())[:-1])
    feature_extractor.eval().to(DEVICE)
    return feature_extractor


def extract_features(feature_extractor, loader):
    all_feats, all_labels = [], []
    with torch.no_grad():
        for imgs, subtypes in loader:
            imgs = imgs.to(DEVICE)
            feats = feature_extractor(imgs)        # (batch, 512, 1, 1)
            feats = feats.squeeze(-1).squeeze(-1)  # (batch, 512)
            all_feats.append(feats.cpu().numpy())
            all_labels.extend(subtypes)
    return np.concatenate(all_feats, axis=0), np.array(all_labels)


def main():
    # Load the immune test split
    df_test = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))
    df_immune = df_test[df_test["lineage"] == "Immune"].copy()

    print(f"Immune test samples: {len(df_immune)}")
    for cls in IMMUNE_CLASSES:
        n = (df_immune["subtype"] == cls).sum()
        print(f"  {cls:<25}: {n}")

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    dataset = CellImageDataset(df_immune, transform)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=NUM_WORKERS)

    print("\nExtracting ResNet18 features...")
    feature_extractor = build_feature_extractor()
    features, labels  = extract_features(feature_extractor, loader)
    print(f"Raw features shape: {features.shape}")  # (N, 512)

    # Standardise then PCA
    print(f"Running PCA (n_components={N_COMPONENTS})...")
    scaler   = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    coords = pca.fit_transform(features_scaled)
    evr    = pca.explained_variance_ratio_

    cum90 = int(np.searchsorted(np.cumsum(evr) * 100, 90)) + 1
    print(f"PCs needed for 90% variance: {cum90}")
    print(f"Variance explained by PC1+PC2: {evr[:2].sum()*100:.1f}%")

    # Save in the format pca_evaluation.py expects
    out_dir = Path("pca/features/immune")
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "cnn_pca_coords.npy", coords)
    np.save(out_dir / "cnn_evr.npy", evr)
    np.save(out_dir / "labels.npy", labels)

    print(f"\nSaved to {out_dir}/")
    print("  cnn_pca_coords.npy")
    print("  cnn_evr.npy")
    print("  labels.npy")
    print("\nNow run:")
    print("  python pca/pca_evaluation.py --lineage immune")


if __name__ == "__main__":
    main()
