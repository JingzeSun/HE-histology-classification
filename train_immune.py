"""
Train Immune Subtype Classifier Only (Fast Version)
=====================================================
Only scans Immune cell folders — much faster startup.
Trains ResNet18 on:
    B_Cells, CD4+_T_Cells, CD8+_T_Cells, Macrophages, Mast_Cells

Outputs saved to: saved_models/stagewise/subtype_immune/

Usage:
    python train_immune.py
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd

import config

# ============================================================
# CONFIG
# ============================================================
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 0
BACKBONE_LR = 3e-5
HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
DROPOUT = 0.3
EPOCHS = 50
PATIENCE = 12
RANDOM_SEED = 3888

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Map folder name → canonical subtype name
IMMUNE_FOLDERS = {
    "B_Cells":      "B_Cells",
    "CD4+_T_Cells": "CD4+_T_Cells",
    "CD8+_T_Cells": "CD8+_T_Cells",
    "Macrophages_1":"Macrophages",
    "Macrophages_2":"Macrophages",
    "Mast_Cells":   "Mast_Cells",
}
IMMUNE_SUBTYPES = ["B_Cells", "CD4+_T_Cells", "CD8+_T_Cells", "Macrophages", "Mast_Cells"]


# ============================================================
# DATASET
# ============================================================
class CellDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples  # list of (path, label_idx)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ============================================================
# TRANSFORMS
# ============================================================
def get_train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ============================================================
# DATA — only scans the 5 Immune folders
# ============================================================
def prepare_immune_data():
    subtype_to_idx = {s: i for i, s in enumerate(IMMUNE_SUBTYPES)}
    VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    all_samples = []
    print("\nScanning Immune folders:")
    for folder_name, canonical in IMMUNE_FOLDERS.items():
        folder_path = config.DATA_ROOT / folder_name
        if not folder_path.exists():
            print(f"  WARNING: {folder_path} not found, skipping")
            continue
        label_idx = subtype_to_idx[canonical]
        imgs = [p for p in sorted(folder_path.iterdir())
                if p.suffix.lower() in VALID_SUFFIXES]
        print(f"  {folder_name} -> {canonical}: {len(imgs)} images")
        for p in imgs:
            all_samples.append((p, label_idx))

    print(f"\nTotal Immune samples: {len(all_samples)}")

    labels = [s[1] for s in all_samples]
    train_idx, temp_idx = train_test_split(
        range(len(all_samples)), train_size=0.70,
        stratify=labels, random_state=RANDOM_SEED
    )
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        list(temp_idx), test_size=0.50,
        stratify=temp_labels, random_state=RANDOM_SEED
    )

    train_s = [all_samples[i] for i in train_idx]
    val_s   = [all_samples[i] for i in val_idx]
    test_s  = [all_samples[i] for i in test_idx]
    print(f"Split -> Train: {len(train_s)} | Val: {len(val_s)} | Test: {len(test_s)}")
    return train_s, val_s, test_s


def make_loader(samples, is_train):
    transform = get_train_transform() if is_train else get_eval_transform()
    dataset = CellDataset(samples, transform)
    if is_train:
        labels = [s[1] for s in samples]
        counts = np.bincount(labels)
        weights = 1.0 / counts
        sample_weights = [weights[l] for l in labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
        return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)


# ============================================================
# MODEL
# ============================================================
def build_model(num_classes, device):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=DROPOUT), nn.Linear(num_ftrs, num_classes))
    return model.to(device)


# ============================================================
# TRAIN / EVAL
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for step, (imgs, labels) in enumerate(loader, 1):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * imgs.size(0)
        correct  += out.max(1)[1].eq(labels).sum().item()
        total    += imgs.size(0)
        if step % 50 == 0 or step == len(loader):
            print(f"    batch {step}/{len(loader)} | loss={loss_sum/total:.4f} | acc={correct/total:.4f}")
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss_sum += criterion(out, labels).item() * imgs.size(0)
        correct  += out.max(1)[1].eq(labels).sum().item()
        total    += imgs.size(0)
    return loss_sum / total, correct / total


# ============================================================
# MAIN
# ============================================================
def main():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")

    save_dir = str(config.MODEL_ROOT / "stagewise" / "subtype_immune")
    os.makedirs(save_dir, exist_ok=True)

    train_s, val_s, test_s = prepare_immune_data()
    train_loader = make_loader(train_s, is_train=True)
    val_loader   = make_loader(val_s,   is_train=False)
    test_loader  = make_loader(test_s,  is_train=False)

    model     = build_model(len(IMMUNE_SUBTYPES), device)
    optimizer = optim.Adam([
        {'params': [p for n, p in model.named_parameters() if 'fc' not in n], 'lr': BACKBONE_LR},
        {'params': [p for n, p in model.named_parameters() if 'fc' in n],     'lr': HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    print(f"\n{'='*60}")
    print(f"TRAINING: Immune Subtype Classifier ({len(IMMUNE_SUBTYPES)} classes)")
    print(f"{'='*60}\n")

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc, patience_counter = 0.0, 0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch}/{EPOCHS}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"  -> Train: {train_loss:.4f} / {train_acc:.4f} | "
              f"Val: {val_loss:.4f} / {val_acc:.4f} | "
              f"Time: {time.time()-t0:.0f}s")

        for k, v in zip(history, [epoch, train_loss, train_acc, val_loss, val_acc]):
            history[k].append(v)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
            print(f"  Saved best model (val_acc={val_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    # Save history & curves
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(save_dir, "training_history.csv"), index=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(hist_df["epoch"], hist_df["train_loss"], "o-", markersize=3, label="Train")
    ax1.plot(hist_df["epoch"], hist_df["val_loss"],   "o-", markersize=3, label="Val")
    ax1.set_title("Loss"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(hist_df["epoch"], hist_df["train_acc"], "o-", markersize=3, label="Train")
    ax2.plot(hist_df["epoch"], hist_df["val_acc"],   "o-", markersize=3, label="Val")
    ax2.set_title("Accuracy"); ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Test evaluation
    model.load_state_dict(torch.load(os.path.join(save_dir, "best_model.pth"),
                                     map_location=device, weights_only=True))
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            out = model(imgs.to(device))
            probs = torch.softmax(out, dim=1)
            all_preds.extend(out.max(1)[1].cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    test_acc   = (all_preds == all_labels).mean()

    print(f"\n{'='*60}")
    print(f"TEST ACCURACY: {test_acc:.4f}  (best val: {best_val_acc:.4f})")
    print(f"{'='*60}")
    report = classification_report(all_labels, all_preds, target_names=IMMUNE_SUBTYPES, digits=4)
    print(report)

    pd.DataFrame({
        "true_label": all_labels, "pred_label": all_preds,
        "true_class": [IMMUNE_SUBTYPES[l] for l in all_labels],
        "pred_class":  [IMMUNE_SUBTYPES[p] for p in all_preds],
        "confidence":  all_probs.max(axis=1)
    }).to_csv(os.path.join(save_dir, "test_predictions.csv"), index=False)

    pd.DataFrame(all_probs, columns=IMMUNE_SUBTYPES).to_csv(
        os.path.join(save_dir, "test_probabilities.csv"), index=False)

    with open(os.path.join(save_dir, "classification_report.txt"), "w") as f:
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n{report}")

    print(f"\nAll outputs saved to: {save_dir}/")
    print("Next: run pca_immune.py")


if __name__ == "__main__":
    main()
