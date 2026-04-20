"""
Hierarchical Classification Pipeline — Step 2: Train All Models
================================================================

Trains 5 models using either ResNet18 or ViT-B/16 backbone.
You choose which models (and backbone) to train at runtime.
Already-trained models are NOT retrained (outputs persist on disk).

Usage:
    python step2_train.py
    Then choose backbone: 'resnet18' or 'vit_b16'
    Then choose models:   '1 2 3' or 'all'

Models:
  1 = Flat (14 classes)
  2 = Level 1 — Lineage (3 classes)
  3 = Level 2 — Immune (5 classes)
  4 = Level 2 — Stromal (5 classes)
  5 = Level 2 — Tumor (4 classes)

Prerequisites:
    Run step1_split.py first to generate h_data_splits/
"""

import os
import platform
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score


# ============================================================
# BACKBONE FACTORY
# ============================================================
def build_backbone(backbone_name: str, num_classes: int) -> torch.nn.Module:
    """Build a pretrained backbone and replace its classification head.

    Supported backbones:
      - 'resnet18'  : torchvision ResNet-18 (ImageNet1K_V1)
      - 'vit_b16'   : torchvision ViT-B/16 (ImageNet1K_V1)
    """
    if backbone_name == "resnet18":
        model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone_name == "vit_b16":
        model = tv_models.vit_b_16(weights=tv_models.ViT_B_16_Weights.IMAGENET1K_V1)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unknown backbone: {backbone_name!r}. Choose 'resnet18' or 'vit_b16'.")
    return model


def get_optimizer(backbone_name: str, model: nn.Module) -> torch.optim.Optimizer:
    """Differential LR: lower LR for pre-trained body, higher for head."""
    if backbone_name == "resnet18":
        body_params = [p for name, p in model.named_parameters() if 'fc' not in name]
        head_params = list(model.fc.parameters())
    else:  # vit_b16
        body_params = [p for name, p in model.named_parameters() if 'heads' not in name]
        head_params = list(model.heads.parameters())
    return optim.Adam(
        [{'params': body_params, 'lr': BACKBONE_LR},
         {'params': head_params, 'lr': HEAD_LR}],
        weight_decay=WEIGHT_DECAY,
    )

# ============================================================
# CONFIG
# ============================================================
SPLIT_DIR = "h_data_splits"
BASE_SAVE_DIR = "h_model_outputs"
IMG_SIZE = 224
BATCH_SIZE = 64
# Auto-detect: Windows needs 0 workers to avoid multiprocessing issues
NUM_WORKERS = 0 if platform.system() == "Windows" else 4
BACKBONE_LR = 1e-4
HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 40
PATIENCE = 8
RANDOM_SEED = 3888

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

HIERARCHY = {
    "Tumor": ["Invasive_Tumor", "Prolif_Invasive_Tumor", "DCIS_1", "DCIS_2"],
    "Immune": ["CD4+_T_Cells", "CD8+_T_Cells", "B_Cells", "Macrophages_1", "Macrophages_2"],
    "Stromal": ["Stromal", "Endothelial", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Perivascular-Like"],
}


# ============================================================
# DATASET
# ============================================================
class CellImageDataset(Dataset):
    def __init__(self, df, label_col, transform=None):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        label = int(row[self.label_col])
        if self.transform:
            img = self.transform(img)
        return img, label


# ============================================================
# TRAINING FUNCTIONS
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def train_model(model_name, train_df, val_df, test_df, label_col, label_names,
                weights_tensor, device, save_dir, backbone="resnet18"):
    """Train a single model end-to-end with the chosen backbone."""

    os.makedirs(save_dir, exist_ok=True)
    num_classes = len(label_names)

    print(f"\n{'='*60}")
    print(f"TRAINING: {model_name}")
    print(f"  Backbone: {backbone}")
    print(f"  Classes: {num_classes} — {label_names}")
    print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"{'='*60}")

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_dataset = CellImageDataset(train_df, label_col, train_transform)
    val_dataset = CellImageDataset(val_df, label_col, eval_transform)
    test_dataset = CellImageDataset(test_df, label_col, eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = build_backbone(backbone, num_classes)
    model = model.to(device)

    optimizer = get_optimizer(backbone, model)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        lrs = scheduler.get_last_lr()
        print(f"  Epoch {epoch:2d}/{EPOCHS} ({elapsed:.0f}s) | "
              f"Train: {train_loss:.4f} / {train_acc:.4f} | "
              f"Val: {val_loss:.4f} / {val_acc:.4f} | "
              f"LR: {lrs[0]:.2e}")

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch}")
                break

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(save_dir, "training_history.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(hist_df["epoch"], hist_df["train_loss"], "o-", markersize=3, label="Train")
    ax1.plot(hist_df["epoch"], hist_df["val_loss"], "o-", markersize=3, label="Val")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title(f"{model_name} — Loss")
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(hist_df["epoch"], hist_df["train_acc"], "o-", markersize=3, label="Train")
    ax2.plot(hist_df["epoch"], hist_df["val_acc"], "o-", markersize=3, label="Val")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title(f"{model_name} — Accuracy")
    ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # --- TEST EVALUATION ---
    model.load_state_dict(torch.load(os.path.join(save_dir, "best_model.pth"),
                                      map_location=device, weights_only=True))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    test_acc = (all_preds == all_labels).mean()
    print(f"\n  {model_name} — Test Accuracy: {test_acc:.4f} (best val: {best_val_acc:.4f})")

    pred_df = pd.DataFrame({
        "true_label": all_labels,
        "pred_label": all_preds,
        "true_class": [label_names[l] for l in all_labels],
        "pred_class": [label_names[p] for p in all_preds],
        "confidence": all_probs.max(axis=1)
    })
    pred_df.to_csv(os.path.join(save_dir, "test_predictions.csv"), index=False)

    prob_df = pd.DataFrame(all_probs, columns=label_names)
    prob_df.to_csv(os.path.join(save_dir, "test_probabilities.csv"), index=False)

    report = classification_report(all_labels, all_preds, target_names=label_names, digits=4)
    print(report)
    with open(os.path.join(save_dir, "classification_report.txt"), "w") as f:
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n{report}")

    cm = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_df.to_csv(os.path.join(save_dir, "confusion_matrix.csv"))

    fig, ax = plt.subplots(figsize=(max(8, num_classes * 0.9), max(6, num_classes * 0.8)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(label_names, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{model_name} — Normalized Confusion Matrix", fontweight="bold")
    for i in range(num_classes):
        for j in range(num_classes):
            val = cm_norm[i, j]
            if val > 0.01:
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=color)
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    per_f1 = f1_score(all_labels, all_preds, average=None)
    per_prec = precision_score(all_labels, all_preds, average=None, zero_division=0)
    per_rec = recall_score(all_labels, all_preds, average=None, zero_division=0)
    metrics_df = pd.DataFrame({
        "class_name": label_names,
        "f1": per_f1, "precision": per_prec, "recall": per_rec
    })
    metrics_df.to_csv(os.path.join(save_dir, "per_class_metrics.csv"), index=False)

    print(f"  All outputs saved to {save_dir}/")
    return model, test_acc, best_val_acc


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    os.makedirs(BASE_SAVE_DIR, exist_ok=True)

    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
        print("Using device: MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        print(f"Using device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        DEVICE = torch.device("cpu")
        print("Using device: CPU")

    print(f"NUM_WORKERS: {NUM_WORKERS}")

    # --- Model selection menu ---
    # --- Backbone selection ---
    print("\nAvailable backbones:")
    print("  resnet18  — ResNet-18 (fast, lower VRAM)")
    print("  vit_b16   — ViT-B/16  (larger, usually higher accuracy)")
    print()
    backbone_choice = input("Backbone? (resnet18 / vit_b16) [default: resnet18]: ").strip().lower()
    if backbone_choice not in ("resnet18", "vit_b16"):
        backbone_choice = "resnet18"
    print(f"Using backbone: {backbone_choice}")

    # --- Model selection ---
    print("\nAvailable models:")
    print("  1 = Flat (14 classes)")
    print("  2 = Level 1 — Lineage (3 classes)")
    print("  3 = Level 2 — Immune (5 classes)")
    print("  4 = Level 2 — Stromal (5 classes)")
    print("  5 = Level 2 — Tumor (4 classes)")
    print("  all = Train all models")
    print()

    choice = input("Which models to train? (e.g. '1 2 3' or 'all'): ").strip().lower()

    if choice == "all":
        models_to_train = {1, 2, 3, 4, 5}
    else:
        models_to_train = set()
        for token in choice.split():
            if token.isdigit() and 1 <= int(token) <= 5:
                models_to_train.add(int(token))

    if not models_to_train:
        print("No valid model selected. Exiting.")
        exit()

    print(f"\nWill train models: {sorted(models_to_train)}")

    # Load splits
    df_train = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
    df_val = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
    df_test = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))

    results_summary = []
    L2_LINEAGES = [("Immune", 3), ("Stromal", 4), ("Tumor", 5)]

    # --- Model 1: Flat ---
    if 1 in models_to_train:
        flat_labels = pd.read_csv(os.path.join(SPLIT_DIR, "label_map_flat.csv"))
        flat_label_names = flat_labels.sort_values("label")["class_name"].tolist()
        flat_weights = pd.read_csv(os.path.join(SPLIT_DIR, "weights_flat.csv"))
        flat_weights_t = torch.tensor(flat_weights["weight"].values, dtype=torch.float32).to(DEVICE)

        _, test_acc, best_val = train_model(
            "Flat_14class", df_train, df_val, df_test,
            "flat_label", flat_label_names, flat_weights_t, DEVICE,
            os.path.join(BASE_SAVE_DIR, f"flat_{backbone_choice}"), backbone=backbone_choice
        )
        results_summary.append({"model": "Flat_14class", "test_acc": test_acc, "best_val_acc": best_val})

    # --- Model 2: Level 1 ---
    if 2 in models_to_train:
        l1_labels = pd.read_csv(os.path.join(SPLIT_DIR, "label_map_l1.csv"))
        l1_label_names = l1_labels.sort_values("label")["lineage"].tolist()
        l1_weights = pd.read_csv(os.path.join(SPLIT_DIR, "weights_l1.csv"))
        l1_weights_t = torch.tensor(l1_weights["weight"].values, dtype=torch.float32).to(DEVICE)

        _, test_acc, best_val = train_model(
            "L1_Lineage", df_train, df_val, df_test,
            "l1_label", l1_label_names, l1_weights_t, DEVICE,
            os.path.join(BASE_SAVE_DIR, f"l1_lineage_{backbone_choice}"), backbone=backbone_choice
        )
        results_summary.append({"model": "L1_Lineage", "test_acc": test_acc, "best_val_acc": best_val})

    # --- Models 3-5: Level 2 ---
    for lineage, model_num in L2_LINEAGES:
        if model_num in models_to_train:
            l2_labels = pd.read_csv(os.path.join(SPLIT_DIR, f"label_map_l2_{lineage}.csv"))
            l2_label_names = l2_labels.sort_values("label")["class_name"].tolist()
            l2_weights = pd.read_csv(os.path.join(SPLIT_DIR, f"weights_l2_{lineage}.csv"))
            l2_weights_t = torch.tensor(l2_weights["weight"].values, dtype=torch.float32).to(DEVICE)

            train_lin = df_train[df_train["lineage"] == lineage].copy()
            val_lin = df_val[df_val["lineage"] == lineage].copy()
            test_lin = df_test[df_test["lineage"] == lineage].copy()

            _, test_acc, best_val = train_model(
                f"L2_{lineage}", train_lin, val_lin, test_lin,
                "l2_label", l2_label_names, l2_weights_t, DEVICE,
                os.path.join(BASE_SAVE_DIR, f"l2_{lineage.lower()}_{backbone_choice}"),
                backbone=backbone_choice
            )
            results_summary.append({"model": f"L2_{lineage}", "test_acc": test_acc, "best_val_acc": best_val})

    # --- Summary ---
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE — SUMMARY")
    print("=" * 60)

    if results_summary:
        summary_df = pd.DataFrame(results_summary)
        print(summary_df.to_string(index=False))

        summary_path = os.path.join(BASE_SAVE_DIR, "results_summary.csv")
        if os.path.exists(summary_path):
            existing = pd.read_csv(summary_path)
            trained_names = summary_df["model"].tolist()
            existing = existing[~existing["model"].isin(trained_names)]
            summary_df = pd.concat([existing, summary_df], ignore_index=True)
        summary_df.to_csv(summary_path, index=False)
        print(f"\nResults saved/updated: {summary_path}")

    print(f"All outputs in: {BASE_SAVE_DIR}/")
