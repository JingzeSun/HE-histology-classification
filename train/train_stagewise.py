import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

import config
from data_utils import _is_valid_folder

# ============================================================
# CONFIG — Based on teammate's code simplified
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
LINEAGE_AUGMENTATION = "moderate"  # Options: "minimal", "moderate", "strong"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============================================================
# DATASET
# ============================================================
class CellImageDataset(Dataset):
    def __init__(self, samples, label_col, transform=None):
        self.samples = samples  # List of (img_path, lineage_label, subtype_label)
        self.label_col = label_col  # 'lineage_label' or 'subtype_label'
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lineage_label, subtype_label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        if self.label_col == 'lineage_label':
            label = lineage_label
        elif self.label_col == 'subtype_label':
            label = subtype_label
        else:
            raise ValueError(f"Unknown label_col: {self.label_col}")
        return img, label

# ============================================================
# TRANSFORMS
# ============================================================
def auto_select_lineage_augmentation(train_samples):
    """
    Automatically select lineage augmentation strategy based on dataset characteristics.
    """
    num_samples = len(train_samples)

    # Analyze class distribution
    lineage_counts = {}
    for sample in train_samples:
        img_path, lineage_label, subtype_label = sample
        lineage_counts[lineage_label] = lineage_counts.get(lineage_label, 0) + 1

    num_classes = len(lineage_counts)
    min_class_samples = min(lineage_counts.values())
    max_class_samples = max(lineage_counts.values())
    class_imbalance_ratio = max_class_samples / min_class_samples

    print(f"  Dataset analysis: {num_samples} samples, {num_classes} classes")
    print(f"  Class distribution: {lineage_counts}")
    print(f"  Imbalance ratio: {class_imbalance_ratio:.1f}")

    # Decision logic
    if num_samples < 1000:
        # Very small dataset - use minimal augmentation to prevent overfitting
        strategy = "minimal"
        reason = "Small dataset (<1000 samples) - minimal augmentation to prevent overfitting"
    elif num_samples < 5000:
        # Medium dataset - use moderate augmentation
        if class_imbalance_ratio > 5:
            strategy = "minimal"  # High imbalance, be conservative
            reason = "Medium dataset with high imbalance - conservative augmentation"
        else:
            strategy = "moderate"
            reason = "Medium dataset - balanced moderate augmentation"
    else:
        # Large dataset - can use stronger augmentation
        if class_imbalance_ratio > 3:
            strategy = "moderate"  # Some imbalance, moderate augmentation
            reason = "Large dataset with moderate imbalance - moderate augmentation"
        else:
            strategy = "strong"  # Well-balanced large dataset
            reason = "Large well-balanced dataset - strong augmentation for robustness"

    print(f"  Auto-selected augmentation: {strategy} ({reason})")
    return strategy

def get_train_transform_lineage(augmentation_strategy="moderate"):
    """Adaptive augmentation for lineage classification based on strategy"""
    if augmentation_strategy == "minimal":
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.95, 1.0)),  # Very conservative
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    elif augmentation_strategy == "moderate":
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),  # Moderate cropping
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),  # Moderate rotation
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),  # Mild blur
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    elif augmentation_strategy == "strong":
        # Same as subtype augmentation
        return get_train_transform_subtype()
    else:
        raise ValueError(f"Unknown augmentation strategy: {augmentation_strategy}")

def get_train_transform_subtype():
    """Stronger augmentation for subtype classification - helps with fine-grained distinctions"""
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
# DATA LOADING
# ============================================================
def create_balanced_loader(samples, label_col, batch_size, is_training=True, lineage_augmentation_strategy="moderate"):
    """Create a DataLoader with balanced sampling"""
    if is_training:
        # Calculate class weights for balanced sampling
        labels = []
        for sample in samples:
            img_path, lineage_label, subtype_label = sample
            if label_col == 'lineage_label':
                labels.append(lineage_label)
            elif label_col == 'subtype_label':
                labels.append(subtype_label)

        class_counts = np.bincount(labels)
        class_weights = 1.0 / class_counts
        sample_weights = [class_weights[label] for label in labels]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

        # Choose transform based on label type
        if label_col == 'lineage_label':
            transform = get_train_transform_lineage(lineage_augmentation_strategy)
        else:  # subtype_label
            transform = get_train_transform_subtype()

        dataset = CellImageDataset(samples, label_col, transform)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=NUM_WORKERS)
    else:
        dataset = CellImageDataset(samples, label_col, get_eval_transform())
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

def prepare_data(include_hybrid=False):
    """Collect all samples, build global label indices, split 70/15/15 into train/val/test."""
    VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    # Build global label lists and mappings
    lineage_names = list(config.LINEAGES)
    all_subtypes = []
    for lineage in config.LINEAGES:
        all_subtypes.extend(config.SUBTYPE_MAP[lineage])
    if include_hybrid:
        lineage_names.append(config.HYBRID_LINEAGE)
        all_subtypes.extend(config.HYBRID_SUBTYPES)

    lineage_to_idx = {name: idx for idx, name in enumerate(lineage_names)}
    subtype_to_idx = {name: idx for idx, name in enumerate(all_subtypes)}

    # Walk data root and collect all samples
    all_samples = []
    for folder_path in sorted(config.DATA_ROOT.iterdir()):
        if not folder_path.is_dir():
            continue
        folder_name = folder_path.name
        if not _is_valid_folder(folder_name, include_hybrid):
            continue
        canonical = config.FOLDER_TO_CANONICAL.get(folder_name, folder_name)
        lineage = config.SUBTYPE_TO_LINEAGE.get(canonical)
        if lineage is None or lineage not in lineage_to_idx:
            continue
        lineage_idx = lineage_to_idx[lineage]
        subtype_idx = subtype_to_idx[canonical]
        for img_path in sorted(folder_path.iterdir()):
            if img_path.suffix.lower() in VALID_SUFFIXES:
                all_samples.append((img_path, lineage_idx, subtype_idx))

    if not all_samples:
        raise RuntimeError(f"No valid samples found in {config.DATA_ROOT}")

    print(f"  Total samples collected: {len(all_samples)}")

    # Stratified split: 70% train, 15% val, 15% test
    lineage_labels = [s[1] for s in all_samples]
    train_idx, temp_idx = train_test_split(
        list(range(len(all_samples))), train_size=0.70,
        stratify=lineage_labels, random_state=RANDOM_SEED
    )
    temp_labels = [lineage_labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50,
        stratify=temp_labels, random_state=RANDOM_SEED
    )

    processed_train = [all_samples[i] for i in train_idx]
    processed_val   = [all_samples[i] for i in val_idx]
    processed_test  = [all_samples[i] for i in test_idx]
    return processed_train, processed_val, processed_test, all_subtypes, lineage_names

# ============================================================
# TRAINING FUNCTIONS
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    t0 = time.time()

    for step, (images, labels) in enumerate(loader, 1):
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

        if step % 10 == 0 or step == len(loader):
            print(f"    train batch {step}/{len(loader)} | "
                  f"loss={running_loss/total:.4f} | "
                  f"acc={correct/total:.4f} | "
                  f"time={time.time()-t0:.1f}s")

    return running_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    t0 = time.time()

    for step, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        if step % 10 == 0 or step == len(loader):
            print(f"    eval  batch {step}/{len(loader)} | "
                  f"loss={running_loss/total:.4f} | "
                  f"acc={correct/total:.4f} | "
                  f"time={time.time()-t0:.1f}s")

    return running_loss / total, correct / total

# ============================================================
# MODEL BUILDER
# ============================================================
def build_model(num_classes, device):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=DROPOUT),
        nn.Linear(num_ftrs, num_classes)
    )
    return model.to(device)

def train_model(model_name, train_samples, val_samples, test_samples, label_col, label_names, device, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    num_classes = len(label_names)

    print(f"\n{'='*60}")
    print(f"TRAINING: {model_name}")
    print(f"  Classes: {num_classes} — {label_names}")
    print(f"  Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")
    print(f"  Backbone LR: {BACKBONE_LR} | Head LR: {HEAD_LR}")
    print(f"  Label smoothing: {LABEL_SMOOTHING} | Dropout: {DROPOUT}")

    # Augmentation selection
    lineage_augmentation_strategy = LINEAGE_AUGMENTATION
    if label_col == 'lineage_label':
        lineage_augmentation_strategy = auto_select_lineage_augmentation(train_samples)

    # Augmentation info
    if label_col == 'lineage_label':
        print(f"  Augmentation: {lineage_augmentation_strategy} (lineage classification)")
    else:
        print(f"  Augmentation: strong (subtype classification)")

    print(f"{'='*60}")

    train_loader = create_balanced_loader(train_samples, label_col, BATCH_SIZE, is_training=True, lineage_augmentation_strategy=lineage_augmentation_strategy)
    val_loader = create_balanced_loader(val_samples, label_col, BATCH_SIZE, is_training=False, lineage_augmentation_strategy=lineage_augmentation_strategy)
    test_loader = create_balanced_loader(test_samples, label_col, BATCH_SIZE, is_training=False, lineage_augmentation_strategy=lineage_augmentation_strategy)

    model = build_model(num_classes, device)

    backbone_params = [p for name, p in model.named_parameters() if 'fc' not in name]
    head_params = [p for name, p in model.named_parameters() if 'fc' in name]

    optimizer = optim.Adam([
        {'params': backbone_params, 'lr': BACKBONE_LR},
        {'params': head_params, 'lr': HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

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
        gap = train_acc - val_acc
        print(f"  Epoch {epoch:2d}/{EPOCHS} ({elapsed:.0f}s) | "
              f"Train: {train_loss:.4f} / {train_acc:.4f} | "
              f"Val: {val_loss:.4f} / {val_acc:.4f} | "
              f"Gap: {gap:.3f} | LR: {lrs[0]:.2e}")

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

    model.load_state_dict(torch.load(os.path.join(save_dir, "best_model.pth"), map_location=device, weights_only=True))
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

    # Analyze training and provide suggestions
    analyze_stagewise_training(history, model_name, test_acc, best_val_acc)

    pred_df = pd.DataFrame({
        "true_label": all_labels, "pred_label": all_preds,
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
    ax.set_xticks(range(num_classes)); ax.set_yticks(range(num_classes))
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
        "class_name": label_names, "f1": per_f1, "precision": per_prec, "recall": per_rec
    })
    metrics_df.to_csv(os.path.join(save_dir, "per_class_metrics.csv"), index=False)

    print(f"  All outputs saved to {save_dir}/")
    return model, test_acc, best_val_acc

# ============================================================
# MAIN
# ============================================================
def train_stagewise(device, base_save_dir=str(config.MODEL_ROOT / "stagewise"), include_hybrid=False):
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    os.makedirs(base_save_dir, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Include hybrid classes: {include_hybrid}")

    # Prepare data
    train_samples, val_samples, test_samples, subtype_names, lineage_names = prepare_data(include_hybrid)

    results_summary = []

    # Flat model (all subtypes)
    _, test_acc, best_val = train_model(
        "Flat_Subtype", train_samples, val_samples, test_samples,
        "subtype_label", subtype_names, device,
        os.path.join(base_save_dir, "flat_subtype")
    )
    results_summary.append({"model": "Flat_Subtype", "test_acc": test_acc, "best_val_acc": best_val})

    # Lineage model
    _, test_acc, best_val = train_model(
        "Lineage", train_samples, val_samples, test_samples,
        "lineage_label", lineage_names, device,
        os.path.join(base_save_dir, "lineage")
    )
    results_summary.append({"model": "Lineage", "test_acc": test_acc, "best_val_acc": best_val})

    # Subtype models per lineage
    for lineage_idx, lineage_name in enumerate(lineage_names):
        lineage_train = [s for s in train_samples if s[1] == lineage_idx]
        lineage_val = [s for s in val_samples if s[1] == lineage_idx]
        lineage_test = [s for s in test_samples if s[1] == lineage_idx]

        if not lineage_train:
            print(f"Skipping {lineage_name}: no training samples")
            continue

        subtype_names_lineage = config.SUBTYPE_MAP[lineage_name]

        # Remap global subtype indices to local 0-based indices for this lineage
        global_subtype_indices = [subtype_names.index(s) for s in subtype_names_lineage]
        global_to_local = {g: l for l, g in enumerate(global_subtype_indices)}

        def remap(samples):
            return [(p, lin, global_to_local[sub]) for p, lin, sub in samples
                    if sub in global_to_local]

        lineage_train = remap(lineage_train)
        lineage_val = remap(lineage_val)
        lineage_test = remap(lineage_test)

        if not lineage_train:
            print(f"Skipping {lineage_name}: no samples after remapping")
            continue
        _, test_acc, best_val = train_model(
            f"Subtype_{lineage_name}", lineage_train, lineage_val, lineage_test,
            "subtype_label", subtype_names_lineage, device,
            os.path.join(base_save_dir, f"subtype_{lineage_name.lower()}")
        )
        results_summary.append({"model": f"Subtype_{lineage_name}", "test_acc": test_acc, "best_val_acc": best_val})

    print("\n" + "=" * 60)
    print("STAGEWISE TRAINING COMPLETE — SUMMARY")
    print("=" * 60)

    if results_summary:
        summary_df = pd.DataFrame(results_summary)
        print(summary_df.to_string(index=False))
        summary_path = os.path.join(base_save_dir, "results_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\nResults saved: {summary_path}")

    print(f"All outputs in: {base_save_dir}/")
    return results_summary

def analyze_stagewise_training(history, model_name, test_acc, best_val_acc):
    """
    Analyze stagewise training and provide suggestions.
    """
    if len(history["epoch"]) < 3:
        return

    train_losses = history["train_loss"]
    val_losses = history["val_loss"]
    val_accs = history["val_acc"]

    # Basic analysis
    final_train_loss = train_losses[-1]
    final_val_loss = val_losses[-1]
    final_val_acc = val_accs[-1]

    improvement = (val_accs[0] - final_val_acc) / val_accs[0] if val_accs[0] > 0 else 0

    print(f"\n  {model_name} Analysis:")
    print(f"    Final train loss: {final_train_loss:.4f}")
    print(f"    Final val loss: {final_val_loss:.4f}")
    print(f"    Final val acc: {final_val_acc:.4f}")
    print(f"    Test acc: {test_acc:.4f}")
    print(f"    Accuracy improvement: {improvement:+.1%}")

    suggestions = []

    # Overfitting check
    if final_train_loss < final_val_loss * 0.8:
        suggestions.append("Overfitting detected - try increasing dropout or reducing model capacity")

    # Performance check
    if test_acc < 0.7:
        suggestions.append("Low accuracy - try increasing epochs, adjusting learning rate, or using data augmentation")
    elif test_acc > 0.9:
        suggestions.append("Excellent performance - model is well-trained")

    # Convergence check
    if len(val_accs) >= 5 and val_accs[-1] < max(val_accs):
        suggestions.append("Validation accuracy decreased - check for overfitting or try early stopping")

    if suggestions:
        print("    Suggestions:")
        for suggestion in suggestions:
            print(f"      - {suggestion}")
    else:
        print("    No major issues detected.")