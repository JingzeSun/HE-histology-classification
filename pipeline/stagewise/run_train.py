"""
Hierarchical Pipeline — Stage 2: Train stagewise classifiers.

Trains 5 independent flat classifiers (Flat-14 / L1-Lineage / L2-Tumour / L2-Immune
/ L2-Stromal) using the same backbone family, training loop, and scheduler as
pipeline/baseline/run_train.py so that any quality difference between this pipeline and
the end-to-end baseline reflects the hierarchical-vs-stagewise design choice
rather than incidental hyperparameter drift.

Prereq: run prepare_splits.py first so splits/ contains train/val/test CSVs and
weights_*.csv files.

Usage:
    python -m pipeline.stagewise.run_train --model resnet --models all --epochs 12
    python -m pipeline.stagewise.run_train --model vit --models flat l1 l2-tumour --epochs 12
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Make `pipeline` importable as a top-level package whether the script is run
# directly (`python pipeline/stagewise/run_train.py`) or via `python -m`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from torch.utils.data import Dataset, DataLoader  # noqa: E402
from torchvision import transforms  # noqa: E402

from pipeline.lib import config as baseline_config  # noqa: E402
from pipeline.lib.losses import classification_loss  # noqa: E402
from pipeline.lib.scheduler import build_scheduler  # noqa: E402
from pipeline.lib.checkpoint import load_checkpoint  # noqa: E402
from pipeline.stagewise.models import FlatClassifier, create_flat_model  # noqa: E402

DEVICE = baseline_config.DEVICE
NUM_WORKERS = baseline_config.NUM_WORKERS
IMAGE_SIZE = baseline_config.IMAGE_SIZE
LINEAGES = baseline_config.LINEAGES
SUBTYPE_MAP = baseline_config.SUBTYPE_MAP

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TASK_REGISTRY = ["flat", "l1_lineage", "l2_tumour", "l2_immune", "l2_stromal"]
TASK_ALIASES = {
    "flat": "flat",
    "1": "flat",
    "l1": "l1_lineage",
    "2": "l1_lineage",
    "lineage": "l1_lineage",
    "l2-tumour": "l2_tumour",
    "l2-tumor": "l2_tumour",
    "tumour": "l2_tumour",
    "tumor": "l2_tumour",
    "5": "l2_tumour",
    "l2-immune": "l2_immune",
    "immune": "l2_immune",
    "3": "l2_immune",
    "l2-stromal": "l2_stromal",
    "stromal": "l2_stromal",
    "4": "l2_stromal",
    "all": "all",
}


# Note: FlatClassifier returns {"logits": ...}; the dict shape lets
# evaluation/gradcam.ScoreCAM work without modification. FlatClassifier
# and create_flat_model are imported from .models above.


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

class CellImageDataset(Dataset):
    def __init__(self, df, label_col, transform):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        label = int(row[self.label_col])
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# ------------------------------------------------------------
# Transforms
# ------------------------------------------------------------

def _build_transforms(augment: bool):
    """Same augmentation chain as baseline HierarchicalCellDataset (default crop scale 0.8-1.0)."""
    if not augment:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]), transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    train_t = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_t = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_t, eval_t


# ------------------------------------------------------------
# Task plumbing — what data subset and label column each task uses.
# ------------------------------------------------------------
def _task_spec(task: str, splits_dir: Path):
    """Return (label_col, label_names, weights, df_filter_lineage_or_None)."""
    if task == "flat":
        label_map = pd.read_csv(splits_dir / "label_map_flat.csv").sort_values("label")
        label_names = label_map["class_name"].tolist()
        weights = pd.read_csv(splits_dir / "weights_flat.csv")["weight"].values
        return "flat_label", label_names, weights, None
    if task == "l1_lineage":
        label_map = pd.read_csv(splits_dir / "label_map_l1.csv").sort_values("label")
        label_names = label_map["lineage"].tolist()
        weights = pd.read_csv(splits_dir / "weights_l1.csv")["weight"].values
        return "l1_label", label_names, weights, None
    if task.startswith("l2_"):
        lineage = task.split("_", 1)[1].capitalize()
        if lineage not in SUBTYPE_MAP:
            raise ValueError(f"Unknown L2 lineage: {lineage}. Known: {list(SUBTYPE_MAP)}")
        label_map = pd.read_csv(splits_dir / f"label_map_l2_{lineage}.csv").sort_values("label")
        label_names = label_map["class_name"].tolist()
        weights = pd.read_csv(splits_dir / f"weights_l2_{lineage}.csv")["weight"].values
        return "l2_label", label_names, weights, lineage
    raise ValueError(f"Unknown task: {task}")


def _resolve_tasks(raw_tokens):
    """Map ['all'] / ['1','2'] / ['flat','l2-immune'] -> canonical ['flat',...]."""
    if not raw_tokens:
        return list(TASK_REGISTRY)
    tokens = [t.strip().lower() for t in raw_tokens]
    if any(t == "all" for t in tokens):
        return list(TASK_REGISTRY)
    out = []
    for t in tokens:
        if t in TASK_ALIASES:
            out.append(TASK_ALIASES[t])
        elif t in TASK_REGISTRY:
            out.append(t)
        else:
            raise ValueError(
                f"Unknown task token: {t!r}. "
                f"Use one of {TASK_REGISTRY} (or aliases l1, l2-tumour, l2-immune, l2-stromal, all)."
            )
    seen = set()
    deduped = []
    for t in out:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


# ------------------------------------------------------------
# Optimizer / per-epoch loops.
# Adapted from pipeline/baseline/train/train_end_to_end.py train_epoch / eval_epoch
# but for flat classifier output ({"logits": tensor}).
# ------------------------------------------------------------
def _build_optimizer(model, lr, weight_decay):
    """Differential LR: backbone gets ×0.1, head gets full lr (mirrors baseline)."""
    head_params = list(model.head.parameters())
    head_param_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids]
    return optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.1},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=weight_decay,
    )


def _train_epoch(model, loader, optimizer, scheduler, criterion_kwargs, device, grad_clip_norm=0.0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        out = model(images)
        logits = out["logits"]
        loss = classification_loss(logits, labels, **criterion_kwargs)
        loss.backward()
        if grad_clip_norm > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return total_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def _eval_epoch(model, loader, criterion_kwargs, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        out = model(images)
        logits = out["logits"]
        loss = classification_loss(logits, labels, **criterion_kwargs)
        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return total_loss / max(1, total), correct / max(1, total)


def _save_checkpoint(path: Path, model, optimizer, scheduler, epoch, history, best_loss, best_score):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "history": history,
        "best_loss": best_loss,
        "best_score": best_score,
    }, path)


# ------------------------------------------------------------
# One end-to-end training run for a single task.
# ------------------------------------------------------------
def _run_one_task(task, args, df_train, df_val, df_test):
    label_col, label_names, weights, lineage_filter = _task_spec(task, Path(args.splits_dir))
    num_classes = len(label_names)

    if lineage_filter is not None:
        df_train_t = df_train[df_train["lineage"] == lineage_filter].copy()
        df_val_t = df_val[df_val["lineage"] == lineage_filter].copy()
        df_test_t = df_test[df_test["lineage"] == lineage_filter].copy()
    else:
        df_train_t, df_val_t, df_test_t = df_train.copy(), df_val.copy(), df_test.copy()

    save_dir = Path(args.checkpoint_dir) / f"{task}_{args.model}"
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"TRAINING: {task}  (backbone={args.model})")
    print(f"  Classes ({num_classes}): {label_names}")
    print(f"  Train/Val/Test = {len(df_train_t)}/{len(df_val_t)}/{len(df_test_t)}")
    print(f"  Output dir   : {save_dir}")
    print('=' * 60)

    train_t, eval_t = _build_transforms(augment=not args.no_augment)
    train_loader = DataLoader(CellImageDataset(df_train_t, label_col, train_t),
                              batch_size=args.batch_size, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(CellImageDataset(df_val_t, label_col, eval_t),
                            batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(CellImageDataset(df_test_t, label_col, eval_t),
                             batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS)

    model = create_flat_model(args.model, num_classes).to(DEVICE)
    optimizer = _build_optimizer(model, args.lr, args.weight_decay)
    scheduler = build_scheduler(optimizer, train_loader, args.epochs, args.warmup_ratio)

    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    criterion_kwargs = dict(
        weight=weight_tensor,
        label_smoothing=args.label_smoothing,
        focal_gamma=args.focal_gamma,
    )

    history = []
    best_loss = float("inf")
    best_score = float("-inf")
    no_improve = 0
    start_epoch = 1

    if args.resume:
        resume_path = Path(args.resume) / f"{task}_{args.model}" / "last_checkpoint.pt"
        if resume_path.exists():
            ckpt = load_checkpoint(resume_path, model, optimizer, scheduler)
            history = ckpt.get("history", [])
            best_loss = ckpt.get("best_loss", best_loss)
            best_score = ckpt.get("best_score", best_score)
            start_epoch = ckpt.get("epoch", 0) + 1
            print(f"  Resumed from {resume_path} at epoch {start_epoch}")
        else:
            print(f"  --resume given but {resume_path} not found; starting fresh.")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = _train_epoch(
            model, train_loader, optimizer, scheduler,
            criterion_kwargs, DEVICE, grad_clip_norm=args.grad_clip_norm,
        )
        val_loss, val_acc = _eval_epoch(model, val_loader, criterion_kwargs, DEVICE)
        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"  Epoch {epoch:2d}/{args.epochs} ({elapsed:.0f}s) | "
              f"train {train_loss:.4f}/{train_acc:.4f} | "
              f"val {val_loss:.4f}/{val_acc:.4f} | lr {lr_now:.2e}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
            "lr": lr_now,
        })

        _save_checkpoint(save_dir / "last_checkpoint.pt", model, optimizer, scheduler,
                         epoch, history, best_loss, best_score)

        if val_acc > best_score:
            best_score = val_acc
            best_loss = val_loss
            no_improve = 0
            _save_checkpoint(save_dir / "best_checkpoint.pt", model, optimizer, scheduler,
                             epoch, history, best_loss, best_score)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch} (patience={args.patience})")
                break

    # ---- Persist history + curves ----
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(save_dir / "training_history.csv", index=False)
    with open(save_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(hist_df["epoch"], hist_df["train_loss"], "o-", markersize=3, label="Train")
    ax1.plot(hist_df["epoch"], hist_df["val_loss"], "o-", markersize=3, label="Val")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title(f"{task}_{args.model} — Loss")
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(hist_df["epoch"], hist_df["train_acc"], "o-", markersize=3, label="Train")
    ax2.plot(hist_df["epoch"], hist_df["val_acc"], "o-", markersize=3, label="Val")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title(f"{task}_{args.model} — Accuracy")
    ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---- Final test pass with best checkpoint ----
    best_ckpt = torch.load(save_dir / "best_checkpoint.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            out = model(images)
            probs = torch.softmax(out["logits"], dim=1)
            all_preds.extend(out["logits"].argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())
            all_probs.append(probs.cpu().numpy())
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, num_classes))

    test_acc = float((all_preds == all_labels).mean()) if len(all_labels) else float("nan")
    print(f"  {task}_{args.model} — Test Accuracy: {test_acc:.4f} (best val acc: {best_score:.4f})")

    pd.DataFrame({
        "true_label": all_labels,
        "pred_label": all_preds,
        "true_class": [label_names[i] for i in all_labels],
        "pred_class": [label_names[i] for i in all_preds],
        "confidence": all_probs.max(axis=1) if len(all_probs) else [],
    }).to_csv(save_dir / "test_predictions.csv", index=False)
    pd.DataFrame(all_probs, columns=label_names).to_csv(save_dir / "test_probabilities.csv", index=False)

    report = classification_report(
        all_labels, all_preds,
        labels=list(range(num_classes)), target_names=label_names,
        digits=4, zero_division=0,
    )
    with open(save_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n{report}")

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    pd.DataFrame(cm, index=label_names, columns=label_names) \
        .to_csv(save_dir / "confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(max(6, num_classes * 0.9), max(5, num_classes * 0.8)))
    cm_norm = cm.astype(float) / np.maximum(1, cm.sum(axis=1, keepdims=True))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(num_classes)); ax.set_yticks(range(num_classes))
    ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(label_names, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{task}_{args.model} — Normalized Confusion")
    for i in range(num_classes):
        for j in range(num_classes):
            v = cm_norm[i, j]
            if v > 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if v > 0.5 else "black")
    plt.colorbar(im, ax=ax, shrink=0.8); plt.tight_layout()
    plt.savefig(save_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    pd.DataFrame({
        "class_name": label_names,
        "f1": f1_score(all_labels, all_preds, average=None, labels=list(range(num_classes)), zero_division=0),
        "precision": precision_score(all_labels, all_preds, average=None, labels=list(range(num_classes)), zero_division=0),
        "recall": recall_score(all_labels, all_preds, average=None, labels=list(range(num_classes)), zero_division=0),
    }).to_csv(save_dir / "per_class_metrics.csv", index=False)

    # ---- Train-summary JSON for reproducibility / dashboards ----
    with open(save_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "task": task,
            "backbone": args.model,
            "num_classes": num_classes,
            "label_names": label_names,
            "epochs_run": len(history),
            "best_val_acc": best_score,
            "test_acc": test_acc,
            "args": {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool, type(None)))},
        }, f, indent=2)

    return {"task": task, "backbone": args.model, "test_acc": test_acc, "best_val_acc": best_score}


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Stagewise hierarchical training (aligned with pipeline/baseline/run_train.py).")
    p.add_argument("--model", dest="model", choices=list(FlatClassifier.SUPPORTED_BACKBONES), default="resnet",
                   help="Backbone model to train (aligned with baseline --model).")
    p.add_argument("--backbone", dest="model", choices=list(FlatClassifier.SUPPORTED_BACKBONES), default=argparse.SUPPRESS,
                   help="Deprecated alias for --model; will be removed in a future release.")
    p.add_argument("--models", nargs="+", default=["all"],
                   help="Tasks to train: any of {flat,l1,l2-tumour,l2-immune,l2-stromal,all} or numeric "
                        "aliases 1..5. Default: all.")
    p.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    p.add_argument("--batch-size", type=int, default=baseline_config.BATCH_SIZE,
                   help="Batch size for training and validation.")
    p.add_argument("--lr", type=float, default=2e-4, help="Initial learning rate.")
    p.add_argument("--warmup-ratio", type=float, default=0.1, help="Fraction of total steps used for warmup.")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    p.add_argument("--grad-clip-norm", type=float, default=0.0,
                   help="Gradient clipping max norm (0 disables clipping).")
    p.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing value for CE/Focal losses.")
    p.add_argument("--focal-gamma", type=float, default=0.0,
                   help="Focal loss gamma (>0 enables focal loss, 0 keeps CE).")
    p.add_argument("--patience", type=int, default=15,
                   help="Early stopping patience (epochs with no val loss improvement).")
    p.add_argument("--no-augment", action="store_true",
                   help="Disable training augmentation (use only resize+normalize).")
    p.add_argument("--splits-dir", type=str, default="splits")
    p.add_argument("--checkpoint-dir", type=str,
                   default=str(baseline_config.MODEL_ROOT / "stagewise"),
                   help="Root directory for stagewise checkpoints; per-task subdirs are created inside.")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a previous --checkpoint-dir (NOT a single .pt file — stagewise resume "
                        "scans for <task>_<model>/last_checkpoint.pt under that directory).")
    p.add_argument("--seed", type=int, default=3888,
                   help="Seed for torch / numpy RNGs (default 3888 to match baseline).")
    args = p.parse_args()
    if any(tok == "--backbone" for tok in __import__("sys").argv):
        import warnings
        warnings.warn("--backbone is deprecated; use --model instead.", DeprecationWarning, stacklevel=2)
    return args


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    splits_dir = Path(args.splits_dir).resolve()
    if not splits_dir.exists():
        raise SystemExit(f"Splits directory not found: {splits_dir}. Run prepare_splits.py first.")
    args.splits_dir = str(splits_dir)
    args.checkpoint_dir = str(Path(args.checkpoint_dir).resolve())
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE} | Backbone: {args.model} | Splits: {splits_dir}")
    df_train = pd.read_csv(splits_dir / "train.csv")
    df_val = pd.read_csv(splits_dir / "val.csv")
    df_test = pd.read_csv(splits_dir / "test.csv")

    tasks = _resolve_tasks(args.models)
    print(f"Tasks to train: {tasks}\n")

    results = []
    for task in tasks:
        results.append(_run_one_task(task, args, df_train, df_val, df_test))

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE — SUMMARY")
    print("=" * 60)
    df_summary = pd.DataFrame(results)
    print(df_summary.to_string(index=False))

    summary_path = Path(args.checkpoint_dir) / "results_summary.csv"
    if summary_path.exists():
        existing = pd.read_csv(summary_path)
        keys = df_summary[["task", "backbone"]].apply(tuple, axis=1).tolist()
        existing = existing[~existing.apply(lambda r: (r["task"], r["backbone"]) in keys, axis=1)]
        df_summary = pd.concat([existing, df_summary], ignore_index=True)
    df_summary.to_csv(summary_path, index=False)
    print(f"\nResults summary written to: {summary_path}")


if __name__ == "__main__":
    main()
