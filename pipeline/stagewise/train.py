"""
Stagewise Pipeline — Step 2: Train 4 hierarchical models
========================================================

Adapted from Jianhao's `w5_SampleAnalysis/train.py` with his
recommended hyperparameters:

  Image size       : 224
  Batch size       : 128
  Backbone LR      : 1e-4
  Head LR          : 1e-3   (differential LR)
  Optimizer        : Adam
  Weight decay     : 1e-4
  Scheduler        : CosineAnnealingLR
  Max epochs       : 40
  Patience         : 8
  Augmentation     : flip-only (horizontal + vertical, no colour jitter)
  Sampler          : off (no balanced sampler)
  Class weights    : sqrt_inverse (from splits/weights_*.csv)
  Weight schedule  : epoch 1-3 ramp uniform → sqrt_inverse, full from epoch 4
  Checkpoint sel.  : best val macro_f1
  Gradient clip    : 1.0

Trains 4 models (no flat baseline — the stagewise design only chains L1 and L2):

  L1 lineage classifier   (3 classes: Immune / Stromal / Tumour)
  L2 — Tumour subtypes    (4 classes)
  L2 — Immune subtypes    (4 classes — T_Cells absorbs CD4+/CD8+)
  L2 — Stromal subtypes   (5 classes)

Inputs (from pipeline/stagewise/split.py):
  splits/train.csv  splits/val.csv  splits/test.csv
  splits/weights_l1.csv  splits/weights_l2_<lineage>.csv
  splits/label_map_l1.csv  splits/label_map_l2_<lineage>.csv

Outputs:
  saved_models/stagewise/{l1_lineage, l2_tumour, l2_immune, l2_stromal}/
    best_checkpoint.pt    (with metadata: task, num_classes, class_names, history)
    last_checkpoint.pt
    training_log.txt

Usage:
  python -m pipeline.stagewise.train                      # all 4 tasks
  python -m pipeline.stagewise.train --tasks l1_lineage   # one task
  python -m pipeline.stagewise.train --tasks l2_immune l2_tumour
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Make `pipeline` importable as a top-level package.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import f1_score, accuracy_score  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import transforms  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.stagewise.model import create_stagewise_model  # noqa: E402


# =====================================================================
# Hyperparameters (Jianhao's recipe)
# =====================================================================

IMG_SIZE = 224
BATCH_SIZE = 128
BACKBONE_LR = 1e-4
HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0
MAX_EPOCHS = 40
PATIENCE = 8
DEFERRED_RAMP_EPOCHS = 3   # weights ramp uniform → sqrt_inverse over epochs 1..3, full from epoch 4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =====================================================================
# Task registry — what each of the 4 stagewise heads sees
# =====================================================================

TASK_SPECS: Dict[str, dict] = {
    "l1_lineage": {
        "label_col": "l1_label",
        "class_col": "lineage",
        "lineage_filter": None,            # train on all rows
        "label_map_csv": "label_map_l1.csv",
        "weights_csv": "weights_l1.csv",
    },
    "l2_tumour": {
        "label_col": "l2_label",
        "class_col": "class_name",
        "lineage_filter": "Tumour",
        "label_map_csv": "label_map_l2_Tumour.csv",
        "weights_csv": "weights_l2_Tumour.csv",
    },
    "l2_immune": {
        "label_col": "l2_label",
        "class_col": "class_name",
        "lineage_filter": "Immune",
        "label_map_csv": "label_map_l2_Immune.csv",
        "weights_csv": "weights_l2_Immune.csv",
    },
    "l2_stromal": {
        "label_col": "l2_label",
        "class_col": "class_name",
        "lineage_filter": "Stromal",
        "label_map_csv": "label_map_l2_Stromal.csv",
        "weights_csv": "weights_l2_Stromal.csv",
    },
}


# =====================================================================
# Dataset (flip-only augmentation per Jianhao)
# =====================================================================

class StagewiseImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_col: str, train: bool):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        if train:
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row["filepath"]) as pil:
            image = pil.convert("RGB")
        return self.transform(image), int(row[self.label_col])


# =====================================================================
# Helpers — splits & weights
# =====================================================================

def _load_splits(splits_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(splits_dir / "train.csv")
    val = pd.read_csv(splits_dir / "val.csv")
    test = pd.read_csv(splits_dir / "test.csv")
    return train, val, test


def _filter_by_lineage(df: pd.DataFrame, lineage: Optional[str]) -> pd.DataFrame:
    if lineage is None:
        return df
    return df[df["lineage"] == lineage].reset_index(drop=True)


def _load_class_weights(splits_dir: Path, weights_csv: str) -> torch.Tensor:
    """Load sqrt_inverse weights as a tensor indexed by class label."""
    df = pd.read_csv(splits_dir / weights_csv).sort_values("label")
    return torch.tensor(df["weight"].values, dtype=torch.float32)


def _load_class_names(splits_dir: Path, label_map_csv: str) -> List[str]:
    df = pd.read_csv(splits_dir / label_map_csv).sort_values("label")
    name_col = next((c for c in df.columns if c != "label"), None)
    if name_col is None:
        raise ValueError(f"Could not find name column in {label_map_csv}")
    return df[name_col].tolist()


def _ramped_weights(epoch: int, full_weights: torch.Tensor) -> torch.Tensor:
    """epoch is 1-indexed. Returns weights at this epoch:

      epoch <= DEFERRED_RAMP_EPOCHS  →  linearly interpolated from uniform→full
      epoch  > DEFERRED_RAMP_EPOCHS  →  full sqrt_inverse weights
    """
    if epoch > DEFERRED_RAMP_EPOCHS:
        return full_weights
    alpha = epoch / float(DEFERRED_RAMP_EPOCHS)
    uniform = torch.ones_like(full_weights)
    return alpha * full_weights + (1.0 - alpha) * uniform


# =====================================================================
# Train / eval one epoch
# =====================================================================

def _train_one_epoch(model, loader, optimizer, criterion, device, grad_clip=None):
    model.train()
    total_loss, n_seen, n_correct = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        n_seen += images.size(0)
        n_correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / max(1, n_seen), n_correct / max(1, n_seen)


def _evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    preds, tgts = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            n += images.size(0)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            tgts.extend(labels.cpu().tolist())
    macro_f1 = f1_score(tgts, preds, average="macro", zero_division=0)
    acc = accuracy_score(tgts, preds)
    return total_loss / max(1, n), acc, macro_f1, preds, tgts


# =====================================================================
# Train one task
# =====================================================================

def train_task(task_name: str, df_all_train: pd.DataFrame, df_all_val: pd.DataFrame,
               splits_dir: Path, output_dir: Path, device: torch.device,
               num_workers: int = 0):
    """Train a single stagewise head. Saves best_checkpoint.pt with metadata."""
    spec = TASK_SPECS[task_name]
    print("\n" + "=" * 70)
    print(f"Training task: {task_name}")
    print("=" * 70, flush=True)

    # --- Filter dataframes for this task (L2 only sees its lineage) ---
    df_train = _filter_by_lineage(df_all_train, spec["lineage_filter"])
    df_val = _filter_by_lineage(df_all_val, spec["lineage_filter"])
    class_names = _load_class_names(splits_dir, spec["label_map_csv"])
    num_classes = len(class_names)

    print(f"  Classes ({num_classes}): {class_names}")
    print(f"  Train: {len(df_train)} | Val: {len(df_val)}", flush=True)

    # --- Build datasets / loaders ---
    train_ds = StagewiseImageDataset(df_train, spec["label_col"], train=True)
    val_ds = StagewiseImageDataset(df_val, spec["label_col"], train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=num_workers, pin_memory=False)

    # --- Model + optimizer (differential LR) ---
    model = create_stagewise_model(num_classes=num_classes).to(device)
    optimizer = optim.Adam([
        {"params": model.backbone_params, "lr": BACKBONE_LR},
        {"params": model.head_params,     "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    # --- Class weights (sqrt_inverse, deferred-ramp first 3 epochs) ---
    full_weights = _load_class_weights(splits_dir, spec["weights_csv"]).to(device)
    print(f"  sqrt_inverse weights: {full_weights.cpu().numpy().round(3).tolist()}",
          flush=True)

    # --- Output directory ---
    task_dir = output_dir / task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    log_path = task_dir / "training_log.txt"
    log_lines: List[str] = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"Output: {task_dir}")
    hp = {
        "BACKBONE_LR": BACKBONE_LR, "HEAD_LR": HEAD_LR,
        "WEIGHT_DECAY": WEIGHT_DECAY, "BATCH_SIZE": BATCH_SIZE,
        "MAX_EPOCHS": MAX_EPOCHS, "PATIENCE": PATIENCE,
        "DEFERRED_RAMP_EPOCHS": DEFERRED_RAMP_EPOCHS,
    }
    log(f"Hyperparameters: {hp}")

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        # Deferred-ramp class weights for this epoch
        cur_weights = _ramped_weights(epoch, full_weights)
        criterion = nn.CrossEntropyLoss(weight=cur_weights)

        t0 = time.time()
        train_loss, train_acc = _train_one_epoch(model, train_loader, optimizer,
                                                 criterion, device,
                                                 grad_clip=GRAD_CLIP_NORM)
        val_loss, val_acc, val_f1, _, _ = _evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        log(f"Epoch {epoch:>3d}/{MAX_EPOCHS} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} macro_f1={val_f1:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e} | t={elapsed:.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1,
            "ramp_alpha": min(1.0, epoch / float(DEFERRED_RAMP_EPOCHS)),
        })

        # Checkpointing
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "task": task_name,
            "num_classes": num_classes,
            "class_names": class_names,
            "backbone": "resnet",
            "architecture": "stagewise",
            "history": history,
        }, task_dir / "last_checkpoint.pt")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "task": task_name,
                "num_classes": num_classes,
                "class_names": class_names,
                "backbone": "resnet",
                "architecture": "stagewise",
                "history": history,
                "best_macro_f1": best_f1,
            }, task_dir / "best_checkpoint.pt")
            log(f"  ✓ new best macro_f1={best_f1:.4f}  → saved best_checkpoint.pt")
        else:
            no_improve += 1
            log(f"  no improvement ({no_improve}/{PATIENCE})  best so far: {best_f1:.4f}@ep{best_epoch}")
            if no_improve >= PATIENCE:
                log(f"Early stopping at epoch {epoch}.")
                break

    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone. Best val macro_f1 = {best_f1:.4f} (epoch {best_epoch})")
    log(f"Saved checkpoint: {task_dir / 'best_checkpoint.pt'}")
    print()
    return best_f1


# =====================================================================
# CLI
# =====================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stagewise Step 2: train L1 + 3 L2 classifiers (Jianhao's recipe).")
    p.add_argument("--splits-dir", type=str, default="pipeline/stagewise/splits",
                   help="Directory with train.csv / val.csv / weights_*.csv etc.")
    p.add_argument("--output-dir", type=str, default="saved_models/stagewise",
                   help="Where to save trained model checkpoints.")
    p.add_argument("--tasks", nargs="+", default=list(TASK_SPECS.keys()),
                   choices=list(TASK_SPECS.keys()),
                   help="Which task(s) to train. Default: all four.")
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers. Use 4+ on Linux GPUs.")
    p.add_argument("--seed", type=int, default=3888,
                   help="Torch / numpy seed (matches Jianhao's RANDOM_SEED).")
    return p.parse_args()


def main():
    args = parse_args()

    # Reproducibility (matches Jianhao's seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    splits_dir = Path(args.splits_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Splits:  {splits_dir}")
    print(f"Output:  {output_dir}")
    print(f"Tasks:   {args.tasks}", flush=True)

    df_train, df_val, _df_test = _load_splits(splits_dir)
    print(f"Loaded train={len(df_train)} val={len(df_val)} from {splits_dir}", flush=True)

    summary = {}
    for task in args.tasks:
        if task not in TASK_SPECS:
            print(f"Unknown task: {task}", file=sys.stderr)
            continue
        best = train_task(task, df_train, df_val, splits_dir, output_dir,
                          device, num_workers=args.num_workers)
        summary[task] = best

    # Final summary
    print("\n" + "=" * 70)
    print("All tasks done.  Best val macro_f1 per task:")
    for task, f1 in summary.items():
        print(f"  {task:<15s} : {f1:.4f}")
    print("=" * 70)

    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
