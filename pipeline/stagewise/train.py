"""
Stagewise Pipeline — Step 2: Train Jianhao's ResNet18 stagewise models
========================================================

Adapted from Jianhao's `w5_SampleAnalysis/train.py` with his
recommended hyperparameters:

  Backbone         : ResNet18 ImageNet transfer learning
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
  Sampler          : off (shuffle=True)
  Class weights    : sqrt_inverse by default
  L1 selection     : val accuracy
  L2 selection     : val accuracy
  L1 weights       : static sqrt_inverse
  Immune L2        : static sqrt_inverse, no grad clipping
  Tumour/Stromal L2: deferred sqrt_inverse (start epoch 5, ramp 3)
  Gradient clip    : 1.0 except Immune L2 default 0.0

Trains 4 models by default:

  L1 lineage classifier   (3 classes: Immune / Stromal / Tumour)
  L2 — Tumour subtypes    (4 classes)
  L2 — Immune subtypes    (4 classes — T_Cells absorbs CD4+/CD8+)
  L2 — Stromal subtypes   (5 classes)

The optional flat-13 model is still available via --tasks flat.

Inputs (from pipeline/stagewise/split.py):
  splits/train.csv  splits/val.csv  splits/test.csv
  splits/weights_l1.csv  splits/weights_l2_<lineage>.csv
  splits/label_map_l1.csv  splits/label_map_l2_<lineage>.csv

Outputs:
  saved_models/stagewise/{l1_lineage, l2_tumour, l2_immune, l2_stromal}/
    best_checkpoint.pt    (with metadata: task, num_classes, class_names, history)
    best_model.pth        (raw torchvision state_dict, Jianhao-compatible)
    last_checkpoint.pt
    training_log.txt

Usage:
  python -m pipeline.stagewise.train                      # all 4 hierarchy tasks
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
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from pipeline.lib import config as cfg  # noqa: E402
from pipeline.lib.data_utils import extract_cell_id  # noqa: E402
from pipeline.lib.input_transforms import (  # noqa: E402
    AUGMENTATION_MODES,
    IMG_SIZE,
    INPUT_MODES,
    build_image_transform,
)
from pipeline.lib.spatial_features import (  # noqa: E402
    build_combined_feature_lookup,
    build_spatial_feature_lookup,
)
from pipeline.stagewise.model import create_stagewise_model  # noqa: E402


# =====================================================================
# Hyperparameters (Jianhao's final ResNet18 recipe)
# =====================================================================

BATCH_SIZE = 128
BACKBONE_LR = 1e-4
HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0
IMMUNE_GRAD_CLIP_NORM = 0.0
MAX_EPOCHS = 40
PATIENCE = 8
DEFERRED_START = 5
DEFERRED_RAMP_EPOCHS = 3
DEFAULT_BACKBONE = "resnet"
DEFAULT_TASKS = ["l1_lineage", "l2_immune", "l2_stromal", "l2_tumour"]

# =====================================================================
# Task registry — what each of the 4 stagewise heads sees
# =====================================================================

TASK_SPECS: Dict[str, dict] = {
    "flat": {
        "label_col": "flat_label_stagewise",
        "class_col": "class_name",
        "lineage_filter": None,
        "label_map_csv": None,
        "weights_csv": None,
    },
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
    def __init__(self, df: pd.DataFrame, label_col: str, train: bool,
                 spatial_lookup: Optional[Dict[int, np.ndarray]] = None,
                 spatial_dim: int = 0,
                 augmentation: str = "flip_only",
                 input_mode: str = "full"):
        self.df = df.reset_index(drop=True)
        self.label_col = label_col
        self.spatial_lookup = spatial_lookup
        self.spatial_dim = int(spatial_dim) if spatial_lookup is not None else 0
        self.transform = build_image_transform(
            train=train,
            augmentation=augmentation,
            input_mode=input_mode,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = Path(row["filepath"])
        with Image.open(path) as pil:
            image = pil.convert("RGB")
        image_t = self.transform(image)
        label = int(row[self.label_col])
        if self.spatial_lookup is None:
            return image_t, label
        cell_id = extract_cell_id(path)
        vec = self.spatial_lookup.get(cell_id) if cell_id is not None else None
        if vec is None:
            spatial = np.zeros(self.spatial_dim, dtype=np.float32)
        else:
            spatial = np.asarray(vec, dtype=np.float32)
        return image_t, torch.from_numpy(spatial), label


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


def _flat_13_class_names() -> List[str]:
    """Compact 13-class order for the optional flat model.

    Some historical split files include hybrid labels in label_map_flat.csv even
    though hybrids are excluded from the clean 13-class training set.  Building
    this map directly from config keeps the optional flat model compact and
    contiguous.
    """
    return [s for lineage in cfg.LINEAGES for s in cfg.SUBTYPE_MAP[lineage]]


def _attach_flat_13_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    flat_map = {name: i for i, name in enumerate(_flat_13_class_names())}
    out["flat_label_stagewise"] = out["class_name"].map(flat_map)
    if out["flat_label_stagewise"].isna().any():
        bad = sorted(out.loc[out["flat_label_stagewise"].isna(), "class_name"].unique())
        raise ValueError(f"Found classes outside the final 13-class hierarchy: {bad}")
    out["flat_label_stagewise"] = out["flat_label_stagewise"].astype(int)
    return out


def _compute_class_weights(df: pd.DataFrame, label_col: str, num_classes: int,
                           scheme: str, device: torch.device):
    """Compute class weights using Jianhao's final normalisation convention."""
    if scheme == "none":
        return None

    counts = df[label_col].value_counts().to_dict()
    weights = []
    for label in range(num_classes):
        count = max(1, int(counts.get(label, 0)))
        if scheme == "sqrt_inverse":
            weights.append(1.0 / np.sqrt(count))
        elif scheme == "inverse":
            weights.append(1.0 / count)
        else:
            raise ValueError(f"Unknown weight scheme: {scheme}")

    weights = np.asarray(weights, dtype=np.float32)
    weights = weights / max(float(weights.mean()), 1e-12)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _parse_class_weight_multipliers(raw: str) -> Dict[str, float]:
    """Parse class-specific multipliers, e.g. A=2.0,B=1.5."""
    out: Dict[str, float] = {}
    if not raw:
        return out
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                "--l2-class-weight-multipliers expects ClassName=value pairs, "
                f"got {item!r}"
            )
        name, value = item.split("=", 1)
        name = name.strip()
        try:
            multiplier = float(value)
        except ValueError as exc:
            raise ValueError(f"Invalid multiplier for {name!r}: {value!r}") from exc
        if multiplier <= 0:
            raise ValueError(f"Multiplier for {name!r} must be > 0, got {multiplier}")
        out[name] = multiplier
    return out


def _scheduled_weights(target_weights, epoch: int, start: int, ramp_epochs: int):
    """Deferred reweighting: uniform CE first, then ramp to target weights."""
    if target_weights is None:
        return None, None
    if epoch < start:
        alpha = 0.0
    elif ramp_epochs <= 0:
        alpha = 1.0
    else:
        alpha = min(1.0, float(epoch - start + 1) / float(ramp_epochs))
    ones = torch.ones_like(target_weights)
    return ones + alpha * (target_weights - ones), alpha


def _metrics_from_arrays(y_true, y_pred, num_classes: int) -> Dict[str, float]:
    labels = list(range(num_classes))
    return {
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
    }


def _metric_key(selection: str) -> str:
    return {
        "accuracy": "acc",
        "macro_f1": "macro_f1",
        "balanced_acc": "balanced_acc",
    }[selection]


# =====================================================================
# EMA (exponential moving average of model parameters)
# =====================================================================

class _EMA:
    """Minimal in-place EMA over learnable parameters.

    On `update(model)`: shadow := decay * shadow + (1 - decay) * params.
    `swap_to_ema(model)` / `swap_to_raw(model)` flip the live model between
    the raw weights (used during training) and the EMA-averaged weights
    (used at val/test/save time so selection + saved ckpt reflect EMA).

    BN running stats are NOT averaged — that is the standard convention
    and matches what `pipeline/e2e/train/train_end_to_end.py` does. Adding
    EMA here mainly fixes the ECE 0.118 → ~0.02 calibration gap.
    """

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            n: p.detach().clone()
            for n, p in model.named_parameters() if p.requires_grad
        }
        self._backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def swap_to_ema(self, model: nn.Module):
        self._backup = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                self._backup[n] = p.detach().clone()
                p.data.copy_(self.shadow[n])

    @torch.no_grad()
    def swap_to_raw(self, model: nn.Module):
        for n, p in model.named_parameters():
            if n in self._backup:
                p.data.copy_(self._backup[n])
        self._backup = {}

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {n: t.detach().cpu().clone() for n, t in self.shadow.items()}


# =====================================================================
# Train / eval one epoch
# =====================================================================

def _unpack_batch(batch, device):
    """Loaders may return (image, label) (no spatial) or (image, spatial, label).
    Normalise to a triple (image, spatial-or-None, label)."""
    if len(batch) == 2:
        images, labels = batch
        return images.to(device), None, labels.to(device)
    images, spatial, labels = batch
    return images.to(device), spatial.to(device), labels.to(device)


def _train_one_epoch(model, loader, optimizer, criterion, device,
                     grad_clip=None, ema: Optional["_EMA"] = None,
                     aux_weight: float = 0.0,
                     aux_imm_label: int = 0, aux_str_label: int = 1):
    """Train one epoch.

    aux_weight > 0 expects `model` to expose an `aux_imm_str` head that
    accepts `return_aux=True` and returns (main_logits, aux_logits). The
    aux loss is computed only on samples whose label is `aux_imm_label`
    (Immune) or `aux_str_label` (Stromal); Tumour samples are masked out.
    Aux targets are remapped: Imm → 0, Str → 1.
    """
    model.train()
    total_loss, total_aux_loss, n_seen = 0.0, 0.0, 0
    preds, tgts = [], []
    out_features = None
    use_aux = aux_weight > 0 and hasattr(model, "aux_imm_str")
    for batch in loader:
        images, spatial, labels = _unpack_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        if use_aux:
            if spatial is not None:
                main_logits, aux_logits = model(images, spatial=spatial, return_aux=True)
            else:
                main_logits, aux_logits = model(images, return_aux=True)
            main_loss = criterion(main_logits, labels)
            mask = (labels == aux_imm_label) | (labels == aux_str_label)
            if mask.any():
                aux_targets = (labels[mask] == aux_str_label).long()  # Imm→0, Str→1
                aux_loss = nn.functional.cross_entropy(aux_logits[mask], aux_targets)
                loss = main_loss + aux_weight * aux_loss
                total_aux_loss += aux_loss.item() * int(mask.sum().item())
            else:
                loss = main_loss
            logits = main_logits
        else:
            if spatial is not None:
                logits = model(images, spatial=spatial)
            else:
                logits = model(images)
            loss = criterion(logits, labels)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        total_loss += loss.item() * images.size(0)
        n_seen += images.size(0)
        preds.extend(logits.argmax(dim=1).detach().cpu().numpy())
        tgts.extend(labels.detach().cpu().numpy())
        out_features = logits.shape[1]
    metrics = _metrics_from_arrays(np.asarray(tgts), np.asarray(preds), out_features)
    metrics["loss"] = total_loss / max(1, n_seen)
    if use_aux:
        metrics["aux_loss"] = total_aux_loss / max(1, n_seen)
    return metrics


def _evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    preds, tgts = [], []
    out_features = None
    with torch.no_grad():
        for batch in loader:
            images, spatial, labels = _unpack_batch(batch, device)
            if spatial is not None:
                logits = model(images, spatial=spatial)
            else:
                logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            n += images.size(0)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            tgts.extend(labels.cpu().tolist())
            out_features = logits.shape[1]
    metrics = _metrics_from_arrays(np.asarray(tgts), np.asarray(preds), out_features)
    metrics["loss"] = total_loss / max(1, n)
    metrics["preds"] = preds
    metrics["targets"] = tgts
    return metrics


# =====================================================================
# Train one task
# =====================================================================

def train_task(task_name: str, df_all_train: pd.DataFrame, df_all_val: pd.DataFrame,
               df_all_test: pd.DataFrame,
               splits_dir: Path, output_dir: Path, device: torch.device,
               args: argparse.Namespace,
               num_workers: int = 0,
               spatial_lookup: Optional[Dict[int, np.ndarray]] = None):
    """Train a single stagewise head. Saves best_checkpoint.pt with metadata."""
    spec = TASK_SPECS[task_name]
    print("\n" + "=" * 70)
    print(f"Training task: {task_name}")
    print("=" * 70, flush=True)

    # --- Filter dataframes for this task (L2 only sees its lineage) ---
    df_train = _filter_by_lineage(df_all_train, spec["lineage_filter"])
    df_val = _filter_by_lineage(df_all_val, spec["lineage_filter"])
    df_test = _filter_by_lineage(df_all_test, spec["lineage_filter"])
    if task_name == "flat":
        class_names = _flat_13_class_names()
    else:
        class_names = _load_class_names(splits_dir, spec["label_map_csv"])
    num_classes = len(class_names)

    print(f"  Classes ({num_classes}): {class_names}")
    print(f"  Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}", flush=True)

    # --- Build datasets / loaders ---
    spatial_dim = (len(next(iter(spatial_lookup.values())))
                   if spatial_lookup is not None and len(spatial_lookup) > 0 else 0)
    train_ds = StagewiseImageDataset(df_train, spec["label_col"], train=True,
                                      spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
                                      augmentation=args.augmentation,
                                      input_mode=args.input_mode)
    val_ds = StagewiseImageDataset(df_val, spec["label_col"], train=False,
                                    spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
                                    input_mode=args.input_mode)
    test_ds = StagewiseImageDataset(df_test, spec["label_col"], train=False,
                                     spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
                                     input_mode=args.input_mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=device.type == "cuda")

    # --- Model + optimizer (differential LR) ---
    # Aux Imm-vs-Str head is only meaningful for L1 (3-class lineage prediction)
    # and is currently wired for resnet + phikon backbones.
    use_aux_imm_str = (task_name == "l1_lineage"
                       and args.aux_imm_str_weight and args.aux_imm_str_weight > 0
                       and args.backbone in ("resnet", "phikon"))
    model_kwargs = {
        "num_classes": num_classes,
        "backbone": args.backbone,
        "spatial_dim": spatial_dim,
        "with_aux_imm_str": use_aux_imm_str,
    }
    if args.backbone == "phikon":
        model_kwargs.update({
            "foundation_checkpoint": args.foundation_checkpoint,
            "lora_blocks": args.lora_blocks,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
        })
    model = create_stagewise_model(**model_kwargs).to(device)
    if use_aux_imm_str:
        print(f"  L1 aux Imm-vs-Str head enabled "
              f"(loss weight={args.aux_imm_str_weight}).", flush=True)
    # Build optimizer groups defensively — Phikon with --lora-blocks 0 leaves
    # the backbone fully frozen, so backbone_params is empty in that case.
    opt_groups = []
    if model.backbone_params:
        opt_groups.append({"params": model.backbone_params, "lr": args.backbone_lr})
    if model.head_params:
        opt_groups.append({"params": model.head_params,     "lr": args.head_lr})
    optimizer = optim.Adam(opt_groups, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    # --- EMA (optional) ---
    ema: Optional[_EMA] = None
    if args.ema_decay and args.ema_decay > 0:
        ema = _EMA(model, decay=args.ema_decay)

    # --- Per-task weighting / selection recipe ---
    if task_name == "l1_lineage":
        weight_scheme = args.l1_weight_scheme
        weight_schedule = "static"
        selection = args.l1_selection
        grad_clip = args.grad_clip_norm
    elif task_name == "l2_immune":
        weight_scheme = args.l2_weight_scheme
        weight_schedule = args.immune_l2_weight_schedule
        selection = args.l2_selection
        grad_clip = args.immune_grad_clip_norm
    elif task_name.startswith("l2_"):
        weight_scheme = args.l2_weight_scheme
        weight_schedule = args.other_l2_weight_schedule
        selection = args.l2_selection
        grad_clip = args.grad_clip_norm
    else:
        weight_scheme = args.flat_weight_scheme
        weight_schedule = "static"
        selection = args.flat_selection
        grad_clip = args.grad_clip_norm

    target_weights = _compute_class_weights(
        df_train, spec["label_col"], num_classes, weight_scheme, device)
    applied_multipliers: Dict[str, float] = {}
    if task_name.startswith("l2_") and args.l2_class_weight_multipliers:
        multipliers = _parse_class_weight_multipliers(args.l2_class_weight_multipliers)
        if multipliers:
            if target_weights is None:
                target_weights = torch.ones(num_classes, dtype=torch.float32, device=device)
            target_weights = target_weights.clone()
            for i, class_name in enumerate(class_names):
                if class_name in multipliers:
                    target_weights[i] *= multipliers[class_name]
                    applied_multipliers[class_name] = multipliers[class_name]
            target_weights = target_weights / torch.clamp(target_weights.mean(), min=1e-12)
    if target_weights is not None:
        print(f"  {weight_scheme} weights: {target_weights.cpu().numpy().round(3).tolist()}",
              flush=True)
    if applied_multipliers:
        print(f"  class weight multipliers: {applied_multipliers}", flush=True)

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
        "backbone": args.backbone,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "weight_scheme": weight_scheme,
        "weight_schedule": weight_schedule,
        "selection": selection,
        "deferred_start": args.deferred_start,
        "deferred_ramp_epochs": args.deferred_ramp_epochs,
        "grad_clip": grad_clip,
        "augmentation": args.augmentation,
        "input_mode": args.input_mode,
        "feature_set": args.feature_set,
        "ema_decay": args.ema_decay if ema is not None else 0.0,
        "aux_imm_str_weight": float(args.aux_imm_str_weight) if use_aux_imm_str else 0.0,
        "l2_class_weight_multipliers": applied_multipliers,
        "spatial_dim": int(spatial_dim),
        "lora_blocks": int(args.lora_blocks) if args.backbone == "phikon" else 0,
        "lora_rank": int(args.lora_rank) if args.backbone == "phikon" else 0,
        "foundation_checkpoint": args.foundation_checkpoint if args.backbone == "phikon" else None,
    }
    log(f"Hyperparameters: {hp}")
    if ema is not None:
        log(f"EMA enabled (decay={args.ema_decay}). val/test/saved-ckpt all use EMA weights.")

    if (task_dir / "best_checkpoint.pt").exists() and not args.force:
        existing_backbone = None
        try:
            existing_payload = torch.load(task_dir / "best_checkpoint.pt", map_location="cpu", weights_only=True)
            if isinstance(existing_payload, dict):
                existing_backbone = existing_payload.get("backbone")
        except Exception:
            existing_backbone = None
        if existing_backbone == args.backbone:
            log("Existing matching best_checkpoint.pt found; skipping. Use --force to retrain.")
            return {"task": task_name, "backbone": args.backbone, "skipped": True}
        log(
            f"Existing checkpoint backbone={existing_backbone!r} does not match requested "
            f"{args.backbone!r}; retraining this task."
        )

    if not args.no_reset_seed_per_model:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        if weight_schedule == "deferred":
            cur_weights, weight_alpha = _scheduled_weights(
                target_weights, epoch, args.deferred_start, args.deferred_ramp_epochs)
        else:
            cur_weights = target_weights
            weight_alpha = 1.0 if target_weights is not None else None
        criterion = nn.CrossEntropyLoss(weight=cur_weights)

        t0 = time.time()
        train_metrics = _train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            grad_clip=grad_clip, ema=ema,
            aux_weight=(args.aux_imm_str_weight if use_aux_imm_str else 0.0),
        )
        # Evaluate with EMA weights when enabled. Selection score and saved
        # checkpoint then both reflect the EMA-averaged model — which is the
        # one we deploy.
        if ema is not None:
            ema.swap_to_ema(model)
        val_metrics = _evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        lrs = scheduler.get_last_lr()
        score = val_metrics[_metric_key(selection)]
        improved = score > best_score + 1e-8

        log(f"Epoch {epoch:>3d}/{args.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} acc={train_metrics['acc']:.4f} "
            f"macro_f1={train_metrics['macro_f1']:.4f} ba={train_metrics['balanced_acc']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} acc={val_metrics['acc']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} ba={val_metrics['balanced_acc']:.4f} | "
            f"best({selection})={max(best_score, score):.4f} | "
            f"lr={lrs[0]:.2e}/{lrs[1]:.2e} | alpha={weight_alpha} | t={elapsed:.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "train_balanced_acc": train_metrics["balanced_acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_balanced_acc": val_metrics["balanced_acc"],
            "selection_score": score,
            "weight_alpha": weight_alpha,
            "lr_backbone": lrs[0],
            "lr_head": lrs[1],
            "is_best": improved,
        })

        # Checkpointing
        payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "task": task_name,
            "num_classes": num_classes,
            "class_names": class_names,
            "backbone": args.backbone,
            "spatial_dim": spatial_dim,
            "input_mode": args.input_mode,
            "feature_set": args.feature_set,
            "aux_imm_str_weight": float(args.aux_imm_str_weight) if use_aux_imm_str else 0.0,
            "lora_blocks": int(args.lora_blocks) if args.backbone == "phikon" else 0,
            "lora_rank": int(args.lora_rank) if args.backbone == "phikon" else 0,
            "lora_alpha": float(args.lora_alpha) if args.backbone == "phikon" else 0.0,
            "foundation_checkpoint": args.foundation_checkpoint if args.backbone == "phikon" else None,
            "architecture": "stagewise",
            "recipe": "jianhao_final_resnet18_stagewise",
            "selection": selection,
            "weight_scheme": weight_scheme,
            "weight_schedule": weight_schedule,
            "l2_class_weight_multipliers": applied_multipliers,
            "history": history,
        }
        torch.save(payload, task_dir / "last_checkpoint.pt")
        if args.save_all_epochs:
            torch.save(model.state_dict(), task_dir / f"epoch_{epoch:02d}.pth")

        if improved:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            payload["best_score"] = best_score
            torch.save(payload, task_dir / "best_checkpoint.pt")
            torch.save(model.state_dict(), task_dir / "best_model.pth")
            log(f"  new best {selection}={best_score:.4f} -> saved best_checkpoint.pt + best_model.pth")
        else:
            no_improve += 1
            log(f"  no improvement ({no_improve}/{args.patience})  best so far: {best_score:.4f}@ep{best_epoch}")
            if no_improve >= args.patience:
                log(f"Early stopping at epoch {epoch}.")
                if ema is not None:
                    ema.swap_to_raw(model)
                break

        # Restore raw weights for the next training epoch (EMA shadow lives on
        # in `ema.shadow` — only the live model parameters get flipped back).
        if ema is not None:
            ema.swap_to_raw(model)

    # Save training curves/history and held-out diagnostics.
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(task_dir / "training_history.csv", index=False)

    if (task_dir / "best_model.pth").exists():
        model.load_state_dict(torch.load(task_dir / "best_model.pth", map_location=device, weights_only=True))
    criterion = nn.CrossEntropyLoss(weight=target_weights)
    val_final = _evaluate(model, val_loader, criterion, device)
    test_final = _evaluate(model, test_loader, criterion, device)

    y_true = np.asarray(test_final["targets"])
    y_pred = np.asarray(test_final["preds"])
    labels = list(range(num_classes))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        digits=4, zero_division=0)
    (task_dir / "classification_report.txt").write_text(
        f"Test Accuracy: {test_final['acc']:.4f}\n"
        f"Test Macro-F1: {test_final['macro_f1']:.4f}\n"
        f"Test Weighted-F1: {test_final['weighted_f1']:.4f}\n"
        f"Test Balanced Accuracy: {test_final['balanced_acc']:.4f}\n\n{report}",
        encoding="utf-8",
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        task_dir / "confusion_matrix.csv")
    pd.DataFrame({
        "class_name": class_names,
        "precision": precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
        "recall": recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
        "f1": f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
    }).to_csv(task_dir / "per_class_metrics.csv", index=False)

    run_summary = {
        "task": task_name,
        "backbone": args.backbone,
        "num_classes": num_classes,
        "best_epoch": best_epoch,
        "selection": selection,
        "best_selection_score": best_score,
        "weight_scheme": weight_scheme,
        "weight_schedule": weight_schedule,
        "val_acc": val_final["acc"],
        "val_macro_f1": val_final["macro_f1"],
        "val_balanced_acc": val_final["balanced_acc"],
        "test_acc": test_final["acc"],
        "test_macro_f1": test_final["macro_f1"],
        "test_weighted_f1": test_final["weighted_f1"],
        "test_balanced_acc": test_final["balanced_acc"],
        "epochs_run": len(history),
        "checkpoint": str(task_dir / "best_checkpoint.pt"),
        "raw_checkpoint": str(task_dir / "best_model.pth"),
    }
    pd.DataFrame([run_summary]).to_csv(task_dir / "run_summary.csv", index=False)

    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDone. Best val {selection} = {best_score:.4f} (epoch {best_epoch})")
    log(f"Test acc={test_final['acc']:.4f}, macro_f1={test_final['macro_f1']:.4f}, "
        f"balanced_acc={test_final['balanced_acc']:.4f}")
    log(f"Saved checkpoint: {task_dir / 'best_checkpoint.pt'}")
    print()
    return run_summary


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
    p.add_argument("--backbone", choices=["resnet", "vit", "phikon"], default=DEFAULT_BACKBONE,
                   help="Backbone for every stagewise model. Default is Jianhao's "
                        "ResNet18. 'phikon' enables Phikon ViT-B/16 (frozen) + LoRA.")
    p.add_argument("--foundation-checkpoint", type=str, default="owkin/phikon",
                   help="Path or HF repo id for Phikon weights "
                        "(default: 'owkin/phikon', auto-downloaded by transformers).")
    p.add_argument("--lora-blocks", type=int, default=4,
                   help="Phikon-only. Number of trailing transformer blocks to "
                        "wrap with LoRA (q/v Linears). 0 disables LoRA, leaving the "
                        "encoder fully frozen. Default 4 matches the e2e setup.")
    p.add_argument("--lora-rank", type=int, default=8,
                   help="Phikon-only. LoRA rank.")
    p.add_argument("--lora-alpha", type=float, default=16.0,
                   help="Phikon-only. LoRA scaling alpha (effective scale = alpha/rank).")
    p.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS,
                   help=("Tasks to train. Defaults to the hierarchy only. Accepted aliases: "
                         "all, hierarchy, flat, l1, l1_lineage, l2, immune, stromal, tumour/tumor."))
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers. Use 4+ on Linux GPUs.")
    p.add_argument("--seed", type=int, default=3888,
                   help="Torch / numpy seed (matches Jianhao's RANDOM_SEED).")
    p.add_argument("--backbone-lr", type=float, default=BACKBONE_LR)
    p.add_argument("--head-lr", type=float, default=HEAD_LR)
    p.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--grad-clip-norm", type=float, default=GRAD_CLIP_NORM)
    p.add_argument("--immune-grad-clip-norm", type=float, default=IMMUNE_GRAD_CLIP_NORM)
    p.add_argument("--augmentation",
                   choices=list(AUGMENTATION_MODES),
                   default="flip_only",
                   help="Train-time augmentation preset. Light jitter keeps flips "
                        "and adds very mild ColorJitter; no rotation or grayscale.")
    p.add_argument("--input-mode", choices=list(INPUT_MODES), default="full",
                   help="Image view used by the trained head. 'full' preserves the "
                        "current crop. center_crop_* and center_mask_* are target-aware "
                        "L1 experiments that reduce neighbour/background context.")
    p.add_argument("--l1-weight-scheme", choices=["none", "sqrt_inverse", "inverse"],
                   default="sqrt_inverse")
    p.add_argument("--l2-weight-scheme", choices=["none", "sqrt_inverse", "inverse"],
                   default="sqrt_inverse")
    p.add_argument("--flat-weight-scheme", choices=["none", "sqrt_inverse", "inverse"],
                   default="sqrt_inverse")
    p.add_argument("--l1-selection", choices=["accuracy", "macro_f1", "balanced_acc"],
                   default="accuracy")
    p.add_argument("--l2-selection", choices=["accuracy", "macro_f1", "balanced_acc"],
                   default="accuracy")
    p.add_argument("--flat-selection", choices=["accuracy", "macro_f1", "balanced_acc"],
                   default="macro_f1")
    p.add_argument("--immune-l2-weight-schedule", choices=["static", "deferred"],
                   default="static")
    p.add_argument("--other-l2-weight-schedule", choices=["static", "deferred"],
                   default="deferred")
    p.add_argument("--l2-class-weight-multipliers", type=str, default="",
                   help="Optional comma-separated class-specific L2 loss multipliers, "
                        "e.g. Prolif_Invasive_Tumor=2.0,Macrophages_2=2.0,"
                        "Perivascular-Like=2.0. Applied after the base L2 "
                        "weight scheme and renormalised to mean 1.")
    p.add_argument("--deferred-start", type=int, default=DEFERRED_START)
    p.add_argument("--deferred-ramp-epochs", type=int, default=DEFERRED_RAMP_EPOCHS)
    p.add_argument("--ema-decay", type=float, default=0.0,
                   help="Exponential moving average decay over model parameters. "
                        "0 disables (default). Try 0.999 — val/test/saved checkpoint "
                        "all use the EMA-averaged weights so deployment matches selection.")
    p.add_argument("--use-spatial-features", action="store_true",
                   help="Concat 5-dim cell-neighbourhood features into the L1/L2 "
                        "classifier head (resnet backbone only). Lookup is built "
                        "once from --cbr-path and shared across all tasks.")
    p.add_argument("--feature-set", choices=["none", "spatial", "spatial_shape"],
                   default="none",
                   help="Metadata feature branch. 'spatial' = 5-dim neighbourhood "
                        "features. 'spatial_shape' = spatial + 7-dim cell morphology "
                        "features from cbr.csv. --use-spatial-features maps to "
                        "'spatial' for backward compatibility.")
    p.add_argument("--cbr-path", type=str, default="Data/metadata_code/cbr.csv",
                   help="Path to cbr.csv (cell boundary vertices), used to "
                        "compute the 5-dim spatial features.")
    p.add_argument("--aux-imm-str-weight", type=float, default=0.0,
                   help="L1 task only. >0 adds an auxiliary 2-class "
                        "Immune-vs-Stromal head trained alongside the main 3-class "
                        "head with this loss weight (try 0.5). Targets the Imm/Str "
                        "boundary where the main head currently mis-routes Mac1/Mac2/B "
                        "into Stromal. Tumour samples are masked out of the aux loss.")
    p.add_argument("--force", action="store_true",
                   help="Retrain even if best_checkpoint.pt already exists.")
    p.add_argument("--save-all-epochs", action="store_true")
    p.add_argument("--no-reset-seed-per-model", action="store_true",
                   help="Keep RNG flowing across tasks instead of resetting before each model.")
    return p.parse_args()


def _normalise_tasks(raw_tasks: List[str]) -> List[str]:
    tokens = {t.strip().lower().replace("-", "_") for t in raw_tasks if t.strip()}
    if not tokens or "hierarchy" in tokens:
        return list(DEFAULT_TASKS)
    if "all" in tokens:
        return ["flat"] + list(DEFAULT_TASKS)

    selected = []
    aliases = {
        "l1": "l1_lineage",
        "lineage": "l1_lineage",
        "l1_lineage": "l1_lineage",
        "l2_immune": "l2_immune",
        "immune": "l2_immune",
        "l2_stromal": "l2_stromal",
        "stromal": "l2_stromal",
        "l2_tumour": "l2_tumour",
        "l2_tumor": "l2_tumour",
        "tumour": "l2_tumour",
        "tumor": "l2_tumour",
        "flat": "flat",
    }
    if "l2" in tokens:
        selected.extend(["l2_immune", "l2_stromal", "l2_tumour"])
    for token in tokens:
        if token in aliases:
            selected.append(aliases[token])
        elif token not in {"l2"}:
            raise ValueError(f"Unknown stagewise task: {token}")
    out = []
    for task in selected:
        if task not in out:
            out.append(task)
    return out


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
    tasks = _normalise_tasks(args.tasks)
    print(f"Backbone:{args.backbone}")
    print(f"Tasks:   {tasks}", flush=True)

    df_train, df_val, df_test = _load_splits(splits_dir)
    df_train = _attach_flat_13_label(df_train)
    df_val = _attach_flat_13_label(df_val)
    df_test = _attach_flat_13_label(df_test)
    print(f"Loaded train={len(df_train)} val={len(df_val)} from {splits_dir}", flush=True)

    if args.use_spatial_features and args.feature_set == "none":
        args.feature_set = "spatial"

    # Build the metadata feature lookup once and share it across all requested tasks.
    spatial_lookup: Optional[Dict[int, np.ndarray]] = None
    if args.feature_set != "none":
        if args.backbone != "resnet":
            print(f"WARNING: metadata features are only wired for resnet backbone; "
                  f"backbone={args.backbone!r} will ignore the spatial branch.",
                  flush=True)
        if args.feature_set == "spatial_shape":
            spatial_lookup = build_combined_feature_lookup(Path(args.cbr_path))
        else:
            spatial_lookup = build_spatial_feature_lookup(Path(args.cbr_path))
        feature_dim = len(next(iter(spatial_lookup.values()))) if spatial_lookup else 0
        print(f"  Spatial lookup ready: {len(spatial_lookup)} cells × "
              f"{feature_dim} features ({args.feature_set}).", flush=True)

    summary = []
    for task in tasks:
        if task not in TASK_SPECS:
            print(f"Unknown task: {task}", file=sys.stderr)
            continue
        result = train_task(task, df_train, df_val, df_test, splits_dir, output_dir,
                            device, args=args, num_workers=args.num_workers,
                            spatial_lookup=spatial_lookup)
        summary.append(result)

    # Final summary
    print("\n" + "=" * 70)
    print("All tasks done.")
    summary_df = pd.DataFrame(summary)
    if not summary_df.empty:
        cols = [
            "task", "backbone", "selection", "best_epoch", "best_selection_score",
            "test_acc", "test_macro_f1", "test_balanced_acc", "checkpoint",
        ]
        print(summary_df[[c for c in cols if c in summary_df.columns]].to_string(index=False))
    print("=" * 70)

    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    summary_df.to_csv(output_dir / "training_summary.csv", index=False)


if __name__ == "__main__":
    main()
