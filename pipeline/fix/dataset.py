"""Dataset and DataLoaders for fix-model training.

A fix model is a specialised classifier over a SUBSET of the 13 subtypes.
We:
  1. Collect ALL samples via pipeline.lib.data_utils._collect_samples.
  2. Run the SAME spatial split as the main e2e model (so train/val/test
     partitions are aligned — no data leakage between the cascade levels).
  3. Filter each split to keep only samples whose GT subtype is in
     fix_classes, and re-map the GT label to a local 0..N-1 index where
     N = len(fix_classes).

The fix model is intentionally simple: a single image classifier with a
small head. No spatial or shape features (those would couple this
auxiliary cascade to the main model's input plumbing).
"""
import importlib.util
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from pipeline.lib import config
from pipeline.lib.data_utils import (
    _collect_samples,
    _split_indices_spatial,
    _split_indices_random,
)


def _resolve_subtype_name(lineage_idx: int, sub_local_idx: int) -> str:
    """Map (lineage_idx, sub_local_idx) → canonical subtype name (e.g. 'Invasive_Tumor')."""
    lineage_name = config.LINEAGES[lineage_idx]
    return config.SUBTYPE_MAP[lineage_name][sub_local_idx]


class FixCellDataset(Dataset):
    """Dataset that returns (image, fix_label) for a fix model.

    fix_label is in [0, len(fix_classes)) — the index within fix_classes.
    """

    def __init__(self, samples: List[tuple], fix_classes: Sequence[str],
                 image_size: int, augment: bool = False):
        self.fix_classes = list(fix_classes)
        name_to_fix_idx = {name: i for i, name in enumerate(self.fix_classes)}

        # Each sample is (path, lineage_idx, sub_local_idx). Filter + remap.
        self.samples: List[Tuple[Path, int]] = []
        for path, lin_idx, sub_idx in samples:
            name = _resolve_subtype_name(lin_idx, sub_idx)
            if name in name_to_fix_idx:
                self.samples.append((path, name_to_fix_idx[name]))

        if augment:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def build_fix_loaders(
    fix_classes: Sequence[str],
    *,
    image_size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
    augment: bool = True,
    split_mode: str = "spatial",
    spatial_tile_size: int = 1024,
    metadata_dir: Optional[Path] = None,
):
    """Build train/val/test DataLoaders for a fix model.

    Uses the same spatial split as the main e2e model so the partition is
    aligned. Returns (train_loader, val_loader, test_loader, train_class_counts).
    """
    samples = _collect_samples(config.DATA_ROOT, include_hybrid=False)
    if not samples:
        raise RuntimeError(f"No samples found under {config.DATA_ROOT}")

    # Same shuffle as main pipeline so we get an identical split when the
    # full sample list + seed are identical.
    import random as _random
    _random.seed(seed)
    samples = _random.sample(samples, len(samples))

    if split_mode == "spatial":
        meta_root = Path(metadata_dir) if metadata_dir else (config.DATA_ROOT / "metadata_code")
        train_idx, val_idx, test_idx, _ = _split_indices_spatial(
            samples,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            seed=seed,
            metadata_dir=meta_root,
            tile_size=spatial_tile_size,
        )
    else:
        train_idx, val_idx, test_idx = _split_indices_random(
            samples,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            seed=seed,
        )

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]

    train_ds = FixCellDataset(train_samples, fix_classes, image_size, augment=augment)
    val_ds = FixCellDataset(val_samples, fix_classes, image_size, augment=False)
    test_ds = FixCellDataset(test_samples, fix_classes, image_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=False)

    train_class_counts = Counter(lbl for (_, lbl) in train_ds.samples)

    print(
        f"Fix split | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} | "
        f"classes={list(fix_classes)} | counts={dict(train_class_counts)}",
        flush=True,
    )
    return train_loader, val_loader, test_loader, train_class_counts


def compute_inverse_sqrt_class_weights(class_counts: Counter, num_classes: int) -> torch.Tensor:
    """Returns 1/sqrt(count) class weights normalised to sum to num_classes."""
    weights = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        n = class_counts.get(c, 0)
        weights[c] = 1.0 / float(np.sqrt(max(n, 1)))
    weights = weights * (num_classes / weights.sum())
    return torch.from_numpy(weights)
