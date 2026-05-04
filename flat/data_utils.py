"""Flat 14-class dataset and loaders.

Re-uses pipeline.lib.data_utils' `_collect_samples` and `_split_indices_spatial`
so that the train/val partition is IDENTICAL to the hierarchical baseline. The
only difference is at the dataset's `__getitem__` boundary: we return a flat
label in [0, 14) instead of (lineage_idx, subtype_local_idx).
"""
import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config  # flat/config.py

# Make sure the project root is importable so the loaded pipeline/lib/data_utils.py
# can resolve its `from pipeline.lib import config` (and spatial_features / stain_aug).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Re-use pipeline.lib's sample collection and spatial split.
# Load pipeline/lib/data_utils.py via importlib by absolute path so we don't end
# up importing this very file (flat/data_utils.py may be earlier on sys.path).
_BASELINE_DU_PATH = (_PROJECT_ROOT / "pipeline" / "lib" / "data_utils.py").resolve()
_du_spec = importlib.util.spec_from_file_location("_baseline_data_utils", _BASELINE_DU_PATH)
_baseline_du = importlib.util.module_from_spec(_du_spec)
sys.modules.setdefault("_baseline_data_utils", _baseline_du)
_du_spec.loader.exec_module(_baseline_du)

_collect_samples = _baseline_du._collect_samples
_split_indices_spatial = _baseline_du._split_indices_spatial
_split_indices_random = _baseline_du._split_indices_random


class FlatCellDataset(Dataset):
    """Dataset that returns (image, flat_label) for 14-class classification."""

    def __init__(self, samples, image_size: int, augment: bool = False):
        # samples: list of (path, lineage_idx, subtype_local_idx) — same as baseline.
        # We pre-convert to (path, flat_label) here.
        self.samples = [
            (path, config.to_flat_label(lin_idx, sub_idx))
            for (path, lin_idx, sub_idx) in samples
        ]
        if augment:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
                transforms.RandomGrayscale(p=0.05),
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


def build_flat_loaders(
    image_size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
    build_train_loader: bool = True,
    augment: bool = True,
    split_mode: str = "spatial",
    split_options: dict = None,
):
    """Build train / val / test DataLoaders for the flat 14-class task.

    Default split is 70 / 15 / 15. Uses the same spatial split as
    pipeline.lib.data_utils.build_loaders so flat and hierarchical share an
    identical partition for apples-to-apples comparison.
    """
    _so = split_options or {}
    spatial_tile_size = _so.get("tile_size", 1024)
    metadata_dir      = _so.get("metadata_dir", None)

    samples = _collect_samples(config.DATA_ROOT, include_hybrid=False)
    if not samples:
        raise RuntimeError(f"No samples found under {config.DATA_ROOT}")

    random.seed(seed)
    samples = random.sample(samples, len(samples))

    if split_mode == "spatial":
        metadata_root = Path(metadata_dir) if metadata_dir else (config.DATA_ROOT / "metadata_code")
        train_idx, val_idx, test_idx, _ = _split_indices_spatial(
            samples, train_fraction=train_fraction, val_fraction=val_fraction,
            seed=seed, metadata_dir=metadata_root, tile_size=spatial_tile_size,
        )
        print(
            f"Flat split: spatial | tile_size={spatial_tile_size} | "
            f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}",
            flush=True,
        )
    else:
        train_idx, val_idx, test_idx = _split_indices_random(
            samples, train_fraction=train_fraction, val_fraction=val_fraction, seed=seed,
        )
        print(
            f"Flat split: random | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}",
            flush=True,
        )

    train_samples = [samples[i] for i in train_idx]
    val_samples   = [samples[i] for i in val_idx]
    test_samples  = [samples[i] for i in test_idx]

    train_loader = None
    train_dataset = None
    if build_train_loader:
        train_dataset = FlatCellDataset(train_samples, image_size=image_size, augment=augment)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=False,
        )

    val_dataset = FlatCellDataset(val_samples, image_size=image_size, augment=False)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False,
    )
    test_dataset = FlatCellDataset(test_samples, image_size=image_size, augment=False)
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False,
    )

    # Per-class counts for class-weight computation (1/sqrt(count) is a common default).
    flat_counts = Counter(lbl for (_, lbl) in train_dataset.samples) if build_train_loader else Counter()
    return train_loader, val_loader, test_loader, flat_counts


def compute_inverse_sqrt_class_weights(flat_counts: Counter, num_classes: int) -> torch.Tensor:
    """Returns 1/sqrt(count) class weights normalised to sum to num_classes."""
    weights = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        n = flat_counts.get(c, 0)
        weights[c] = 1.0 / float(np.sqrt(max(n, 1)))
    weights = weights * (num_classes / weights.sum())
    return torch.from_numpy(weights)
