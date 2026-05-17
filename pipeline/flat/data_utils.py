"""Flat 13-class dataset and loaders.

Re-uses pipeline.lib.data_utils' `_collect_samples` and `_split_indices_spatial`
so that the train/val partition is IDENTICAL to the hierarchical baseline. The
only difference is at the dataset's `__getitem__` boundary: we return a flat
label in [0, 13) instead of (lineage_idx, subtype_local_idx).
"""
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from pipeline.flat import config
from pipeline.lib.data_utils import (
    _collect_samples,
    _split_indices_spatial,
    _split_indices_random,
    extract_cell_id,
)
from pipeline.lib.input_transforms import build_image_transform


class FlatCellDataset(Dataset):
    """Dataset that returns flat 13-class labels, with optional spatial features."""

    def __init__(self, samples, image_size: int, augment: bool = False,
                 spatial_lookup: Optional[Dict[int, np.ndarray]] = None,
                 spatial_dim: int = 0,
                 augmentation: str = "flip_only",
                 input_mode: str = "full"):
        # samples: list of (path, lineage_idx, subtype_local_idx) — same as baseline.
        # We pre-convert to (path, flat_label) here.
        self.samples = [
            (path, config.to_flat_label(lin_idx, sub_idx))
            for (path, lin_idx, sub_idx) in samples
        ]
        self.spatial_lookup = spatial_lookup
        self.spatial_dim = int(spatial_dim) if spatial_lookup is not None else 0
        self.transform = build_image_transform(
            train=augment,
            augmentation=augmentation,
            input_mode=input_mode,
        )

    @classmethod
    def from_stagewise_csv(cls, csv_path: Path, image_size: int, augment: bool = False,
                           spatial_lookup: Optional[Dict[int, np.ndarray]] = None,
                           spatial_dim: int = 0,
                           augmentation: str = "flip_only",
                           input_mode: str = "full"):
        df = pd.read_csv(csv_path)
        samples = []
        for _, row in df.iterrows():
            class_name = row["class_name"]
            if class_name not in config.FLAT_NAME_TO_INDEX:
                continue
            path = _resolve_filepath(row)
            samples.append((path, int(config.FLAT_NAME_TO_INDEX[class_name])))
        obj = cls.__new__(cls)
        obj.samples = samples
        obj.spatial_lookup = spatial_lookup
        obj.spatial_dim = int(spatial_dim) if spatial_lookup is not None else 0
        obj.transform = build_image_transform(
            train=augment,
            augmentation=augmentation,
            input_mode=input_mode,
        )
        return obj

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        path_obj = Path(path)
        image = Image.open(path_obj).convert("RGB")
        image = self.transform(image)
        if self.spatial_lookup is None:
            return image, label
        cell_id = extract_cell_id(path_obj)
        if cell_id is None:
            spatial = np.zeros(self.spatial_dim, dtype=np.float32)
        else:
            spatial = self.spatial_lookup.get(cell_id)
            if spatial is None:
                spatial = np.zeros(self.spatial_dim, dtype=np.float32)
        return image, torch.tensor(spatial, dtype=torch.float32), label


def _resolve_filepath(row) -> str:
    """Use split CSV filepath, with a local DATA_ROOT fallback if paths moved."""
    path = Path(str(row["filepath"]))
    if path.exists():
        return str(path)
    fallback = config.DATA_ROOT / str(row["folder"]) / str(row["filename"])
    return str(fallback)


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
    splits_dir: str = None,
    spatial_lookup: Optional[Dict[int, np.ndarray]] = None,
    spatial_dim: int = 0,
    augmentation: str = "flip_only",
    input_mode: str = "full",
):
    """Build train / val / test DataLoaders for the flat 13-class task.

    Default split is 70 / 15 / 15. Uses the same spatial split as
    pipeline.lib.data_utils.build_loaders so flat and hierarchical share an
    identical partition for apples-to-apples comparison.
    """
    if splits_dir is not None:
        splits_path = Path(splits_dir)
        train_dataset = None
        train_loader = None
        if build_train_loader:
            train_dataset = FlatCellDataset.from_stagewise_csv(
                splits_path / "train.csv", image_size=image_size, augment=augment,
                spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
                augmentation=augmentation, input_mode=input_mode)
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=True,
                num_workers=num_workers, pin_memory=config.DEVICE == "cuda",
            )
        val_dataset = FlatCellDataset.from_stagewise_csv(
            splits_path / "val.csv", image_size=image_size, augment=False,
            spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
            input_mode=input_mode)
        test_dataset = FlatCellDataset.from_stagewise_csv(
            splits_path / "test.csv", image_size=image_size, augment=False,
            spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
            input_mode=input_mode)
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=config.DEVICE == "cuda",
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=config.DEVICE == "cuda",
        )
        counts_source = train_dataset.samples if train_dataset is not None else []
        flat_counts = Counter(lbl for _, lbl in counts_source)
        print(
            f"Flat split: stagewise CSV | train={len(train_dataset) if train_dataset else 0} "
            f"val={len(val_dataset)} test={len(test_dataset)}",
            flush=True,
        )
        return train_loader, val_loader, test_loader, flat_counts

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
        train_dataset = FlatCellDataset(
            train_samples, image_size=image_size, augment=augment,
            spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
            augmentation=augmentation, input_mode=input_mode)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=config.DEVICE == "cuda",
        )

    val_dataset = FlatCellDataset(
        val_samples, image_size=image_size, augment=False,
        spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
        input_mode=input_mode)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=config.DEVICE == "cuda",
    )
    test_dataset = FlatCellDataset(
        test_samples, image_size=image_size, augment=False,
        spatial_lookup=spatial_lookup, spatial_dim=spatial_dim,
        input_mode=input_mode)
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=config.DEVICE == "cuda",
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
