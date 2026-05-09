import random
import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from pipeline.lib import config

from pipeline.lib.spatial_features import (
    SPATIAL_FEATURE_DIM, SHAPE_FEATURE_DIM,
    build_spatial_feature_lookup, build_shape_feature_lookup,
    zero_features, zero_shape_features,
)
from pipeline.lib.stain_aug import HEDStainAugment


VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
CELL_ID_RE = re.compile(r"cell_(\d+)_")


# ------------------------------------------------------------
# Utility Functions
# ------------------------------------------------------------

def _canonical_subtype(folder_name: str) -> str:
    if folder_name in config.FOLDER_TO_CANONICAL:
        return config.FOLDER_TO_CANONICAL[folder_name]
    return folder_name


def _is_valid_folder(folder_name: str, include_hybrid: bool) -> bool:
    if folder_name in config.EXCLUDED_FOLDERS:
        return False
    if not include_hybrid and folder_name in config.HYBRID_SUBTYPES:
        return False
    return folder_name in config.VALID_FOLDERS


def _local_subtype_idx(lineage: str, subtype: str) -> int:
    if lineage == config.HYBRID_LINEAGE:
        return config.HYBRID_SUBTYPE_LOCAL_INDEX[subtype]
    return config.SUBTYPE_LOCAL_INDEX[lineage][subtype]


def extract_cell_id(image_path: Path):
    match = CELL_ID_RE.search(image_path.name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


# ------------------------------------------------------------
# Sample Collection
# ------------------------------------------------------------

# Scan the data folder
def _collect_samples(root: Path, include_hybrid: bool = False):
    samples = []
    lineages = config.LINEAGES + ([config.HYBRID_LINEAGE] if include_hybrid else [])
    lineage_to_index = {name: idx for idx, name in enumerate(lineages)}

    for folder_path in sorted(root.iterdir()):
        if not folder_path.is_dir():
            continue
        folder_name = folder_path.name
        if not _is_valid_folder(folder_name, include_hybrid):
            continue

        subtype = _canonical_subtype(folder_name)
        lineage = config.SUBTYPE_TO_LINEAGE.get(subtype)
        if lineage is None:
            continue

        lineage_idx = lineage_to_index[lineage]
        subtype_idx = _local_subtype_idx(lineage, subtype)

        for image_path in sorted(folder_path.iterdir()):
            if image_path.suffix.lower() not in VALID_SUFFIXES:
                continue
            samples.append((image_path, lineage_idx, subtype_idx))

    return samples

def load_cell_centers(metadata_dir: Path) -> Dict[int, Tuple[float, float]]:
    cbr_path = metadata_dir / "cbr.csv"
    if not cbr_path.exists():
        return {}

    centers: Dict[int, Tuple[float, float]] = {}
    with cbr_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx_raw = row.get("index")
            x_raw = row.get("axis-0")
            y_raw = row.get("axis-1")
            if idx_raw is None or x_raw is None or y_raw is None:
                continue
            try:
                cell_id = int(float(idx_raw))
                x = float(x_raw)
                y = float(y_raw)
            except ValueError:
                continue
            centers[cell_id] = (x, y)
    return centers


def group_id_for_sample(image_path: Path, centers: Dict[int, Tuple[float, float]], tile_size: int):
    cell_id = extract_cell_id(image_path)
    if cell_id is not None and cell_id in centers:
        x, y = centers[cell_id]
        gx = int(x // tile_size)
        gy = int(y // tile_size)
        return f"tile_{gx}_{gy}"
    # Fall back to per-image group if we cannot map metadata.
    return f"file_{image_path.stem}"


# ------------------------------------------------------------
# Dataset Splitting
# ------------------------------------------------------------

def _split_indices_random(samples, train_fraction: float, val_fraction: float, seed: int):
    """Stratified-by-lineage 3-way split: train / val / test.

    test_fraction is implied as 1.0 - train_fraction - val_fraction.
    """
    test_fraction = 1.0 - train_fraction - val_fraction
    if test_fraction <= 0:
        raise ValueError(
            f"train_fraction + val_fraction must be < 1.0 to leave room for test, "
            f"got {train_fraction} + {val_fraction}."
        )
    _, lineage_labels, _ = zip(*samples)
    indices = list(range(len(samples)))
    train_idx, holdout_idx = train_test_split(
        indices,
        train_size=train_fraction,
        stratify=lineage_labels,
        random_state=seed,
    )
    holdout_labels = [lineage_labels[i] for i in holdout_idx]
    val_share_of_holdout = val_fraction / (val_fraction + test_fraction)
    val_idx, test_idx = train_test_split(
        holdout_idx,
        train_size=val_share_of_holdout,
        stratify=holdout_labels,
        random_state=seed + 1,
    )
    return train_idx, val_idx, test_idx


def _split_indices_spatial(samples, train_fraction: float, val_fraction: float,
                           seed: int, metadata_dir: Path, tile_size: int):
    """Group-aware 3-way spatial split: train / val / test.

    Cells are first grouped into spatial tiles (`tile_size` px). Tiles are
    then split 70 / 30 stratified by majority-lineage; the 30% holdout is
    split 50 / 50 (or `val_fraction / (val + test)`) into val and test tiles.
    test_fraction is implied as 1.0 - train_fraction - val_fraction.
    """
    test_fraction = 1.0 - train_fraction - val_fraction
    if test_fraction <= 0:
        raise ValueError(
            f"train_fraction + val_fraction must be < 1.0 to leave room for test, "
            f"got {train_fraction} + {val_fraction}."
        )
    centers = load_cell_centers(metadata_dir)
    groups = [group_id_for_sample(path, centers, tile_size) for path, _, _ in samples]

    group_to_indices = {}
    for idx, group_id in enumerate(groups):
        group_to_indices.setdefault(group_id, []).append(idx)

    unique_groups = sorted(group_to_indices.keys())
    group_labels = []
    for group_id in unique_groups:
        lineage_counts = Counter(samples[idx][1] for idx in group_to_indices[group_id])
        group_labels.append(lineage_counts.most_common(1)[0][0])
    group_label_lookup = dict(zip(unique_groups, group_labels))

    # Stage 1: train vs holdout (val + test). Prefer stratified, fall back if classes too sparse.
    try:
        train_groups, holdout_groups = train_test_split(
            unique_groups,
            train_size=train_fraction,
            stratify=group_labels,
            random_state=seed,
        )
    except ValueError:
        train_groups, holdout_groups = train_test_split(
            unique_groups,
            train_size=train_fraction,
            random_state=seed,
        )

    # Stage 2: split holdout into val and test.
    holdout_labels = [group_label_lookup[g] for g in holdout_groups]
    val_share_of_holdout = val_fraction / (val_fraction + test_fraction)
    try:
        val_groups, test_groups = train_test_split(
            holdout_groups,
            train_size=val_share_of_holdout,
            stratify=holdout_labels,
            random_state=seed + 1,
        )
    except ValueError:
        val_groups, test_groups = train_test_split(
            holdout_groups,
            train_size=val_share_of_holdout,
            random_state=seed + 1,
        )

    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups)
    train_idx = [idx for idx, g in enumerate(groups) if g in train_set]
    val_idx = [idx for idx, g in enumerate(groups) if g in val_set]
    test_idx = [idx for idx, g in enumerate(groups) if g in test_set]
    return train_idx, val_idx, test_idx, groups


def _export_split_manifest(path: Path, samples, train_idx, val_idx, test_idx, group_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    train_idx_set = set(train_idx)
    val_idx_set = set(val_idx)
    test_idx_set = set(test_idx)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "lineage_idx", "subtype_idx", "split", "group_id"])
        for idx, (image_path, lineage_idx, subtype_idx) in enumerate(samples):
            if idx in train_idx_set:
                split = "train"
            elif idx in val_idx_set:
                split = "val"
            elif idx in test_idx_set:
                split = "test"
            else:
                split = "unknown"
            writer.writerow([str(image_path), lineage_idx, subtype_idx, split, group_ids[idx]])


# ------------------------------------------------------------
# Dataset Class
# ------------------------------------------------------------

class HierarchicalCellDataset(Dataset):
    def __init__(
        self,
        samples,
        image_size: int,
        augment: bool = False,
        multiscale_train: bool = False,
        multiscale_sizes: List[int] = None,
        crop_scale_min: float = 0.8,
        crop_scale_max: float = 1.0,
        extra_aug: bool = True,
        gaussian_blur: bool = True,
        elastic_transform: bool = True,
        stain_aug: bool = False,
        spatial_lookup: dict = None,
        shape_lookup: dict = None,
    ):
        self.samples = samples
        self.image_size = image_size
        self.augment = augment
        self.multiscale_train = multiscale_train
        self.multiscale_sizes = multiscale_sizes or [192, 224, 256]
        self.spatial_lookup = spatial_lookup  # None → no neighbor features
        self.shape_lookup = shape_lookup      # None → no morphology features
        if augment:
            aug_ops = []
            # Stain augmentation goes BEFORE geometric/color augmentations because
            # it operates in the H&E color decomposition space and the input is a PIL Image.
            if stain_aug:
                aug_ops.append(HEDStainAugment(alpha=0.05, beta=0.005, p=0.8))
            if self.multiscale_train:
                size_choices = [transforms.Resize((s, s)) for s in self.multiscale_sizes]
                aug_ops.extend([
                    transforms.RandomChoice(size_choices),
                    transforms.RandomCrop(image_size, pad_if_needed=True),
                ])
            else:
                aug_ops.append(
                    transforms.RandomResizedCrop(
                        image_size,
                        scale=(crop_scale_min, crop_scale_max),
                    )
                )

            aug_ops.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
                transforms.RandomGrayscale(p=0.05),
            ])
            if extra_aug and gaussian_blur:
                # GaussianBlur: simulates microscope focus variation (kernel must be odd)
                aug_ops.append(
                    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.3)
                )
            if extra_aug and elastic_transform:
                # ElasticTransform: simulates cell shape deformation. WARNING: known to destroy
                # nuclear elongation/eccentricity signals — Stromal vs Immune discriminative features.
                aug_ops.append(
                    transforms.RandomApply([transforms.ElasticTransform(alpha=50.0, sigma=5.0)], p=0.3)
                )
            aug_ops.extend([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            self.transform = transforms.Compose(aug_ops)
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, lineage_label, subtype_label = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        # Build the auxiliary feature vector by concatenating whichever lookups are
        # configured (label-free, computed once at startup). The model's spatial_dim
        # must match the total assembled length here.
        cell_id = extract_cell_id(image_path)
        feat_chunks = []

        if self.spatial_lookup is not None:
            vec = self.spatial_lookup.get(cell_id) if cell_id is not None else None
            feat_chunks.append(np.asarray(vec if vec is not None else zero_features(),
                                          dtype=np.float32))

        if self.shape_lookup is not None:
            vec = self.shape_lookup.get(cell_id) if cell_id is not None else None
            feat_chunks.append(np.asarray(vec if vec is not None else zero_shape_features(),
                                          dtype=np.float32))

        if feat_chunks:
            spatial_feat = torch.from_numpy(np.concatenate(feat_chunks).astype(np.float32))
        else:
            # Backward-compat: emit a zero 5-dim tensor so downstream training/eval code
            # that always unpacks 4 values still works when both lookups are off.
            spatial_feat = torch.zeros(SPATIAL_FEATURE_DIM, dtype=torch.float32)

        return image, spatial_feat, lineage_label, subtype_label


# ------------------------------------------------------------
# Sampling Strategy
# ------------------------------------------------------------

def _global_balanced_weights(samples) -> list:
    """1 / global_subtype_count per sample. All subtypes drawn equally regardless of lineage.
    WARNING: distorts lineage distribution when subtypes span lineages of very different sizes.
    Kept for ablation reference only.
    """
    counts = Counter((lin_idx, sub_idx) for _, lin_idx, sub_idx in samples)
    return [1.0 / counts[(lin_idx, sub_idx)] for _, lin_idx, sub_idx in samples]


def _within_lineage_balanced_weights(samples) -> list:
    """Equalises subtypes within each lineage while preserving natural lineage proportions.
    weight = total_in_lineage / (n_subtypes_in_lineage × count_of_subtype_in_lineage)
    """
    lineage_counts = Counter(lin_idx for _, lin_idx, _ in samples)
    subtype_counts = Counter((lin_idx, sub_idx) for _, lin_idx, sub_idx in samples)
    subtypes_per_lineage: Counter = Counter()
    for (lin_idx, _) in subtype_counts.keys():
        subtypes_per_lineage[lin_idx] += 1
    return [
        lineage_counts[lin_idx] / (subtypes_per_lineage[lin_idx] * subtype_counts[(lin_idx, sub_idx)])
        for _, lin_idx, sub_idx in samples
    ]


def _targeted_lineage_preserving_weights(samples, target_boosts: dict) -> list:
    """Boost specific (lin_idx, sub_idx) pairs while keeping lineage proportions exact.

    For each sample (lin, sub):
        raw_weight  = target_boosts.get((lin, sub), 1.0)
        final_weight = raw_weight * lineage_count[lin] / lineage_boosted_total[lin]

    This guarantees sum of weights over lineage L == lineage_count[L] for every L,
    so the lineage head sees the same class-frequency ratio as shuffle=True, while
    rare subtypes within each lineage are upsampled relative to dominant ones.

    target_boosts keys: (lin_idx, sub_idx) → float  (omitted keys default to 1.0)
    """
    lineage_counts = Counter(lin for _, lin, _ in samples)
    subtype_counts = Counter((lin, sub) for _, lin, sub in samples)

    # Sum of (boost × count) per lineage — used to normalise back to natural lineage size
    lineage_boosted_total: dict = {}
    for lin in lineage_counts:
        lineage_boosted_total[lin] = sum(
            target_boosts.get((lin, sub), 1.0) * cnt
            for (l, sub), cnt in subtype_counts.items()
            if l == lin
        )

    return [
        target_boosts.get((lin, sub), 1.0) * lineage_counts[lin] / lineage_boosted_total[lin]
        for _, lin, sub in samples
    ]


def _make_subtype_balanced_sampler(samples, mode: str = "global",
                                   target_boosts: dict = None) -> WeightedRandomSampler:
    """WeightedRandomSampler for subtype-balanced training.

    mode="global":      1/global_count  (ablation only — distorts lineage distribution)
    mode="within-lineage": equalises all subtypes inside each lineage
    mode="targeted":    boosts only specified (lin_idx, sub_idx) pairs; lineage proportions preserved

    All modes draw len(samples) items WITH replacement so epoch length matches shuffle=True.
    """
    if mode == "global":
        weights = _global_balanced_weights(samples)
    elif mode == "targeted":
        weights = _targeted_lineage_preserving_weights(samples, target_boosts or {})
    else:
        weights = _within_lineage_balanced_weights(samples)
    return WeightedRandomSampler(weights, num_samples=len(samples), replacement=True)


# ------------------------------------------------------------
# Loader Building
# ------------------------------------------------------------

def _make_train_loader(
    train_samples, image_size, batch_size, num_workers, augment,
    multiscale_train, multiscale_sizes, crop_scale_min, crop_scale_max,
    subtype_balanced, extra_aug=True, target_boosts=None,
    gaussian_blur=True, elastic_transform=True, stain_aug=False,
    spatial_lookup=None, shape_lookup=None,
) -> DataLoader:
    dataset = HierarchicalCellDataset(
        train_samples,
        image_size=image_size,
        augment=augment,
        multiscale_train=multiscale_train,
        multiscale_sizes=multiscale_sizes,
        crop_scale_min=crop_scale_min,
        crop_scale_max=crop_scale_max,
        extra_aug=extra_aug,
        gaussian_blur=gaussian_blur,
        elastic_transform=elastic_transform,
        stain_aug=stain_aug,
        spatial_lookup=spatial_lookup,
        shape_lookup=shape_lookup,
    )
    if subtype_balanced in ("global", "within-lineage", "targeted"):
        sampler = _make_subtype_balanced_sampler(train_samples, mode=subtype_balanced,
                                                 target_boosts=target_boosts)
        if subtype_balanced == "targeted" and target_boosts:
            boost_summary = ", ".join(
                f"({l},{s})×{b:.1f}" for (l, s), b in sorted(target_boosts.items())
            )
            print(
                f"Targeted sampler [lineage-preserving]: {boost_summary} | "
                f"{len(train_samples)} samples.",
                flush=True,
            )
        else:
            n_subtypes = len({(l, s) for _, l, s in train_samples})
            print(
                f"Subtype-balanced sampling [{subtype_balanced}]: "
                f"{n_subtypes} subtypes over {len(train_samples)} samples.",
                flush=True,
            )
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                          num_workers=num_workers, pin_memory=True,
                          persistent_workers=num_workers > 0)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True,
                      persistent_workers=num_workers > 0)


def build_loaders(
    image_size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
    include_hybrid: bool = False,
    build_train_loader: bool = True,
    augment: bool = True,
    extra_aug: bool = True,
    subset_fraction: float = 1.0,
    split_mode: str = "spatial",
    split_options: dict = None,
    multiscale: dict = None,
    sampler_options: dict = None,
    use_spatial_features: bool = False,
    use_shape_features: bool = False,
):
    """Build train, val, and test dataloaders.

    Default split is 70 / 15 / 15 (train / val / test). The val set is used
    for per-epoch validation and best-checkpoint selection during training;
    the test set is held out for the final unbiased evaluation only.

    split_options keys (all optional):
        tile_size   int   = 1024      spatial split tile size in pixels
        metadata_dir Path = None      folder containing cbr.csv for spatial split
        export_path  Path = None      path to write split manifest CSV

    multiscale keys (all optional):
        enabled      bool      = False
        sizes        List[int] = [192, 224, 256]
        crop_scale_min float   = 0.8
        crop_scale_max float   = 1.0

    sampler_options keys (all optional):
        mode         str  = "off"     "off" | "global" | "within-lineage" | "targeted"
        target_boosts dict = {}       {(lin_idx, sub_idx): float} — only used with mode="targeted"

    multiscale extra keys (augmentation toggles, all optional):
        gaussian_blur     bool = True   apply GaussianBlur (p=0.3) when extra_aug is on
        elastic_transform bool = True   apply ElasticTransform (p=0.3) when extra_aug is on
                                         WARNING: known to destroy nuclear shape signals
        stain_aug         bool = False  HED stain jitter (recommended for H&E robustness)
    """
    _so = split_options or {}
    spatial_tile_size = _so.get("tile_size", 1024)
    metadata_dir      = _so.get("metadata_dir", None)
    split_export_path = _so.get("export_path", None)

    _ms = multiscale or {}
    multiscale_train  = _ms.get("enabled", False)
    gaussian_blur     = _ms.get("gaussian_blur", True)
    elastic_transform = _ms.get("elastic_transform", True)
    stain_aug_enabled = _ms.get("stain_aug", False)
    multiscale_sizes  = _ms.get("sizes", None)
    crop_scale_min    = _ms.get("crop_scale_min", 0.8)
    crop_scale_max    = _ms.get("crop_scale_max", 1.0)

    _sp = sampler_options or {}
    subtype_balanced  = _sp.get("mode", "off")
    target_boosts     = _sp.get("target_boosts", {})
    samples = _collect_samples(config.DATA_ROOT, include_hybrid=include_hybrid)
    if len(samples) == 0:
        raise RuntimeError(f"No valid samples found in {config.DATA_ROOT}")

    lineages = config.LINEAGES + ([config.HYBRID_LINEAGE] if include_hybrid else [])
    subtype_counts = [len(config.SUBTYPE_MAP[lineage]) for lineage in config.LINEAGES]
    if include_hybrid:
        subtype_counts.append(len(config.HYBRID_SUBTYPES))

    random.seed(seed)
    samples = random.sample(samples, len(samples))
    if split_mode == "spatial":
        metadata_root = Path(metadata_dir) if metadata_dir else (config.DATA_ROOT / "metadata_code")
        train_idx, val_idx, test_idx, group_ids = _split_indices_spatial(
            samples,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            seed=seed,
            metadata_dir=metadata_root,
            tile_size=spatial_tile_size,
        )
        print(
            f"Split mode: spatial | tile_size={spatial_tile_size} | metadata={metadata_root} | "
            f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}",
            flush=True,
        )
    else:
        train_idx, val_idx, test_idx = _split_indices_random(
            samples, train_fraction=train_fraction, val_fraction=val_fraction, seed=seed,
        )
        group_ids = [f"random_{idx}" for idx in range(len(samples))]
        print(
            f"Split mode: random | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}",
            flush=True,
        )

    if split_export_path:
        _export_split_manifest(Path(split_export_path), samples, train_idx, val_idx, test_idx, group_ids)
        print(f"Saved split manifest to {split_export_path}", flush=True)

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]

    # Optionally subsample training set for quick ablation (stratified by lineage)
    if subset_fraction < 1.0:
        _, train_lineage_labels, _ = zip(*train_samples)
        keep_idx, _ = train_test_split(
            list(range(len(train_samples))),
            train_size=subset_fraction,
            stratify=train_lineage_labels,
            random_state=seed,
        )
        train_samples = [train_samples[i] for i in keep_idx]
        print(f"Subset mode: using {len(train_samples)} training samples ({subset_fraction*100:.0f}%)", flush=True)

    # Pre-compute spatial neighbor features (label-free, train+val share lookup)
    spatial_lookup = None
    shape_lookup = None
    if use_spatial_features or use_shape_features:
        metadata_root = Path(metadata_dir) if metadata_dir else (config.DATA_ROOT / "metadata_code")
        cbr_path = metadata_root / "cbr.csv"
        if cbr_path.exists():
            if use_spatial_features:
                spatial_lookup = build_spatial_feature_lookup(cbr_path)
            if use_shape_features:
                shape_lookup = build_shape_feature_lookup(cbr_path)
        else:
            print(f"WARNING: spatial/shape features requested but {cbr_path} not found. "
                  f"Falling back to zero features.", flush=True)

    val_dataset = HierarchicalCellDataset(
        val_samples, image_size=image_size, augment=False,
        spatial_lookup=spatial_lookup, shape_lookup=shape_lookup,
    )
    test_dataset = HierarchicalCellDataset(
        test_samples, image_size=image_size, augment=False,
        spatial_lookup=spatial_lookup, shape_lookup=shape_lookup,
    )

    train_loader = _make_train_loader(
        train_samples, image_size, batch_size, num_workers, augment,
        multiscale_train, multiscale_sizes, crop_scale_min, crop_scale_max,
        subtype_balanced, extra_aug=extra_aug, target_boosts=target_boosts,
        gaussian_blur=gaussian_blur, elastic_transform=elastic_transform,
        stain_aug=stain_aug_enabled,
        spatial_lookup=spatial_lookup, shape_lookup=shape_lookup,
    ) if build_train_loader else None

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    per_class_counts = Counter((lin_idx, sub_idx) for _, lin_idx, sub_idx in train_samples)
    return train_loader, val_loader, test_loader, lineages, subtype_counts, per_class_counts
