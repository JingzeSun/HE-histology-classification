import random
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

import config

VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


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
        if lineage == config.HYBRID_LINEAGE:
            subtype_idx = config.HYBRID_SUBTYPE_LOCAL_INDEX[subtype]
        else:
            subtype_idx = config.SUBTYPE_LOCAL_INDEX[lineage][subtype]

        for image_path in sorted(folder_path.iterdir()):
            if image_path.suffix.lower() not in VALID_SUFFIXES:
                continue
            samples.append((image_path, lineage_idx, subtype_idx))

    return samples


class HierarchicalCellDataset(Dataset):
    def __init__(self, samples, image_size: int, augment: bool = False):
        self.samples = samples
        self.image_size = image_size
        self.augment = augment
        if augment:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05, hue=0.0),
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
        image_path, lineage_label, subtype_label = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        return image, lineage_label, subtype_label


def build_loaders(
    image_size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    train_fraction: float = 0.8,
    seed: int = 42,
    include_hybrid: bool = False,
    build_train_loader: bool = True,
    augment: bool = True,
    subset_fraction: float = 1.0,
):
    samples = _collect_samples(config.DATA_ROOT, include_hybrid=include_hybrid)
    if len(samples) == 0:
        raise RuntimeError(f"No valid samples found in {config.DATA_ROOT}")

    lineages = config.LINEAGES + ([config.HYBRID_LINEAGE] if include_hybrid else [])
    subtype_counts = [len(config.SUBTYPE_MAP[lineage]) for lineage in config.LINEAGES]
    if include_hybrid:
        subtype_counts.append(len(config.HYBRID_SUBTYPES))

    random.seed(seed)
    samples = random.sample(samples, len(samples))
    _, lineage_labels, _ = zip(*samples)

    train_idx, val_idx = train_test_split(
        list(range(len(samples))),
        train_size=train_fraction,
        stratify=lineage_labels,
        random_state=seed,
    )

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]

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

    val_dataset = HierarchicalCellDataset(val_samples, image_size=image_size, augment=False)

    if build_train_loader:
        train_dataset = HierarchicalCellDataset(train_samples, image_size=image_size, augment=augment)
        # Use (lineage_idx, subtype_idx) as key to correctly distinguish same local indices across lineages
        combo_counter = Counter((lin, sub) for _, lin, sub in train_samples)
        sample_weights = [1.0 / combo_counter[(lin, sub)] for _, lin, sub in train_samples]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=False,
        )
    else:
        train_loader = None

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, lineages, subtype_counts
