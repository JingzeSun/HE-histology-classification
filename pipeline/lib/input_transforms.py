"""Shared image transforms for stagewise train/eval experiments."""
from __future__ import annotations

from typing import Iterable

import torch
from torchvision import transforms


IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

INPUT_MODES = (
    "full",
    "center_crop_192",
    "center_crop_160",
    "center_mask_080",
    "center_mask_070",
)
AUGMENTATION_MODES = ("flip_only", "light_jitter_005", "light_jitter_010")


class CenterMaskToMean:
    """Mask non-target context to ImageNet mean before normalization.

    The crop images are assumed to be target-cell centered. Masking to the
    normalization mean makes the outside region become roughly zero after
    Normalize, instead of introducing a black-border artefact.
    """

    def __init__(self, diameter_frac: float):
        self.diameter_frac = float(diameter_frac)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 3:
            raise ValueError(f"Expected CHW tensor, got shape {tuple(tensor.shape)}")
        _, height, width = tensor.shape
        yy = torch.arange(height, dtype=torch.float32, device=tensor.device)
        xx = torch.arange(width, dtype=torch.float32, device=tensor.device)
        yy, xx = torch.meshgrid(yy, xx, indexing="ij")
        cy = (height - 1) / 2.0
        cx = (width - 1) / 2.0
        radius = min(height, width) * self.diameter_frac / 2.0
        mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius ** 2)
        mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
        return torch.where(mask.unsqueeze(0), tensor, mean)


def _target_ops(input_mode: str) -> list:
    ops = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if input_mode == "full":
        return ops
    if input_mode == "center_crop_192":
        return ops + [transforms.CenterCrop(192), transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if input_mode == "center_crop_160":
        return ops + [transforms.CenterCrop(160), transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if input_mode in ("center_mask_080", "center_mask_070"):
        return ops
    raise ValueError(f"Unsupported input mode: {input_mode}")


def _augmentation_ops(augmentation: str) -> list:
    ops = [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
    ]
    if augmentation == "light_jitter_005":
        ops.append(transforms.ColorJitter(
            brightness=0.05, contrast=0.05, saturation=0.05, hue=0.01))
    elif augmentation == "light_jitter_010":
        ops.append(transforms.ColorJitter(
            brightness=0.10, contrast=0.10, saturation=0.10, hue=0.02))
    elif augmentation != "flip_only":
        raise ValueError(f"Unsupported augmentation preset: {augmentation}")
    return ops


def _mask_ops(input_mode: str) -> list:
    if input_mode == "center_mask_080":
        return [CenterMaskToMean(0.80)]
    if input_mode == "center_mask_070":
        return [CenterMaskToMean(0.70)]
    return []


def build_image_transform(train: bool,
                          augmentation: str = "flip_only",
                          input_mode: str = "full"):
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}; got {input_mode!r}")
    if augmentation not in AUGMENTATION_MODES:
        raise ValueError(
            f"augmentation must be one of {AUGMENTATION_MODES}; got {augmentation!r}"
        )

    ops = _target_ops(input_mode)
    if train:
        ops.extend(_augmentation_ops(augmentation))
    ops.append(transforms.ToTensor())
    ops.extend(_mask_ops(input_mode))
    ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(ops)


def available_input_modes() -> Iterable[str]:
    return INPUT_MODES


def available_augmentation_modes() -> Iterable[str]:
    return AUGMENTATION_MODES
