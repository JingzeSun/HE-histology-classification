"""Augmentation that keeps RGB and binary masks aligned.

torchvision's standard pipeline applies independent random parameters to PIL
images, so masks would drift out of sync. This module wires up
torchvision.transforms.v2 functional ops with shared random state so the same
flip/rotation/crop is applied to RGB and to all mask channels.

Output convention:
    image:  (3, H, W) float32, normalised with ImageNet mean/std
    masks:  (M, H, W) uint8 (0/1), NOT normalised. Keep raw so downstream
            ROI pooling / morphology lookup remain interpretable.

We do NOT apply elastic/blur to the masks — only geometric (flip/rotate/crop).
Stain augmentation is RGB-only.

Virchow2 (and most pathology FMs) use ImageNet normalisation, so we hardcode
those constants here.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms.v2 import functional as TF2  # not strictly needed; kept for clarity


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ------------------------------------------------------------
# HED stain augmentation (RGB only)
# ------------------------------------------------------------

class HEDStainAugment:
    """H&E stain perturbation in optical-density space (Tellez et al.)."""

    def __init__(self, alpha: float = 0.05, beta: float = 0.005, p: float = 0.8):
        self.alpha = alpha
        self.beta = beta
        self.p = p
        self._stain = np.array(
            [
                [0.5626, 0.7201, 0.4062],
                [0.2159, 0.8012, 0.5581],
                [-0.5781, 0.0573, 0.8133],
            ],
            dtype=np.float32,
        )

    def __call__(self, rgb_uint8: np.ndarray) -> np.ndarray:
        if np.random.rand() > self.p:
            return rgb_uint8
        rgb = np.clip(rgb_uint8.astype(np.float32) / 255.0, 1e-3, 1.0)
        od = -np.log(rgb)
        he = od.reshape(-1, 3) @ np.linalg.pinv(self._stain).T  # (N, 3)
        a = 1.0 + np.random.uniform(-self.alpha, self.alpha, size=3).astype(np.float32)
        b = np.random.uniform(-self.beta, self.beta, size=3).astype(np.float32)
        he = he * a + b
        od_out = he @ self._stain
        rgb_out = np.exp(-od_out).reshape(rgb.shape)
        return np.clip(rgb_out * 255.0, 0, 255).astype(np.uint8)


# ------------------------------------------------------------
# Synced geometric augmentation
# ------------------------------------------------------------

def _resize_image_and_masks(
    rgb_pil: Image.Image,
    masks: List[np.ndarray],
    size: int,
) -> Tuple[Image.Image, List[np.ndarray]]:
    """Resize RGB (PIL bilinear) and masks (nearest, via PIL with NEAREST mode)."""
    rgb_resized = rgb_pil.resize((size, size), Image.BILINEAR)
    masks_resized = []
    for m in masks:
        # Convert uint8 mask to PIL "L", resize NEAREST, back to numpy.
        m_pil = Image.fromarray((m > 0).astype(np.uint8) * 255, mode="L")
        m_pil = m_pil.resize((size, size), Image.NEAREST)
        masks_resized.append((np.asarray(m_pil) > 0).astype(np.uint8))
    return rgb_resized, masks_resized


class CellTransform:
    """Synchronised augmentation for (RGB, [target_mask, neighbor_mask]).

    Train mode: random rot90 + flip + ColorJitter on RGB + optional HED stain
                aug. NO elastic/blur — preserves nuclear shape signal.
    Eval mode:  resize to image_size, normalise.
    """

    def __init__(
        self,
        image_size: int = 224,
        train: bool = False,
        stain_aug: bool = True,
    ):
        self.image_size = int(image_size)
        self.train = bool(train)
        self.hed = HEDStainAugment(alpha=0.05, beta=0.005, p=0.8) if (train and stain_aug) else None

    def __call__(self, rgb_uint8: np.ndarray, masks: List[np.ndarray]):
        """Apply the transform.

        Args:
            rgb_uint8: (H, W, 3) uint8 numpy array, the loaded PNG.
            masks:    list of (H, W) uint8/bool arrays in the SAME (H, W) as rgb.
                       Typical: [target_mask, neighbor_mask].

        Returns:
            image_tensor: (3, image_size, image_size) float32 ImageNet-normalised.
            mask_tensor:  (M, image_size, image_size) uint8.
        """
        if rgb_uint8.shape[:2] != masks[0].shape[:2]:
            raise ValueError(
                f"rgb shape {rgb_uint8.shape} vs mask shape {masks[0].shape} mismatch"
            )

        # Stain aug on raw RGB before resize (color-only, doesn't move pixels).
        if self.hed is not None:
            rgb_uint8 = self.hed(rgb_uint8)

        rgb_pil = Image.fromarray(rgb_uint8, mode="RGB")
        # Resize to target square (cells in PNGs are variable size — must normalise to fixed).
        rgb_pil, masks = _resize_image_and_masks(rgb_pil, masks, self.image_size)

        if self.train:
            # Random rot 0/90/180/270 — must use the SAME k for image and masks.
            k = int(np.random.randint(0, 4))
            if k > 0:
                rgb_pil = rgb_pil.rotate(90 * k, resample=Image.BILINEAR)
                masks = [np.rot90(m, k=k).copy() for m in masks]

            # Random h-flip.
            if np.random.rand() < 0.5:
                rgb_pil = rgb_pil.transpose(Image.FLIP_LEFT_RIGHT)
                masks = [np.fliplr(m).copy() for m in masks]
            # Random v-flip.
            if np.random.rand() < 0.5:
                rgb_pil = rgb_pil.transpose(Image.FLIP_TOP_BOTTOM)
                masks = [np.flipud(m).copy() for m in masks]

            # ColorJitter (RGB only).
            rgb_pil = TF.adjust_brightness(rgb_pil, 1.0 + np.random.uniform(-0.15, 0.15))
            rgb_pil = TF.adjust_contrast(rgb_pil, 1.0 + np.random.uniform(-0.15, 0.15))
            rgb_pil = TF.adjust_saturation(rgb_pil, 1.0 + np.random.uniform(-0.10, 0.10))

        rgb_tensor = TF.to_tensor(rgb_pil)
        rgb_tensor = (rgb_tensor - IMAGENET_MEAN) / IMAGENET_STD

        mask_tensor = torch.from_numpy(
            np.stack([(m > 0).astype(np.uint8) for m in masks], axis=0)
        )
        return rgb_tensor.contiguous(), mask_tensor.contiguous()
